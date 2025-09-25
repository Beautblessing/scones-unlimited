# Scones Unlimited – End‑to‑End ML Workflow (SageMaker + Step Functions)

This repository contains my solution for the **Scones Unlimited** project. It trains and deploys an image classification model on Amazon SageMaker, then wires together three AWS Lambda functions in an AWS Step Functions state machine to build an end‑to‑end inference pipeline with confidence filtering and model data capture for monitoring.

---

## Contents

```
.
├── README.md
├── requirements.txt
├── lambdas/
│   ├── serializeImageData.py
│   ├── classifyImageOutput.py
│   ├── filterLowConfidenceInf.py
│   └── lambdas.py
├── MyStateMachine.asl.json          # Step Functions definition (exported JSON)
├── notebooks/                       # (optional) training & analysis notebooks
├── screenshots/                     # step function graphs / results
│   ├── stepfunctions_graph.png
│   ├── stepfunctions_graph_success.png
│   └── stepfunctions_graph_fail.png
└── misc/
    └── lambda.py                    # (optional) scratch/demo lambda
```

> **Note:** Large artifacts (datasets, model captures, zip layers) should be excluded from Git. See the **Git tips** section below.

---

## What the pipeline does

1. **serializeImageData (Lambda #1)**  
   - Inputs: `{ "s3_bucket": "...", "s3_key": "test/xxx.png" }`  
   - Downloads the image from S3, base64‑encodes it, and returns:
     ```json
     {
       "statusCode": 200,
       "body": {
         "image_data": "<BASE64>",
         "s3_bucket": "<bucket>",
         "s3_key": "<key>",
         "inferences": []
       }
     }
     ```

2. **classifyImageOutput (Lambda #2)**  
   - Decodes `image_data`, invokes the SageMaker endpoint, and appends `inferences` (array of probabilities).  
   - Returns: `{"statusCode": 200, "body": "<json string with image_data/s3 info/inferences>"}`

3. **filterLowConfidenceInf (Lambda #3)**  
   - Validates that `max(inferences) >= THRESHOLD` (e.g., 0.93–0.94).  
   - If the condition fails, it throws an error to halt the workflow. Otherwise it passes the event along.

4. **AWS Step Functions** composes these Lambdas. The machine parses each Lambda’s `body` into JSON so the next step receives plain objects (not nested in the Lambda Invoke wrapper).

5. **Model Data Capture** is enabled on the SageMaker Endpoint, so inputs/outputs are written to S3 for monitoring & visualization.

---

## Step Functions definition (export)

The working ASL JSON (example) is saved as **`MyStateMachine.asl.json`**. It uses the pattern:

- For the first state, set `ResultPath` and `OutputPath` so downstream steps receive the plain JSON body.  
- For subsequent states that return stringified JSON in `Payload.body`, use:
  ```json
  "ResultSelector": { "body.$": "States.StringToJson($.Payload.body)" },
  "ResultPath": "$.classify",            // or $.filtered
  "OutputPath": "$.classify.body"        // or $.filtered.body
  ```

This ensures each next state receives exactly `{ "image_data": "...", "inferences": [...] }` etc.

---

## Example Lambda implementations

### `lambdas/serializeImageData.py`
```python
import json, boto3, base64

s3 = boto3.client('s3')

def lambda_handler(event, context):
    key = event["s3_key"]
    bucket = event["s3_bucket"]
    download_path = "/tmp/image.png"
    s3.download_file(bucket, key, download_path)

    with open(download_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    return {
        "statusCode": 200,
        "body": {
            "image_data": image_data,
            "s3_bucket": bucket,
            "s3_key": key,
            "inferences": []
        }
    }
```

### `lambdas/classifyImageOutput.py`
```python
import json, base64, sagemaker
from sagemaker.predictor import Predictor
from sagemaker.serializers import IdentitySerializer

ENDPOINT = "image-classification-2025-09-21-16-55-03-510"  # replace as needed

def lambda_handler(event, context):
    img = base64.b64decode(event["image_data"])

    predictor = Predictor(endpoint_name=ENDPOINT,
                          sagemaker_session=sagemaker.Session())
    predictor.serializer = IdentitySerializer("image/png")

    result = predictor.predict(img)  # bytes like b"[0.99, 0.01]"
    event["inferences"] = result.decode("utf-8")

    return {
        "statusCode": 200,
        "body": json.dumps(event)
    }
```

### `lambdas/filterLowConfidenceInf.py`
```python
import json

THRESHOLD = 0.94

def lambda_handler(event, context):
    inferences = event.get("inferences")
    if isinstance(inferences, str):
        try:
            inferences = json.loads(inferences)
        except Exception:
            pass

    if not isinstance(inferences, list) or not inferences:
        raise Exception("INFERENCES_MISSING_OR_INVALID")

    if max(inferences) < THRESHOLD:
        raise Exception("THRESHOLD_CONFIDENCE_NOT_MET")

    return {
        "statusCode": 200,
        "body": json.dumps(event)
    }
```

---

## Visualizing Model Monitor data (S3 data capture)

1. Download capture files:
   ```python
   from sagemaker.s3 import S3Downloader
   data_path = "s3://<your-bucket>/data_capture/"  # your capture prefix
   S3Downloader.download(data_path, "captured_data")
   ```

2. Load JSONL (recursively) and plot confidence vs time:
   ```python
   import os, json, jsonlines, pandas as pd, matplotlib.pyplot as plt

   def simple_getter(obj):
       vals = obj["captureData"]["endpointOutput"]["data"]
       ts   = obj["eventMetadata"]["inferenceTime"]
       return json.loads(vals), ts

   # Collect .jsonl files under captured_data/
   files = []
   for dp, _, fs in os.walk("captured_data"):
       for f in fs:
           if f.endswith(".jsonl"):
               files.append(os.path.join(dp, f))

   json_data = []
   for p in sorted(files):
       with jsonlines.open(p) as fh:
           json_data.extend(fh)

   rows = []
   THRESHOLD = 0.94
   for obj in json_data:
       inf, ts = simple_getter(obj)
       conf = float(max(inf))
       rows.append({"timestamp": pd.to_datetime(ts), "confidence": conf, "pass": conf >= THRESHOLD})
   df = pd.DataFrame(rows).set_index("timestamp").sort_index()
   df["roll_50"] = df["confidence"].rolling(50, min_periods=5).mean()

   plt.style.use("Solarize_Light2")
   colors = df["pass"].map({True: "b", False: "r"})
   plt.scatter(df.index, df["confidence"], c=colors, s=16, label="Inferences")
   plt.plot(df.index, df["roll_50"], linewidth=2, label="Rolling mean (50)")
   plt.axhline(y=THRESHOLD, color="g", linestyle="--", label=f"Threshold = {THRESHOLD}")
   plt.ylim(bottom=0.88, top=1.02)
   plt.legend(loc="lower left")
   plt.ylabel("Confidence")
   plt.suptitle("Observed Recent Inferences")
   plt.gcf().autofmt_xdate()
   plt.show()
   ```

---

## How to run locally

1. **Install dependencies**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure AWS CLI** (so `boto3` can find credentials)
   ```bash
   aws configure
   ```

3. **Launch notebooks** (optional)
   ```bash
   jupyter lab
   ```

---

## Git tips (large files)

Add a `.gitignore` like:
```
# Big/ephemeral
captured_data/
data_capture/
.ipynb_checkpoints/
__pycache__/
*.zip
sagemaker-layer.zip
cifar-100-python/
```
If you accidentally committed big files, use `git filter-repo` to remove them from history, then force‑push.

---

## Submission checklist (per rubric)

- ✅ SageMaker Studio set up (kernel & notebooks)  
- ✅ ETL completed and model trained  
- ✅ Endpoint deployed and tested with a sample image  
- ✅ Three Lambda functions authored & saved as scripts  
- ✅ Step Function JSON exported (`MyStateMachine.asl.json`) and working screenshots included  
- ✅ Model Monitor data pulled from S3 and custom visualization created  

---

## Useful variables to replace

- **Endpoint name:** `image-classification-2025-09-21-16-55-03-510`  
- **Bucket:** `sagemaker-us-east-1-879381257204`

---

## License

MIT (or as required by the course).
