import os
import json
import base64
import boto3
from typing import Any, Dict, List

# --------------------------------------------------------------------
# Common utils
# --------------------------------------------------------------------
def _json_response(payload: Dict[str, Any], status: int = 200) -> Dict[str, Any]:
    """Return API Gateway / Step Functions-friendly response."""
    # Body must be a JSON string (not dict)
    return {"statusCode": status, "body": json.dumps(payload)}

def _ensure_list(obj: Any) -> List[float]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, str):
        try:
            return json.loads(obj)
        except Exception:
            pass
    raise ValueError("INFERENCES_MISSING_OR_INVALID")

# --------------------------------------------------------------------
# 1) Serialize Image Data Lambda
#    Input:  {"s3_bucket": "...", "s3_key": "...", "confidence_threshold": 0.9}
#    Output body: {"image_data": "<base64>", "s3_bucket": "...", "s3_key": "...", "inferences": []}
# --------------------------------------------------------------------
_s3 = boto3.client("s3")

def serialize_image_handler(event, context):
    bucket = event["s3_bucket"]
    key = event["s3_key"]

    # Download to /tmp and read as base64 string
    tmp_path = "/tmp/image.png"
    _s3.download_file(bucket, key, tmp_path)
    with open(tmp_path, "rb") as f:
        b64_str = base64.b64encode(f.read()).decode("utf-8")

    body = {
        "image_data": b64_str,
        "s3_bucket": bucket,
        "s3_key": key,
        "inferences": [],
    }
    # (Optional) carry through a user-provided threshold
    if "confidence_threshold" in event:
        body["confidence_threshold"] = float(event["confidence_threshold"])
    return _json_response(body)

# --------------------------------------------------------------------
# 2) Classify Image Output Lambda
#    Uses SageMaker Runtime (lighter than bundling the SageMaker SDK)
#    ENV: ENDPOINT=<your-endpoint-name>
#    Output body: original event + "inferences": [float, ...]
# --------------------------------------------------------------------
_runtime = boto3.client("sagemaker-runtime")
ENDPOINT = os.environ.get("ENDPOINT", "")

def classify_image_handler(event, context):
    if not ENDPOINT:
        raise RuntimeError("ENDPOINT env var is not set")

    img_bytes = base64.b64decode(event["image_data"])
    resp = _runtime.invoke_endpoint(
        EndpointName=ENDPOINT,
        ContentType="image/png",
        Body=img_bytes,
    )
    raw = resp["Body"].read().decode("utf-8")  # e.g. "[0.997, 0.003]"
    try:
        scores = json.loads(raw)
    except Exception:
        # some containers return a bytes repr that json.loads can’t parse
        import ast
        scores = ast.literal_eval(raw)

    event["inferences"] = scores
    return _json_response(event)

# --------------------------------------------------------------------
# 3) Filter Low-Confidence Lambda
#    ENV (optional): THRESHOLD=0.94
#    Raises an Exception when threshold is not met (so Step Functions fails)
# --------------------------------------------------------------------
THRESHOLD = float(os.environ.get("THRESHOLD", "0.94"))

def filter_low_confidence_handler(event, context):
    # Allow per-request override
    threshold = float(event.get("confidence_threshold", THRESHOLD))

    inferences = _ensure_list(event.get("inferences"))
    if not inferences:
        raise Exception("INFERENCES_MISSING_OR_INVALID")

    if max(inferences) >= threshold:
        return _json_response(event)
    else:
        # Important: raise a real Exception (not a string) so SFN catches it properly
        raise Exception("THRESHOLD_CONFIDENCE_NOT_MET")
