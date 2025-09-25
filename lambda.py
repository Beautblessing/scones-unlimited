# lambda.py

# 1. serializeImageData
import json, os
import boto3
import base64
import sagemaker
from sagemaker.predictor import Predictor
from sagemaker.serializers import IdentitySerializer

s3 = boto3.client('s3')
ENDPOINT = "image-classification-2025-09-21-16-55-03-510"
THRESHOLD = 0.93

# ---------- 1) serializeImageData ----------

def serializeImageData(event, context):
    # A function to serialize target data from S3
    
    # Get the s3 address from the Step Function event input
    key = event["s3_key"]
    bucket = event["s3_bucket"]
    
    # Download the data from s3 to /tmp/image.png
    download_path = "/tmp/image.png"
    s3.download_file(bucket, key, download_path)

    # We read the data from a file
    with open("/tmp/image.png", "rb") as f:
        image_data = base64.b64encode(f.read())

    # Pass the data back to the Step Function
    print("Event:", event.keys())
    return {
        'statusCode': 200,
        'body': {
            "image_data": image_data,
            "s3_bucket": bucket,
            "s3_key": key,
            "inferences": []
        }
    }

# ---------- 2) classifyImage ----------

def classifyImage(event, context):
   # Decode the image data
    image = base64.b64decode(event["image_data"])

    # Instantiate a Predictor
    predictor = Predictor(endpoint_name=ENDPOINT,
                          sagemaker_session=sagemaker.Session())
    
    # For this model the IdentitySerializer needs to be "image/png"
    predictor.serializer = IdentitySerializer("image/png") 

    # Make a prediction:
    inferences = predictor.predict(image) 
    
    # We return the data back to the Step Function    
    event["inferences"] = inferences.decode('utf-8')
    return {
        'statusCode': 200,
        'body': json.dumps(event)
    }

# ---------- 3) filterLowConfidence ----------

def filterLowConfidenceInf(event, context):
    # Grab the inferences from the event
    inferences = event.get("inferences")

    # If the pipeline passed inferences as a JSON string, parse it
    if isinstance(inferences, str):
        try:
            inferences = json.loads(inferences) # e.g. "[0.99, 0.01]"
        except Exception:
            pass  # will fail validation below if not a list

    # Basic validation
    if not isinstance(inferences, list) or not inferences:
        raise Exception("INFERENCES_MISSING_OR_INVALID")

    # Check if any values in our inferences are above THRESHOLD
    meets_threshold = max(inferences) >= THRESHOLD
    
    # If our threshold is met, pass our data back out of the
    # Step Function, else, end the Step Function with an error
    if meets_threshold:
        pass
    else:
        raise("THRESHOLD_CONFIDENCE_NOT_MET")

    return {
        'statusCode': 200,
        'body': json.dumps(event)
    }
