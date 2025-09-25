import json

THRESHOLD = 0.93

def lambda_handler(event, context):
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
