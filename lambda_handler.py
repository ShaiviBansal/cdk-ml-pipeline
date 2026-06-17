import json
import pickle
import numpy as np

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoders.json") as f:
    encoders = json.load(f)

with open("feature_cols.json") as f:
    feature_cols = json.load(f)


def encode_input(data):
    row = []
    for col in feature_cols:
        value = data.get(col)
        if col in encoders:
            if value not in encoders[col]:
                raise ValueError(f"Unknown category '{value}' for column '{col}'")
            row.append(encoders[col][value])
        else:
            row.append(float(value))
    return row


def handler(event, context):
    try:
        if "body" in event:
            body = json.loads(event["body"]) if isinstance(event["body"], str) else event["body"]
        else:
            body = event

        encoded_row = encode_input(body)
        X = np.array([encoded_row])

        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])

        result = {
            "prediction": ">50K" if prediction == 1 else "<=50K",
            "probability_above_50k": round(probability, 4),
        }

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(result),
        }

    except Exception as e:
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(e)}),
        }