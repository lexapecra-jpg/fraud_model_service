
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import json

app = Flask(__name__)

# Load model and feature columns
MODEL_PATH = "logistic_regression_smote_model.pkl"
FEATURE_COLUMNS_PATH = "feature_columns.json"

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Could not load model from {MODEL_PATH}: {e}")

try:
    with open(FEATURE_COLUMNS_PATH, "r") as f:
        FEATURE_COLUMNS = json.load(f)
except Exception as e:
    raise RuntimeError(f"Could not load feature columns from {FEATURE_COLUMNS_PATH}: {e}")

def preprocess_records(records):
    """
    Preprocess incoming records so that they match the training pipeline.

    Expected:
    - Each record is a dict with at least 'timestamp', 'tower_id' and other numeric features.
    - 'fraud_flag' should NOT be included in the payload.
    """
    # Build DataFrame
    df = pd.DataFrame(records)

    # Drop fraud_flag if user accidentally sends it
    if "fraud_flag" in df.columns:
        df = df.drop("fraud_flag", axis=1)

    # Ensure timestamp is parsed (will be dropped anyway, but this is safer)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Apply one-hot encoding on tower_id as in training
    if "tower_id" in df.columns:
        df = pd.get_dummies(df, columns=["tower_id"], drop_first=True)

    # Drop timestamp (was not used for training)
    if "timestamp" in df.columns:
        df = df.drop("timestamp", axis=1)

    # Align with training feature columns (order and missing columns)
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    return df

@app.route("/", methods=["GET"])
def index():
    """Simple HTML form UI for manual testing in the browser."""
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    """JSON API endpoint for predictions."""
    try:
        payload = request.get_json()

        if payload is None:
            return jsonify({"error": "No JSON payload provided."}), 400

        # Accept three formats:
        # 1) { "data": [ {..}, {..} ] }
        # 2) [ {..}, {..} ]
        # 3) { ..single record.. }
        if isinstance(payload, dict) and "data" in payload:
            records = payload["data"]
        elif isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            records = [payload]
        else:
            return jsonify({"error": "Invalid JSON format."}), 400

        if not records:
            return jsonify({"error": "No records to predict."}), 400

        X_input = preprocess_records(records)

        # Predict
        y_pred = model.predict(X_input)
        # Optional: probabilities for the positive class (fraud_flag = 1)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_input)[:, 1].tolist()
        else:
            y_prob = None

        response = {
            "predictions": y_pred.tolist(),
        }
        if y_prob is not None:
            response["fraud_probabilities"] = y_prob

        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict_form", methods=["POST"])
def predict_form():
    """Handle form submission from the HTML UI and render prediction on the page."""
    try:
        # Basic example fields - adapt names to your real dataset columns
        timestamp = request.form.get("timestamp")
        tower_id = request.form.get("tower_id")
        feature_1 = request.form.get("feature_1")
        feature_2 = request.form.get("feature_2")
        feature_3 = request.form.get("feature_3")

        record = {}
        if timestamp:
            record["timestamp"] = timestamp
        if tower_id:
            record["tower_id"] = tower_id

        # Convert numeric features if provided
        for name, value in [("feature_1", feature_1), ("feature_2", feature_2), ("feature_3", feature_3)]:
            if value is not None and value != "":
                try:
                    record[name] = float(value)
                except ValueError:
                    # If conversion fails, ignore and let preprocessing handle missing value
                    pass

        X_input = preprocess_records([record])

        y_pred = model.predict(X_input)[0]
        if hasattr(model, "predict_proba"):
            y_prob = float(model.predict_proba(X_input)[0, 1])
        else:
            y_prob = None

        return render_template(
            "index.html",
            prediction=y_pred,
            fraud_probability=y_prob,
            form_data=record
        )
    except Exception as e:
        return render_template("index.html", error=str(e))

if __name__ == "__main__":
    # Debug mode for development. Set to False in production.
    app.run(host="0.0.0.0", port=5000, debug=True)
