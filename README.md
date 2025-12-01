
# Logistic Regression + SMOTE Fraud Model API

This package contains:
- `train_model.py`: script to train the Logistic Regression model with SMOTE on `regulator_anomaly_dataset.xlsx`.
- `app.py`: Flask application exposing a `/predict` endpoint.
- `requirements.txt`: Python dependencies.
- `sample_request.json`: example payload format for the `/predict` endpoint.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the model

Make sure `regulator_anomaly_dataset.xlsx` is in the same folder, then run:

```bash
python train_model.py
```

This will:
- Train a Logistic Regression model with SMOTE.
- Save the model to `logistic_regression_smote_model.pkl`.
- Save the feature columns to `feature_columns.json`.
- Save a confusion matrix image to `confusion_matrix_smote.png` (optional).

## 3. Run the Flask API

```bash
python app.py
```

The API will be available at `http://0.0.0.0:5000` (or `http://localhost:5000`).

- Health check: `GET /health`
- Prediction: `POST /predict`

### Example `curl` for prediction

```bash
curl -X POST http://localhost:5000/predict         -H "Content-Type: application/json"         -d @sample_request.json
```

### Payload format

The API accepts JSON in any of these forms:

1. `{"data": [ {..record1..}, {..record2..} ]}`
2. `[ {..record1..}, {..record2..} ]`
3. `{..single_record..}`

Each record should contain:
- `timestamp` (string) — will be parsed then dropped (not used as a feature).
- `tower_id` (string) — will be one-hot encoded as in training.
- All other numeric feature columns present in your original dataset (except `fraud_flag`).

The API returns:

```json
{
  "predictions": [0, 1, ...],
  "fraud_probabilities": [0.12, 0.87, ...]
}
```

Adapt the field names in `sample_request.json` (`feature_1`, `feature_2`, etc.) to match your real dataset columns.
