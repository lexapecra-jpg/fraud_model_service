
# Fraud Model Service

This project trains a Logistic Regression model with SMOTE on `regulator_anomaly_dataset.xlsx`
and serves it via a Flask API.

## Project Path on Your Mac

Place all files in this folder:

`/Users/macbookpro/Documents/2024_M3/CC/FORMATION/ARTIFICIAL INTELLIGENCE TRAINING BY TRAININGCRED/ML_ARCEP/MODELS/fraud_model_service`

And ensure your dataset is here as:

`/Users/macbookpro/Documents/2024_M3/CC/FORMATION/ARTIFICIAL INTELLIGENCE TRAINING BY TRAININGCRED/ML_ARCEP/MODELS/fraud_model_service/regulator_anomaly_dataset.xlsx`

## Files

- `train_model_smote.py` : Train the model and save artifacts (`logistic_regression_smote_model.pkl`, `model_columns.pkl`)
- `app.py`               : Flask application exposing `/health` and `/predict` endpoints
- `requirements.txt`     : Python dependencies

## Usage

1. Install dependencies

   pip install -r requirements.txt

2. Train the model

   python train_model_smote.py

3. Run the API

   python app.py
