
import subprocess
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
import joblib
import json

# Optional: install imbalanced-learn if needed (run separately)
# subprocess.check_call([sys.executable, "-m", "pip", "install", "imbalanced-learn"])

def main():
    # 1. Load the dataset
    df = pd.read_excel("regulator_anomaly_dataset.xlsx")

    # Ensure required columns exist
    required_cols = {'fraud_flag', 'timestamp', 'tower_id'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # 2. Separate features (X) and target (y)
    X = df.drop("fraud_flag", axis=1).copy()
    y = df["fraud_flag"].copy()

    # 3. Apply one-hot encoding to 'tower_id'
    X = pd.get_dummies(X, columns=["tower_id"], drop_first=True)

    # 4. Drop the 'timestamp' column from features
    if "timestamp" in X.columns:
        X = X.drop("timestamp", axis=1)

    # 5. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. SMOTE to balance classes on training data
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print("\nShape of X_resampled (after SMOTE):", X_resampled.shape)
    print("Shape of y_resampled (after SMOTE):", y_resampled.shape)
    print("Class distribution after SMOTE:\n", y_resampled.value_counts())

    # 7. Logistic Regression model
    model_smote = LogisticRegression(
        random_state=42,
        solver="liblinear",
        max_iter=1000
    )

    # 8. Train model
    model_smote.fit(X_resampled, y_resampled)
    print("\nLogistic Regression model trained successfully with SMOTE-balanced data.")

    # 9. Evaluate on test set
    y_pred_smote = model_smote.predict(X_test)

    accuracy_smote = accuracy_score(y_test, y_pred_smote)
    precision_smote = precision_score(y_test, y_pred_smote, zero_division=0)
    recall_smote = recall_score(y_test, y_pred_smote, zero_division=0)
    f1_smote = f1_score(y_test, y_pred_smote, zero_division=0)

    print(f"\nModel performance after SMOTE:")
    print(f"Accuracy: {accuracy_smote:.4f}")
    print(f"Precision: {precision_smote:.4f}")
    print(f"Recall: {recall_smote:.4f}")
    print(f"F1-Score: {f1_smote:.4f}")

    # 10. Confusion matrix plot (optional)
    conf_matrix_smote = confusion_matrix(y_test, y_pred_smote)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        conf_matrix_smote,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted 0", "Predicted 1"],
        yticklabels=["Actual 0", "Actual 1"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (after SMOTE)")
    plt.tight_layout()
    plt.savefig("confusion_matrix_smote.png")
    plt.close()

    # 11. Save the trained model
    model_filename = "logistic_regression_smote_model.pkl"
    joblib.dump(model_smote, model_filename)
    print(f"Model saved successfully to {model_filename}")

    # 12. Save feature columns used during training
    feature_columns = list(X_train.columns)
    with open("feature_columns.json", "w") as f:
        json.dump(feature_columns, f)
    print("Feature columns saved to feature_columns.json")

if __name__ == "__main__":
    main()
