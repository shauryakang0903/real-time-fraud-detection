import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.base import BaseEstimator

# Wrapper class to allow tuning IsolationForest on unsupervised data
class IFWrapper(IsolationForest, BaseEstimator):
    def fit(self, X, y=None):
        return super().fit(X)

    def predict(self, X):
        return (super().predict(X) == -1).astype(int)

def main():
    # ─── Paths ─────────────────────────────
    DATA_DIR = r"C:\Users\shaur\FraudDetectionProject\data"
    MODELS_DIR = r"C:\Users\shaur\FraudDetectionProject\models"
    os.makedirs(MODELS_DIR, exist_ok=True)

    FE_CSV = os.path.join(DATA_DIR, "paysim_fe.csv")  # Using imbalanced dataset

    # ─── Load feature-engineered data ──────
    df = pd.read_csv(FE_CSV)
    y_full = df["isFraud"]
    X_full = df.drop(columns=["isFraud"])

    # ─── Sample subset for faster tuning ───
    print("📉 Sampling 50,000 records for tuning...")
    df_sample = df.sample(n=50000, random_state=42)
    X_sample = df_sample.drop(columns=["isFraud"])
    y_sample = df_sample["isFraud"]

    # ─── Split and scale sample ────────────
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        X_sample, y_sample, test_size=0.2, stratify=y_sample, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled_s = scaler.fit_transform(X_train_s)
    X_test_scaled_s = scaler.transform(X_test_s)

    # ─── Tune Isolation Forest ─────────────
    print("🔍 Starting fast hyperparameter tuning...")

    param_grid = {
        "n_estimators": [100],
        "max_samples": [0.75],
        "contamination": [0.01, 0.025]
    }

    grid = GridSearchCV(
        estimator=IFWrapper(random_state=42),
        param_grid=param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )
    grid.fit(X_train_scaled_s, y_train_s)

    print(f"✅ Best params: {grid.best_params_}")

    # ─── Use best params on full data ──────
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
        X_full, y_full, test_size=0.2, stratify=y_full, random_state=42
    )

    scaler_full = StandardScaler()
    X_train_scaled = scaler_full.fit_transform(X_train_full)
    X_test_scaled = scaler_full.transform(X_test_full)

    best_params = grid.best_params_
    clf = IsolationForest(
        n_estimators=best_params["n_estimators"],
        max_samples=best_params["max_samples"],
        contamination=best_params["contamination"],
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train_scaled[y_train_full == 0])  # train only on non-fraud

    # ─── Evaluate ──────────────────────────
    preds = clf.predict(X_test_scaled)
    y_pred = (preds == -1).astype(int)
    scores = clf.decision_function(X_test_scaled) * -1

    print("\n=== Classification Report (Tuned) ===")
    print(classification_report(y_test_full, y_pred, digits=4))

    auc = roc_auc_score(y_test_full, scores)
    print(f"\nROC‑AUC Score: {auc:.4f}")
    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test_full, y_pred))

    # ─── Save Artifacts ────────────────────
    joblib.dump(scaler_full, os.path.join(MODELS_DIR, "scaler_tuned_if.joblib"))
    joblib.dump(clf, os.path.join(MODELS_DIR, "iforest_tuned.joblib"))
    print("\n📦 Artifacts saved to models/")

if __name__ == "__main__":
    main()
