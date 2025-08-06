# scripts/train_ensemble_fast.py

import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

def main():
    # ─── Paths ──────────────────────────────────────────────────────
    DATA_DIR = r"C:\Users\shaur\FraudDetectionProject\data"
    MODELS_DIR = r"C:\Users\shaur\FraudDetectionProject\models"
    os.makedirs(MODELS_DIR, exist_ok=True)

    FE_CSV = os.path.join(DATA_DIR, "paysim_fe.csv")
    df = pd.read_csv(FE_CSV)

    # ─── Split Data ──────────────────────────────────────────────────
    y = df["isFraud"]
    X = df.drop(columns=["isFraud"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # ─── Scaling ─────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ─── Train Isolation Forest ─────────────────────────────────────
    iforest = IsolationForest(
        n_estimators=50,  # Reduced for speed
        contamination=y_train.mean(),
        random_state=42,
        n_jobs=-1
    )
    iforest.fit(X_train_scaled[y_train == 0])
    iforest_scores = -iforest.decision_function(X_test_scaled)

    # ─── Train LOF ───────────────────────────────────────────────────
    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=y_train.mean(),
        novelty=True
    )
    lof.fit(X_train_scaled[y_train == 0])
    lof_scores = -lof.decision_function(X_test_scaled)

    # ─── Ensemble Scores ─────────────────────────────────────────────
    ensemble_scores = (iforest_scores + lof_scores) / 2
    y_pred = (ensemble_scores > np.percentile(ensemble_scores, 98.7)).astype(int)  # Tune this threshold

    print("=== Classification Report (Ensemble - Fast) ===")
    print(classification_report(y_test, y_pred, digits=4))

    print(f"\nROC‑AUC Score: {roc_auc_score(y_test, ensemble_scores):.4f}")
    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    # ─── Save Artifacts ──────────────────────────────────────────────
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler_ensemble_fast.joblib"))
    joblib.dump(iforest, os.path.join(MODELS_DIR, "iforest_fast.joblib"))
    joblib.dump(lof, os.path.join(MODELS_DIR, "lof_fast.joblib"))
    print("\n✅ Fast ensemble models saved.")

if __name__ == "__main__":
    main()
