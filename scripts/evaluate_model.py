import os
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
    auc
)
import matplotlib.pyplot as plt

def main():
    # ─── Paths ─────────────────────────────────────────────
    DATA_DIR   = r"C:\Users\shaur\FraudDetectionProject\data"
    MODELS_DIR = r"C:\Users\shaur\FraudDetectionProject\models"

    # ─── 1. Load test data ───────────────────────────────────
    X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test_fe.csv"))
    y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test_fe.csv")).iloc[:,0]

    # ─── 2. Load artifacts ───────────────────────────────────
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    model  = joblib.load(os.path.join(MODELS_DIR, "iforest.joblib"))

    # ─── 3. Scale test features ──────────────────────────────
    X_test_scaled = scaler.transform(X_test)

    # ─── 4. Predict & score ──────────────────────────────────
    preds_raw = model.predict(X_test_scaled)           # +1 normal, -1 anomaly
    y_pred_default = (preds_raw == -1).astype(int)
    # decision_function: higher = more normal → we invert
    scores = -model.decision_function(X_test_scaled)

    # ─── 5. Batch metrics at default threshold ──────────────
    print("=== Classification Report (Default cutoff) ===")
    print(classification_report(y_test, y_pred_default, digits=4))
    print("ROC-AUC:", roc_auc_score(y_test, scores))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_default))

    # ─── 6. Precision–Recall curve & F1-based threshold ─────
    precision, recall, thresholds = precision_recall_curve(y_test, scores)
    pr_auc = auc(recall, precision)
    print(f"\nPrecision–Recall AUC: {pr_auc:.4f}")

    # Compute F1 for each threshold
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
    # thresholds array is one shorter than precision/recall arrays
    best_idx = np.nanargmax(f1_scores[:-1])  # ignore last point where threshold is undefined
    best_threshold = thresholds[best_idx]
    print(f"\nBest threshold (max F1): {best_threshold:.4f}")
    print(f"At this threshold → Precision: {precision[best_idx]:.4f}, Recall: {recall[best_idx]:.4f}, F1: {f1_scores[best_idx]:.4f}")

    # ─── 7. Plot Precision–Recall curve ──────────────────────
    plt.figure()
    plt.plot(recall, precision, label=f"PR AUC = {pr_auc:.4f}")
    plt.scatter(recall[best_idx], precision[best_idx],
                label=f"Best F1 = {f1_scores[best_idx]:.4f}", color='red')
    plt.title("Precision–Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()
