import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

def main():
    DATA_DIR = r"C:\Users\shaur\FraudDetectionProject\data"

    # 1. Load preprocessed data
    X_train = pd.read_csv(f"{DATA_DIR}\\X_train.csv")
    X_test  = pd.read_csv(f"{DATA_DIR}\\X_test.csv")
    y_train = pd.read_csv(f"{DATA_DIR}\\y_train.csv").iloc[:,0]
    y_test  = pd.read_csv(f"{DATA_DIR}\\y_test.csv").iloc[:,0]

    # 2. Train Isolation Forest on non-fraud data only
    clf = IsolationForest(
        n_estimators=100,
        max_samples='auto',
        contamination=len(y_train[y_train==1]) / len(y_train),
        random_state=42,
        n_jobs=-1
    )
    # Fit only on the “normal” (non-fraud) samples
    clf.fit(X_train[y_train == 0])

    # 3. Predict anomalies on test set
    #   IsolationForest.predict: +1 for normal, -1 for anomalies
    preds = clf.predict(X_test)
    # Convert to 0 (normal) / 1 (fraud) labels
    y_pred = (preds == -1).astype(int)

    # 4. Evaluation
    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=4))

    auc = roc_auc_score(y_test, clf.decision_function(X_test) * -1)
    print(f"\nROC-AUC Score: {auc:.4f}")

    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()
