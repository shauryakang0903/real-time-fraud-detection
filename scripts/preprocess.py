import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def main():
    DATA_DIR = r"C:\Users\shaur\FraudDetectionProject\data"
    FE_PATH  = f"{DATA_DIR}\\paysim_fe.csv"

    # 1. Load the feature-engineered data
    df = pd.read_csv(FE_PATH)

    # 2. Separate target
    y = df['isFraud']
    X = df.drop(columns=['isFraud'])

    # 3. Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 4. Scale numeric features (all columns are numeric now)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # 5. Save processed data
    pd.DataFrame(X_train_scaled, columns=X.columns)\
      .to_csv(f"{DATA_DIR}\\X_train_fe.csv", index=False)
    pd.DataFrame(X_test_scaled,  columns=X.columns)\
      .to_csv(f"{DATA_DIR}\\X_test_fe.csv",  index=False)
    y_train.to_csv(f"{DATA_DIR}\\y_train_fe.csv", index=False)
    y_test.to_csv(f"{DATA_DIR}\\y_test_fe.csv",   index=False)

    print("Preprocessing of feature-engineered data complete. Files saved:")
    print(" - X_train_fe.csv, X_test_fe.csv, y_train_fe.csv, y_test_fe.csv")

if __name__ == "__main__":
    main()
