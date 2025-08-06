import pandas as pd
import numpy as np

def main():
    RAW_PATH = r"C:\Users\shaur\FraudDetectionProject\data\PS_20174392719_1491204439457_log.csv"
    OUT_PATH = r"C:\Users\shaur\FraudDetectionProject\data\paysim_fe.csv"


    # 1. Load raw data
    df = pd.read_csv(RAW_PATH)

    # 2. Amount-to-Balance Ratios
    df['orig_amt_ratio'] = df['amount'] / (df['oldbalanceOrg'] + 1)
    df['dest_amt_ratio'] = df['amount'] / (df['oldbalanceDest'] + 1)

    # 3. Sort for sequence features
    df = df.sort_values(['nameOrig', 'step'])

    # 4. step_diff: difference in step per origin
    df['step_diff'] = df.groupby('nameOrig')['step'].diff().fillna(df['step'])

    # 5. txn_count_orig & mean_amt_orig
    df['txn_count_orig'] = df.groupby('nameOrig').cumcount()

    # Use expanding().mean() instead of cummean()
    df['mean_amt_orig'] = (
        df.groupby('nameOrig')['amount']
          .expanding()
          .mean()
          .reset_index(level=0, drop=True)
    )

    # 6. txn_count_dest
    df['txn_count_dest'] = df.groupby('nameDest').cumcount()

    # 7. Balance jumps
    df['org_balance_jump']  = df['newbalanceOrig']  - df['oldbalanceOrg']
    df['dest_balance_jump'] = df['newbalanceDest'] - df['oldbalanceDest']

    # 8. One-hot encode 'type'
    type_dummies = pd.get_dummies(df['type'], prefix='type')
    df = pd.concat([df.drop(columns=['type']), type_dummies], axis=1)

    # 9. Drop original ID columns and the secondary fraud flag
    df = df.drop(columns=['nameOrig', 'nameDest', 'isFlaggedFraud'])

    # 10. Save engineered dataset
    df.to_csv(OUT_PATH, index=False)
    print(f"Feature‐engineered data saved to: {OUT_PATH}")

if __name__ == "__main__":
    main()
