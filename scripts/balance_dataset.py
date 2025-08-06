import pandas as pd
import os

def balance_paysim(input_path='data/PS_20174392719_1491204439457_log.csv',
                   output_path='data/paysim_balanced.csv'):
    # Load dataset
    df = pd.read_csv(input_path)

    # Separate fraud and non-fraud
    fraud = df[df['isFraud'] == 1]
    non_fraud = df[df['isFraud'] == 0]

    # Randomly sample non-fraud to match fraud count
    non_fraud_sampled = non_fraud.sample(n=len(fraud), random_state=42)

    # Combine into balanced dataset
    balanced_df = pd.concat([fraud, non_fraud_sampled], axis=0)

    # Shuffle rows
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save balanced dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    balanced_df.to_csv(output_path, index=False)

    print(f"✅ Balanced dataset saved to: {output_path}")
    print(f"➡️ Fraud records: {len(fraud)}, Non-fraud records: {len(non_fraud_sampled)}")

if __name__ == "__main__":
    balance_paysim()
