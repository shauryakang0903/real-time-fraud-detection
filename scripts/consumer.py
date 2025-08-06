# scripts/consumer.py

import os
import json
import joblib
import pandas as pd
import numpy as np
import csv
from kafka import KafkaConsumer, KafkaProducer

def main():
    # Load tuned model and scaler
    scaler = joblib.load("models/scaler_tuned_if.joblib")
    model = joblib.load("models/iforest_tuned.joblib")
    feature_names = list(scaler.feature_names_in_)

    # Set up Kafka consumer
    consumer = KafkaConsumer(
        'transactions',
        bootstrap_servers='localhost:9092',
        auto_offset_reset='earliest',
        enable_auto_commit=True,
        group_id='fraud-detector',
        value_deserializer=lambda m: json.loads(m.decode('utf-8'))
    )

    # Optional: send fraud alerts
    producer = KafkaProducer(
        bootstrap_servers='localhost:9092',
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )

    threshold = -0.2464  # Best F1 threshold from evaluation
    total = 0
    frauds = 0

    # Output CSV for dashboard
    results_path = os.path.join("data", "streamed_results.csv")
    os.makedirs("data", exist_ok=True)

    # Create CSV with headers if not exists
    if not os.path.exists(results_path):
        with open(results_path, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["step", "amount", "score", "is_fraud"])
            writer.writeheader()

    print("🚀 Consumer started — listening on topic 'transactions'...")

    try:
        for msg in consumer:
            record = msg.value
            total += 1

            # Prepare features
            df = pd.DataFrame([record])
            df = df.reindex(columns=feature_names, fill_value=0.0)

            try:
                X_scaled = scaler.transform(df)
                score = model.decision_function(X_scaled)[0]
            except Exception as e:
                print(f"⚠️ Skipping due to error: {e}")
                continue

            is_fraud = int(score < threshold)

            # Save to CSV for dashboard
            with open(results_path, mode='a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=["step", "amount", "score", "is_fraud"])
                writer.writerow({
                    "step": record.get("step"),
                    "amount": record.get("amount"),
                    "score": float(score),
                    "is_fraud": is_fraud
                })

            if is_fraud:
                frauds += 1
                print(f"❗ Fraud detected! score={score:.4f}, step={record.get('step')}, amount={record.get('amount')}")
                producer.send('fraud_alerts', value={
                    'transaction': record,
                    'anomaly_score': float(score)
                })
            else:
                print(f"✅ Legitimate (score={score:.4f}, step={record.get('step')}, amount={record.get('amount')})")

            if total % 1000 == 0:
                print(f"📊 Processed: {total} | Frauds detected: {frauds}")

    except KeyboardInterrupt:
        print("👋 Interrupted by user.")

    finally:
        print(f"\n✅ Done. Total processed: {total}, Total frauds: {frauds}")
        consumer.close()
        producer.flush()
        print("👋 Consumer stopped.")

if __name__ == "__main__":
    main()
