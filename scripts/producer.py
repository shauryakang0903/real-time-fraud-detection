# scripts/producer.py

import json
import time
import pandas as pd
from kafka import KafkaProducer

def main():
    # 1. Configure Kafka producer
    producer = KafkaProducer(
        bootstrap_servers='localhost:9092',
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )

    # 2. Load the feature-engineered CSV
    csv_path = r"C:\Users\shaur\FraudDetectionProject\data\paysim_fe.csv"
    df = pd.read_csv(csv_path)

    # 3. Stream each row to the 'transactions' topic
    for i, record in enumerate(df.to_dict(orient='records')):
        producer.send('transactions', value=record)

        # progress log every 1,000 messages
        if i and i % 1000 == 0:
            print(f"Streamed {i} messages")

        time.sleep(0.01)  # simulate real-time arrival

    producer.flush()
    print("Finished streaming all feature-engineered transactions.")

if __name__ == '__main__':
    main()
