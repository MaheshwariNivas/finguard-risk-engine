import os
import pandas as pd
import psycopg2

DB_CONFIG = {
    "dbname": os.getenv("PGDATABASE", "finguard_db"),
    "user": os.getenv("PGUSER", "rama"),
}


def main():
    conn = psycopg2.connect(**DB_CONFIG)
    query = """
        SELECT t.transaction_id, t.time_elapsed_sec, t.amount, t.is_fraud,
               e.tx_count_1h, e.amount_mean_1h, e.amount_diff_1h,
               e.sec_since_last_tx, e.is_rapid_burst
        FROM transactions t
        JOIN engineered_features e ON t.transaction_id = e.transaction_id
        ORDER BY t.time_elapsed_sec, t.transaction_id;
    """
    df = pd.read_sql(query, conn)
    conn.close()

    # 1. Class Imbalance
    total = len(df)
    frauds = df["is_fraud"].sum()
    print(f"Total rows: {total} | Frauds: {frauds} ({frauds / total * 100:.4f}%)\n")

    # 2. Temporal Drift Check (First 80% vs Last 20%)
    split = int(total * 0.8)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]
    print(f"Train (first 80%) fraud rate: {train_df['is_fraud'].mean() * 100:.4f}%")
    print(f"Test  (last 20%)  fraud rate: {test_df['is_fraud'].mean() * 100:.4f}%\n")

    # 3. Feature Signal Check (Normal vs Fraud averages)
    print("Average feature values (0 = Normal, 1 = Fraud):")
    cols = ["amount", "tx_count_1h", "amount_diff_1h", "sec_since_last_tx", "is_rapid_burst"]
    print(df.groupby("is_fraud")[cols].mean().round(2))


if __name__ == "__main__":
    main()

