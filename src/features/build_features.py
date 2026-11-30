import os
import psycopg2

DB_CONFIG = {
    "dbname": os.getenv("PGDATABASE", "finguard_db"),
    "user": os.getenv("PGUSER", "rama"),
}

SQL = """
DROP TABLE IF EXISTS engineered_features;

CREATE TABLE engineered_features (
    transaction_id INTEGER PRIMARY KEY REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    tx_count_1h INTEGER NOT NULL,
    amount_mean_1h DOUBLE PRECISION NOT NULL,
    amount_diff_1h DOUBLE PRECISION NOT NULL,
    sec_since_last_tx INTEGER NOT NULL,
    is_rapid_burst SMALLINT NOT NULL
);

WITH stats AS (
    SELECT
        transaction_id,
        time_elapsed_sec,
        amount::DOUBLE PRECISION AS amount,
        COUNT(*) OVER w AS tx_count_1h,
        COALESCE(AVG(amount) OVER w, 0.0)::DOUBLE PRECISION AS amount_mean_1h,
        LAG(time_elapsed_sec) OVER (ORDER BY time_elapsed_sec, transaction_id) AS prev_sec
    FROM transactions
    WINDOW w AS (
        ORDER BY time_elapsed_sec
        RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW
        EXCLUDE GROUP
    )
)
INSERT INTO engineered_features
SELECT
    transaction_id,
    tx_count_1h,
    amount_mean_1h,
    amount - amount_mean_1h AS amount_diff_1h,
    COALESCE(time_elapsed_sec - prev_sec, 999999) AS sec_since_last_tx,
    CASE
        WHEN (time_elapsed_sec - prev_sec) <= 2 AND amount > 100 THEN 1
        ELSE 0
    END AS is_rapid_burst
FROM stats;
"""


def main():
    conn = psycopg2.connect(**DB_CONFIG)
    with conn:
        with conn.cursor() as cur:
            print("Building engineered_features...")
            cur.execute(SQL)
            cur.execute("SELECT COUNT(*) FROM engineered_features;")
            count = cur.fetchone()[0]
            print(f"Done! Created {count} rows.")
    conn.close()


if __name__ == "__main__":
    main()

