import os
import pytest
import psycopg2


@pytest.fixture
def cur():
    conn = psycopg2.connect(
        dbname=os.getenv("PGDATABASE", "finguard_db"),
        user=os.getenv("PGUSER", "rama"),
        password=os.getenv("DB_PASS", "finguard123"),
        host=os.getenv("PGHOST", "localhost"),
    )
    with conn.cursor() as cursor:
        yield cursor
    conn.close()


def test_row_count(cur):
    cur.execute("SELECT COUNT(*) FROM engineered_features;")
    assert cur.fetchone()[0] == 284_807


def test_first_row_no_leakage(cur):
    cur.execute(
        "SELECT tx_count_1h, amount_mean_1h, sec_since_last_tx "
        "FROM engineered_features WHERE transaction_id = 1;"
    )
    tx_count, mean_amt, sec_since = cur.fetchone()
    assert tx_count == 0
    assert mean_amt == 0.0
    assert sec_since == 999999


def test_valid_burst_flag(cur):
    cur.execute("SELECT COUNT(*) FROM engineered_features WHERE is_rapid_burst NOT IN (0, 1);")
    assert cur.fetchone()[0] == 0

from src.features.streaming_window import StreamingRiskWindow


def test_streaming_window_matches_sql(cur):
    cur.execute(
        """
        SELECT t.time_elapsed_sec, t.amount::DOUBLE PRECISION,
               e.tx_count_1h, e.amount_mean_1h, e.sec_since_last_tx, e.is_rapid_burst
        FROM transactions t
        JOIN engineered_features e ON t.transaction_id = e.transaction_id
        ORDER BY t.time_elapsed_sec, t.transaction_id
        LIMIT 500;
        """
    )
    window = StreamingRiskWindow(window_sec=3600)
    for sec, amt, sql_cnt, sql_mean, sql_lag, sql_burst in cur.fetchall():
        py_feat = window.score_and_update(sec, amt)
        assert py_feat["tx_count_1h"] == sql_cnt
        assert abs(py_feat["amount_mean_1h"] - sql_mean) < 1e-6
        assert py_feat["sec_since_last_tx"] == sql_lag
        assert py_feat["is_rapid_burst"] == sql_burst

