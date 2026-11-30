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

