from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

BASE_V = {f"v{i}": 0.0 for i in range(1, 29)}


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_approve_normal_transaction():
    payload = {"time_elapsed_sec": 10, "amount": 20.0, **BASE_V}
    res = client.post("/score", json=payload)
    data = res.json()
    assert res.status_code == 200
    assert data["decision"] == "APPROVE"
    assert data["reason_codes"] == []
    assert data["latency_ms"] < 50.0


def test_block_fraud_transaction_with_shap():
    fraud_v = {**BASE_V, "v14": -5.5, "v17": -4.8, "v12": -4.2, "v4": 3.5}
    payload = {"time_elapsed_sec": 11, "amount": 450.0, **fraud_v}
    res = client.post("/score", json=payload)
    data = res.json()
    assert res.status_code == 200
    assert data["decision"] == "BLOCK"
    assert len(data["reason_codes"]) > 0
    assert "feature" in data["reason_codes"][0]

