from fastapi.testclient import TestClient
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.serving.main import app

client = TestClient(app)


def test_home():
    r = client.get("/")
    assert r.status_code == 200
    assert "ChurnSight" in r.json()["status"]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert "status" in r.json()


def test_metrics():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "api_requests_total" in r.text


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    assert "model_type" in r.json()


def test_predict_no_model():
    r = client.post("/predict", json={
        "tenure": 12,
        "MonthlyCharges": 65.5,
        "TotalCharges": 786.0,
        "gender": 1,
        "Partner": 0,
        "Dependents": 0,
        "PhoneService": 1,
        "PaperlessBilling": 1
    })
    assert r.status_code in [200, 503]


def test_predict_invalid():
    r = client.post("/predict", json={
        "tenure": -1,
        "MonthlyCharges": 65.5,
        "TotalCharges": 786.0,
        "gender": 1,
        "Partner": 0,
        "Dependents": 0,
        "PhoneService": 1,
        "PaperlessBilling": 1
    })
    assert r.status_code == 422