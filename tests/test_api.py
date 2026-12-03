from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

CUSTOMER = {
    "CreditScore": 619,
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
}


def test_health():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_ok():
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0


def test_predict_invalid_gender():
    bad = {**CUSTOMER, "Gender": "X"}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
