"""Testy API (FastAPI TestClient — bez uruchamiania serwera, działają też w CI)."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import HIGH_RISK_EXAMPLE
from src.inference import load_model, predict_churn

LOW_RISK = {
    **HIGH_RISK_EXAMPLE,
    "tenure": 65, "Contract": "Two year", "InternetService": "DSL",
    "OnlineSecurity": "Yes", "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
    "PaymentMethod": "Credit card (automatic)", "PaperlessBilling": "No",
    "MonthlyCharges": 60.0, "TotalCharges": 3900.0,
}


@pytest.fixture
def client():
    with TestClient(app) as c:    # "with" uruchamia lifespan, czyli wczytanie modelu
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["model_name"] == "LogReg"
    assert 0 < info["threshold"] < 1
    assert info["metrics_test"]["roc_auc"] >= info["targets"]["roc_auc"]
    assert set(info["ignored_fields"]) == {"gender", "PhoneService"}
    assert "tenure" in info["input_fields"] and "gender" not in info["input_fields"]


def test_predict_high_and_low_risk(client):
    high = client.post("/predict", json=HIGH_RISK_EXAMPLE).json()
    low = client.post("/predict", json=LOW_RISK).json()
    assert high["churn"] is True and high["churn_probability"] > 0.6
    assert low["churn"] is False and low["churn_probability"] < 0.1
    assert high["model_version"] == low["model_version"]


def test_predict_matches_model_directly(client):
    """API nie może zmieniać wyniku: ta sama predykcja co bezpośrednio z pipeline'u."""
    model, meta = load_model()
    X = pd.DataFrame([HIGH_RISK_EXAMPLE], columns=list(meta["input_columns"]))
    proba, _ = predict_churn(model, meta, X)
    api_proba = client.post("/predict", json=HIGH_RISK_EXAMPLE).json()["churn_probability"]
    assert api_proba == pytest.approx(proba[0], abs=1e-4)


def test_optional_ignored_fields_do_not_change_prediction(client):
    base = client.post("/predict", json=HIGH_RISK_EXAMPLE).json()
    full = client.post("/predict", json={**HIGH_RISK_EXAMPLE, "gender": "Female", "PhoneService": "Yes"}).json()
    assert full["churn_probability"] == base["churn_probability"]


@pytest.mark.parametrize("change", [
    {"Contract": "Monthly"},                        # spoza listy dozwolonych wartości
    {"tenure": -1},                                 # poza zakresem
    {"MonthlyCharges": "dużo"},                     # zły typ
    {"SeniorCitizen": 2},
    {"Tenure": 5},                                  # literówka w nazwie pola (extra="forbid")
    {"InternetService": "No"},                      # usługi internetowe = "Yes" przy braku internetu
    {"OnlineSecurity": "No internet service"},      # brak internetu, a InternetService = Fiber optic
    {"PhoneService": "No"},                         # sprzeczne z MultipleLines = "No"
])
def test_invalid_input_returns_422(client, change):
    r = client.post("/predict", json={**HIGH_RISK_EXAMPLE, **change})
    assert r.status_code == 422


def test_missing_field_returns_422(client):
    payload = {k: v for k, v in HIGH_RISK_EXAMPLE.items() if k != "tenure"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert any(err["loc"][-1] == "tenure" for err in r.json()["detail"])


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [HIGH_RISK_EXAMPLE, LOW_RISK]})
    assert r.status_code == 200
    body = r.json()
    assert [p["churn"] for p in body["predictions"]] == [True, False]
    assert body["n_churn"] == 1
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422


def test_missing_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))      # pusty katalog = brak modelu
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=HIGH_RISK_EXAMPLE).status_code == 503
