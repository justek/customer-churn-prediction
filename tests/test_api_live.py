"""Test działającego serwera przez HTTP (biblioteka requests).

Pomijany, gdy nie ustawiono API_URL. Przykład:
    uvicorn api.main:app                      # albo: docker run -p 8000:8000 churn-api
    API_URL=http://127.0.0.1:8000 pytest tests/test_api_live.py -v
"""
import os

import pytest
import requests

from api.schemas import HIGH_RISK_EXAMPLE

API_URL = os.environ.get("API_URL", "").rstrip("/")
pytestmark = pytest.mark.skipif(not API_URL, reason="ustaw API_URL, żeby testować działający serwer")


def test_live_health():
    r = requests.get(f"{API_URL}/health", timeout=5)
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_live_model_info():
    r = requests.get(f"{API_URL}/model/info", timeout=5)
    assert r.status_code == 200 and r.json()["model_name"]


def test_live_predict_and_validation():
    r = requests.post(f"{API_URL}/predict", json=HIGH_RISK_EXAMPLE, timeout=5)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1 and body["churn"] is True

    bad = requests.post(f"{API_URL}/predict", json={**HIGH_RISK_EXAMPLE, "tenure": -5}, timeout=5)
    assert bad.status_code == 422


def test_live_latency():
    """Odpowiedź w czasie akceptowalnym dla systemu CRM (z zapasem na sieć)."""
    r = requests.post(f"{API_URL}/predict", json=HIGH_RISK_EXAMPLE, timeout=5)
    assert r.elapsed.total_seconds() < 0.5
