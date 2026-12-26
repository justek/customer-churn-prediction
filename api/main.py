"""REST API do predykcji churnu (FastAPI).

Uruchomienie lokalne:
    uvicorn api.main:app --reload
Dokumentacja interaktywna (Swagger): http://127.0.0.1:8000/docs

Katalog z modelem można zmienić zmienną środowiskową MODEL_DIR (domyślnie models/ z configu).
"""
import logging
import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse

from api.schemas import BatchPrediction, BatchRequest, Customer, Health, ModelInfo, Prediction
from src.inference import load_model, model_version, predict_churn

logger = logging.getLogger("uvicorn.error")   # komunikaty trafiają do logów uvicorn


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Model wczytujemy raz, przy starcie serwera, a nie przy każdym zapytaniu."""
    folder = os.environ.get("MODEL_DIR") or None
    try:
        app.state.model, app.state.metadata = load_model(folder)
        app.state.version = model_version(folder)
        logger.info("Wczytano model %s (wersja %s)", app.state.metadata["model_name"], app.state.version)
    except Exception:   # serwer wstaje, ale /health zgłasza brak modelu (503)
        logger.exception("Nie udało się wczytać modelu")
        app.state.model = app.state.metadata = app.state.version = None
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Prawdopodobieństwo odejścia klienta operatora telekomunikacyjnego "
                "i decyzja, czy zaproponować mu ofertę retencyjną.",
    version="1.0.0",
    lifespan=lifespan,
)


def _require_model(request: Request):
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="Model nie jest wczytany")
    return request.app.state.model, request.app.state.metadata


def _predict(request: Request, customers: list[Customer]) -> list[Prediction]:
    model, metadata = _require_model(request)
    X = pd.DataFrame([c.model_dump() for c in customers], columns=list(metadata["input_columns"]))
    proba, decision = predict_churn(model, metadata, X)
    return [
        Prediction(churn_probability=round(float(p), 4), churn=bool(d),
                   threshold=round(metadata["threshold"], 4), model_version=request.app.state.version)
        for p, d in zip(proba, decision)
    ]


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=Health, summary="Czy serwis i model działają")
def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="Model nie jest wczytany")
    return Health(status="ok", model_loaded=True)


@app.get("/model/info", response_model=ModelInfo, summary="Informacje o wdrożonym modelu")
def model_info(request: Request):
    model, meta = _require_model(request)
    ignored = list(model.named_steps["features"].drop_columns or [])
    return ModelInfo(
        model_name=meta["model_name"],
        model_version=request.app.state.version,
        trained_at=meta["trained_at"],
        threshold=meta["threshold"],
        threshold_rule=meta["threshold_rule"],
        metrics_test=meta["metrics_test"],
        targets=meta["targets"],
        green_it=meta["green_it"],
        input_fields=[c for c in meta["input_columns"] if c not in ignored],
        ignored_fields=ignored,
        versions=meta["versions"],
    )


@app.post("/predict", response_model=Prediction, summary="Predykcja dla jednego klienta")
def predict(customer: Customer, request: Request):
    return _predict(request, [customer])[0]


@app.post("/predict/batch", response_model=BatchPrediction,
          summary="Predykcja dla wielu klientów (maks. 1000)")
def predict_batch(batch: BatchRequest, request: Request):
    predictions = _predict(request, batch.customers)
    return BatchPrediction(predictions=predictions, n_churn=sum(p.churn for p in predictions))
