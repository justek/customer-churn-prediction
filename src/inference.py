"""Wczytywanie zapisanego modelu i predykcja — bez zależności treningowych.

Ten moduł importuje API i obraz Dockera. Celowo nie importuje xgboost, mlflow ani
definicji modeli z src/model.py, dzięki czemu obraz zawiera tylko to, co potrzebne
do predykcji (Green IT: mniejszy obraz, szybszy start).
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import load_config, project_path

MODEL_FILE = "best_model.pkl"
METADATA_FILE = "metadata.json"


def default_model_dir() -> Path:
    return project_path(load_config()["paths"]["models"])


def load_model(folder: Path | None = None) -> tuple[Pipeline, dict]:
    """Wczytaj model i metadane.

    Uwaga: joblib/pickle wykonuje kod przy wczytywaniu — wczytujemy wyłącznie własny
    plik z repozytorium, nigdy plik przesłany przez użytkownika.
    """
    folder = Path(folder) if folder else default_model_dir()
    model = joblib.load(folder / MODEL_FILE)
    with open(folder / METADATA_FILE, encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def model_version(folder: Path | None = None) -> str:
    """Wersja modelu = pierwsze 12 znaków SHA-256 pliku (zmienia się przy każdym retreningu)."""
    folder = Path(folder) if folder else default_model_dir()
    return hashlib.sha256((folder / MODEL_FILE).read_bytes()).hexdigest()[:12]


def predict_churn(model, metadata: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Prawdopodobieństwo churnu i decyzja (z progiem zapisanym w metadanych)."""
    proba = model.predict_proba(X)[:, 1]
    return proba, (proba >= metadata["threshold"]).astype(int)
