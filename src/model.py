"""Definicje modeli, zapis i wczytywanie modelu z metadanymi."""
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import load_config, project_path
from src.features import build_pipeline

MODEL_FILE = "best_model.pkl"
METADATA_FILE = "metadata.json"


@dataclass
class ModelSpec:
    """Opis jednego eksperymentu: model, zestaw cech i przestrzeń hiperparametrów."""
    name: str
    family: str
    make: Callable[[], object]
    feature_set: str = "config"        # "config" = wybór z tygodnia 2, "raw" = cechy surowe
    scale: bool = True                 # drzewa nie potrzebują skalowania
    params: dict = field(default_factory=dict)   # pusty = bez strojenia

    def pipeline(self, cfg: dict | None = None) -> Pipeline:
        cfg = cfg or load_config()
        features = None if self.feature_set == "config" else []
        return build_pipeline(self.make(), features=features, scale=self.scale, cfg=cfg)


def model_specs(random_state: int = 42) -> list[ModelSpec]:
    """Modele porównywane w tygodniu 3.

    Cechy: modele liniowe i KNN korzystają z cech wybranych w tygodniu 2 (log stażu itp.),
    drzewa — z cech surowych (w 02_feature_engineering nowe cechy im nie pomagały).
    class_weight / scale_pos_weight są strojone jak każdy inny hiperparametr (klasy 73/27).
    """
    rs = random_state
    return [
        ModelSpec("Dummy", "baseline", lambda: DummyClassifier(strategy="prior"), feature_set="raw"),
        ModelSpec("LogReg (baseline)", "baseline",
                  lambda: LogisticRegression(max_iter=3000), feature_set="raw"),
        ModelSpec("LogReg", "linear", lambda: LogisticRegression(max_iter=3000), params={
            "model__C": loguniform(1e-3, 1e2),
            "model__class_weight": [None, "balanced"],
        }),
        ModelSpec("KNN", "neighbors", lambda: KNeighborsClassifier(), params={
            "model__n_neighbors": randint(5, 151),
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        }),
        ModelSpec("DecisionTree", "tree", lambda: DecisionTreeClassifier(random_state=rs),
                  feature_set="raw", scale=False, params={
            "model__max_depth": randint(2, 13),
            "model__min_samples_leaf": randint(5, 151),
            "model__class_weight": [None, "balanced"],
        }),
        ModelSpec("RandomForest", "ensemble",
                  lambda: RandomForestClassifier(random_state=rs, n_jobs=1),
                  feature_set="raw", scale=False, params={
            "model__n_estimators": randint(100, 501),
            "model__max_depth": [None, 4, 6, 8, 10, 12, 16],
            "model__min_samples_leaf": randint(1, 51),
            "model__max_features": ["sqrt", 0.3, 0.5],
            "model__class_weight": [None, "balanced", "balanced_subsample"],
        }),
        ModelSpec("HistGradientBoosting", "boosting",
                  lambda: HistGradientBoostingClassifier(random_state=rs),
                  feature_set="raw", scale=False, params={
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__max_iter": randint(100, 501),
            "model__max_leaf_nodes": randint(4, 64),
            "model__min_samples_leaf": randint(10, 151),
            "model__l2_regularization": loguniform(1e-3, 10),
            "model__class_weight": [None, "balanced"],
        }),
        ModelSpec("XGBoost", "boosting",
                  lambda: XGBClassifier(random_state=rs, n_jobs=1, tree_method="hist",
                                        eval_metric="logloss"),
                  feature_set="raw", scale=False, params={
            "model__n_estimators": randint(100, 601),
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__max_depth": randint(2, 8),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__min_child_weight": randint(1, 11),
            "model__reg_lambda": loguniform(1e-2, 10),
            "model__scale_pos_weight": [1.0, 2.77],   # 2.77 = stosunek klas 73/27
        }),
    ]


def model_size_kb(model) -> float:
    """Rozmiar modelu po serializacji joblib (kB) — do porównania Green IT."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.tell() / 1024


def predict_time_ms(model, X, repeats: int = 5) -> float:
    """Średni czas predykcji na 1000 klientów (ms)."""
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        model.predict_proba(X)
        times.append(time.perf_counter() - t)
    return float(np.median(times) / len(X) * 1000 * 1000)


def save_model(model, metadata: dict, folder: Path | None = None) -> Path:
    """Zapisz model (joblib) i metadane (JSON)."""
    folder = folder or project_path(load_config()["paths"]["models"])
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / MODEL_FILE)
    with open(folder / METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
    return folder / MODEL_FILE


def load_model(folder: Path | None = None) -> tuple[Pipeline, dict]:
    """Wczytaj model i metadane."""
    folder = folder or project_path(load_config()["paths"]["models"])
    model = joblib.load(folder / MODEL_FILE)
    with open(folder / METADATA_FILE, encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def predict_churn(model, metadata: dict, X) -> tuple[np.ndarray, np.ndarray]:
    """Prawdopodobieństwo churnu i decyzja (z progiem zapisanym w metadanych)."""
    proba = model.predict_proba(X)[:, 1]
    return proba, (proba >= metadata["threshold"]).astype(int)
