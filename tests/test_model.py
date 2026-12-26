"""Testy metryk, doboru progu, zapisu i wczytywania modelu."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import load_config, project_path
from src.data_loader import load_clean_data
from src.evaluate import classification_metrics, meets_targets, threshold_for_recall
from src.features import build_pipeline, split_data
from src.model import METADATA_FILE, MODEL_FILE, load_model, model_specs, predict_churn, save_model


@pytest.fixture(scope="module")
def split():
    return split_data(load_clean_data())


def test_threshold_for_recall_reaches_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    proba = np.clip(y * 0.3 + rng.normal(0.35, 0.2, 2000), 0, 1)
    t = threshold_for_recall(y, proba, target_recall=0.75)
    assert classification_metrics(y, proba, t)["recall"] >= 0.75
    # nieco wyższy próg nie spełnia już celu (wybraliśmy najwyższy możliwy)
    assert classification_metrics(y, proba, t + 0.02)["recall"] < 0.75


def test_classification_metrics_perfect_and_targets():
    y = np.array([0, 0, 1, 1])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["recall"] == 1.0 and m["precision"] == 1.0
    assert meets_targets(m, {"recall": 0.75, "precision": 0.5}) == {"recall": True, "precision": True}


def test_model_specs_has_at_least_five_tuned_algorithms():
    tuned = [s for s in model_specs() if s.params]
    assert len(tuned) >= 5
    assert len({s.name for s in model_specs()}) == len(model_specs())


def test_save_and_load_roundtrip(tmp_path, split):
    X_train, X_test, y_train, _ = split
    pipe = build_pipeline(LogisticRegression(max_iter=3000)).fit(X_train, y_train)
    save_model(pipe, {"threshold": 0.3, "model_name": "test"}, tmp_path)
    assert (tmp_path / MODEL_FILE).exists() and (tmp_path / METADATA_FILE).exists()
    loaded, meta = load_model(tmp_path)
    proba, decision = predict_churn(loaded, meta, X_test)
    assert np.allclose(proba, pipe.predict_proba(X_test)[:, 1])
    assert np.array_equal(decision, (proba >= 0.3).astype(int))


@pytest.mark.skipif(not (project_path(load_config()["paths"]["models"]) / MODEL_FILE).exists(),
                    reason="brak zapisanego modelu (uruchom: python -m src.train)")
def test_saved_best_model_matches_metadata(split):
    X_train, X_test, _, y_test = split
    model, meta = load_model()
    assert 0 < meta["threshold"] < 1
    assert list(meta["input_columns"]) == list(X_train.columns)
    proba, _ = predict_churn(model, meta, X_test)
    m = classification_metrics(y_test, proba, meta["threshold"])
    assert m["roc_auc"] == pytest.approx(meta["metrics_test"]["roc_auc"], abs=1e-6)
    assert m["recall"] == pytest.approx(meta["metrics_test"]["recall"], abs=1e-6)
