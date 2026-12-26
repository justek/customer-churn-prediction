"""Testy pomiaru Green IT."""
import pytest

from src.green_it import efficiency_score, measure, parse_params


def test_parse_params_restores_types():
    raw = {"C": "0.98", "n_neighbors": "93", "class_weight": "None", "max_features": "sqrt"}
    assert parse_params(raw) == {"C": 0.98, "n_neighbors": 93, "class_weight": None, "max_features": "sqrt"}


def test_efficiency_score_prefers_cheaper_model():
    assert efficiency_score(0.8, 2.0, 0.5) == pytest.approx(0.8)
    assert efficiency_score(0.8, 0.1, 0.5) > efficiency_score(0.8, 0.2, 0.5)


def test_measure_returns_positive_costs():
    m = measure("LogReg", {"C": 1.0}, repeats=2)
    assert m["fit_min_s"] <= m["fit_median_s"] <= m["fit_max_s"]
    assert m["fit_min_s"] > 0 and m["peak_ram_mb"] > 0
