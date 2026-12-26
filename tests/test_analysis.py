"""Testy funkcji analizy wyników (src/analysis.py)."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.analysis import error_types, feature_origin, gains_curve, group_shap, miss_rate_by, plot_force

INPUT = ["tenure", "Contract", "PaymentMethod", "MonthlyCharges"]


def test_feature_origin_maps_onehot_and_derived():
    assert feature_origin("Contract_One year", INPUT) == "Contract"
    assert feature_origin("PaymentMethod_Credit card (automatic)", INPUT) == "PaymentMethod"
    assert feature_origin("log_tenure", INPUT) == "tenure"
    assert feature_origin("MonthlyCharges", INPUT) == "MonthlyCharges"


def test_group_shap_preserves_total_contribution():
    names = ["tenure", "log_tenure", "Contract_One year", "Contract_Two year", "MonthlyCharges"]
    values = np.array([[0.1, 0.2, -0.3, 0.4, 0.5], [1.0, -1.0, 0.0, 0.5, -0.5]])
    grouped = group_shap(values, names, INPUT)
    assert list(grouped.columns) == ["tenure", "Contract", "MonthlyCharges"]
    np.testing.assert_allclose(grouped.sum(axis=1), values.sum(axis=1))
    np.testing.assert_allclose(grouped["Contract"], [0.1, 0.5])

    merged = group_shap(values, names, INPUT, groups={"staż i umowa": ["tenure", "Contract"]})
    # wiersz 1: (0,1 + 0,2) + (-0,3 + 0,4) = 0,4;  wiersz 2: (1,0 - 1,0) + (0,0 + 0,5) = 0,5
    np.testing.assert_allclose(merged["staż i umowa"], [0.4, 0.5])
    np.testing.assert_allclose(merged.sum(axis=1), values.sum(axis=1))


def test_gains_curve_endpoints_and_perfect_ranking():
    y = np.array([1, 0, 1, 0, 0])
    contacted, captured = gains_curve(y, np.array([0.9, 0.1, 0.8, 0.2, 0.3]))
    assert contacted[0] == 0 and captured[0] == 0
    assert contacted[-1] == pytest.approx(1) and captured[-1] == pytest.approx(1)
    assert captured[2] == pytest.approx(1)   # idealny ranking: 2 z 5 klientów = 100% odchodzących


def test_error_types_and_miss_rate():
    y = np.array([1, 1, 0, 0])
    types = error_types(y, np.array([0.9, 0.1, 0.8, 0.2]), threshold=0.5)
    assert list(types) == ["TP", "FN", "FP", "TN"]
    df = pd.DataFrame({"segment": ["a", "b", "a", "b"], "typ": types})
    t = miss_rate_by(df, "segment")
    assert t.loc["a", "odsetek_przeoczonych"] == 0 and t.loc["b", "odsetek_przeoczonych"] == 1
    assert t["udzial_w_przeoczonych"].sum() == pytest.approx(1)


def test_plot_force_output_equals_base_plus_contributions():
    fig, ax = plt.subplots()
    values = np.array([0.8, -0.5, 0.3, -0.05, 0.02, 0.01, -0.01])
    names = [f"f{i}" for i in range(len(values))]
    fx = plot_force(ax, base=-1.5, values=values, names=names, data=np.arange(len(values)), top=2)
    assert fx == pytest.approx(-1.5 + values.sum())
    plt.close(fig)
