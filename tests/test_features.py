"""Testy danych i pipeline'u cech (uruchomienie: pytest)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import load_config
from src.data_loader import clean_data, load_clean_data
from src.features import CANDIDATE_FEATURES, FeatureEngineer, build_pipeline, split_data


@pytest.fixture(scope="module")
def data():
    return load_clean_data()


@pytest.fixture(scope="module")
def split(data):
    return split_data(data)


def test_clean_data_has_no_missing_and_binary_target(data):
    assert data.isna().sum().sum() == 0
    assert set(data["Churn"].unique()) == {0, 1}
    assert data["customerID"].is_unique


def test_clean_data_fills_blank_total_charges_with_zero():
    raw = pd.DataFrame({"customerID": ["a"], "tenure": [0], "TotalCharges": [" "], "Churn": ["No"]})
    out = clean_data(raw)
    assert out.loc[0, "TotalCharges"] == 0.0
    assert out.loc[0, "Churn"] == 0


def test_split_is_stratified_and_reproducible(data, split):
    X_train, X_test, y_train, y_test = split
    assert len(X_test) == pytest.approx(0.2 * len(data), abs=1)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert "Churn" not in X_train.columns and "customerID" not in X_train.columns
    assert X_test.index.equals(split_data(data)[1].index)


def test_feature_engineer_adds_all_candidates_without_nan(split):
    X_train = split[0]
    out = FeatureEngineer(features=list(CANDIDATE_FEATURES)).fit_transform(X_train)
    for name in CANDIDATE_FEATURES:
        assert name in out.columns
        assert out[name].notna().all(), name


def test_feature_engineer_simplifies_and_drops(split):
    out = FeatureEngineer(drop_columns=["gender"]).fit_transform(split[0])
    assert "gender" not in out.columns
    assert "No internet service" not in set(out["OnlineSecurity"])
    assert "No phone service" not in set(out["MultipleLines"])


def test_unknown_feature_name_raises(split):
    with pytest.raises(ValueError):
        FeatureEngineer(features=["nie_ma_takiej"]).fit(split[0])


def test_pipeline_uses_config_and_predicts_probabilities(split):
    X_train, X_test, y_train, _ = split
    pipe = build_pipeline(LogisticRegression(max_iter=3000)).fit(X_train, y_train)
    names = set(pipe.named_steps["preprocess"].get_feature_names_out())
    assert set(load_config()["feature_engineering"]["features"]) <= names
    assert not any(n.startswith("gender") for n in names)
    proba = pipe.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(X_test),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_pipeline_handles_single_client_with_unseen_category(split):
    X_train, X_test, y_train, _ = split
    pipe = build_pipeline(LogisticRegression(max_iter=3000)).fit(X_train, y_train)
    one = X_test.iloc[[0]].copy()
    one["PaymentMethod"] = "Bitcoin"  # kategoria, której nie było w treningu
    assert 0 <= pipe.predict_proba(one)[0, 1] <= 1
