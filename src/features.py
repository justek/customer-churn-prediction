"""Feature engineering i preprocessing (Pipeline + ColumnTransformer).

Cały preprocessing jest w obiektach sklearn, dzięki czemu:
- parametry (mediany, średnie, kategorie) są uczone TYLKO na zbiorze treningowym (brak data leakage),
- ten sam pipeline działa w notebooku, w treningu i w API (pojedynczy klient).

Wszystkie testowane cechy są w rejestrze CANDIDATE_FEATURES. Do modelu trafiają tylko te
wybrane w config.yaml (feature_engineering.features) — wybór uzasadnia 02_feature_engineering.ipynb.

Użycie:
    from src.features import split_data, build_pipeline
    X_train, X_test, y_train, y_test = split_data(df)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)
"""
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config

ADDON_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
TENURE_BINS = [-1, 6, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-6", "7-12", "13-24", "25-48", "49+"]


def _avg_charge(X: pd.DataFrame) -> pd.Series:
    """Średnia historyczna opłata miesięczna (dla tenure=0 = bieżąca opłata)."""
    return (X["TotalCharges"] / X["tenure"].replace(0, np.nan)).fillna(X["MonthlyCharges"])


# nazwa -> (typ, funkcja, uzasadnienie). Typ: "num" (liczbowa) lub "cat" (kategoryczna).
CANDIDATE_FEATURES: dict[str, tuple[str, Callable[[pd.DataFrame], pd.Series], str]] = {
    # --- cechy "biznesowe" z wniosków EDA ---
    "liczba_uslug_dodatkowych": (
        "num", lambda X: (X[ADDON_SERVICES] == "Yes").sum(axis=1),
        "więcej usług = większe przywiązanie (EDA: 52% -> 5% churnu)"),
    "nowy_klient": (
        "num", lambda X: (X["tenure"] <= 6).astype(int),
        "pierwsze półrocze = 53% churnu"),
    "tenure_grupa": (
        "cat", lambda X: pd.cut(X["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str),
        "nieliniowy spadek ryzyka ze stażem (przedziały)"),
    "umowa_miesieczna_swiatlowod": (
        "num", lambda X: ((X["Contract"] == "Month-to-month")
                          & (X["InternetService"] == "Fiber optic")).astype(int),
        "najbardziej ryzykowna kombinacja (55% churnu)"),
    "platnosc_automatyczna": (
        "num", lambda X: X["PaymentMethod"].str.contains("automatic").astype(int),
        "płatność automatyczna 15-17% vs e-czek 45%"),
    "srednia_oplata": (
        "num", _avg_charge,
        "średnia historyczna opłata"),
    "zmiana_oplaty": (
        "num", lambda X: X["MonthlyCharges"] - _avg_charge(X),
        "czy klientowi wzrosła cena (bieżąca - średnia)"),
    # --- transformacje i interakcje ---
    "log_tenure": (
        "num", lambda X: np.log1p(X["tenure"]),
        "ryzyko spada najszybciej w pierwszych miesiącach -> skala logarytmiczna"),
    "log_TotalCharges": (
        "num", lambda X: np.log1p(X["TotalCharges"]),
        "silnie prawoskośny rozkład"),
    "m2m_x_log_tenure": (
        "num", lambda X: (X["Contract"] == "Month-to-month").astype(int) * np.log1p(X["tenure"]),
        "staż chroni inaczej przy umowie miesięcznej niż przy długoterminowej"),
}


def split_data(df: pd.DataFrame, cfg: dict | None = None):
    """Podział train/test ze stratyfikacją (stały random_state z configu)."""
    cfg = cfg or load_config()
    target, id_col = cfg["target"], cfg["id_column"]
    X = df.drop(columns=[target, id_col], errors="ignore")
    y = df[target]
    return train_test_split(
        X, y, test_size=cfg["test_size"], stratify=y, random_state=cfg["random_state"]
    )


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Dodaje wybrane cechy z CANDIDATE_FEATURES i usuwa zbędne kolumny.

    Transformacja jest bezstanowa (liczona wiersz po wierszu), więc nie ma ryzyka
    przecieku informacji ze zbioru testowego.

    Parametry
    ---------
    features : list[str] | None
        Nazwy cech z CANDIDATE_FEATURES do dodania.
    simplify_categories : bool
        "No internet service" / "No phone service" -> "No". Ta informacja jest już
        w InternetService / PhoneService, więc nie dublujemy jej w 7 kolumnach.
    drop_columns : list[str] | None
        Kolumny do usunięcia (np. cechy bez związku z churnem).
    """

    def __init__(self, features: list[str] | None = None, simplify_categories: bool = True,
                 drop_columns: list[str] | None = None):
        self.features = features
        self.simplify_categories = simplify_categories
        self.drop_columns = drop_columns

    def fit(self, X, y=None):
        unknown = set(self.features or []) - set(CANDIDATE_FEATURES)
        if unknown:
            raise ValueError(f"Nieznane cechy: {sorted(unknown)}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # nowe cechy liczymy przed uproszczeniem kategorii i przed usuwaniem kolumn
        for name in self.features or []:
            X[name] = CANDIDATE_FEATURES[name][1](X)

        if self.simplify_categories:
            for col in ADDON_SERVICES:
                X[col] = X[col].replace("No internet service", "No")
            X["MultipleLines"] = X["MultipleLines"].replace("No phone service", "No")

        if self.drop_columns:
            X = X.drop(columns=[c for c in self.drop_columns if c in X.columns])
        return X


def feature_lists(features: list[str] | None = None, drop_columns: list[str] | None = None,
                  cfg: dict | None = None) -> tuple[list[str], list[str]]:
    """Zwróć (numeryczne, kategoryczne) kolumny po FeatureEngineer."""
    cfg = cfg or load_config()
    f = cfg["features"]
    numeric = f["numeric"] + f["binary_numeric"]
    categorical = list(f["categorical"])
    for name in features or []:
        (numeric if CANDIDATE_FEATURES[name][0] == "num" else categorical).append(name)
    drop = set(drop_columns or [])
    return [c for c in numeric if c not in drop], [c for c in categorical if c not in drop]


def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    """ColumnTransformer: imputacja + skalowanie (num) i imputacja + one-hot (kat).

    Imputery są zabezpieczeniem dla API (dane od użytkownika mogą mieć braki);
    w zbiorze treningowym braków nie ma.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ]
    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(model, features: list[str] | None = None, drop_columns: list[str] | None = None,
                   scale: bool = True, cfg: dict | None = None) -> Pipeline:
    """Pełny pipeline: FeatureEngineer -> ColumnTransformer -> model.

    Bez argumentów features/drop_columns używa wyboru z config.yaml (feature_engineering).
    """
    cfg = cfg or load_config()
    fe_cfg = cfg.get("feature_engineering", {})
    if features is None:
        features = fe_cfg.get("features", [])
    if drop_columns is None:
        drop_columns = fe_cfg.get("drop_columns", [])
    numeric, categorical = feature_lists(features, drop_columns, cfg)
    return Pipeline([
        ("features", FeatureEngineer(features=features, drop_columns=drop_columns)),
        ("preprocess", build_preprocessor(numeric, categorical, scale=scale)),
        ("model", model),
    ])
