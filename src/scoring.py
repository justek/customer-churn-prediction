"""Ocena wielu klientów z pliku CSV (logika dashboardu, bez Streamlit).

Wczytanie pliku -> kontrola danych (te same reguły co w API) -> predykcja -> wyjaśnienie wyniku.
"""
import csv
import io

import numpy as np
import pandas as pd
from pydantic import ValidationError

from api.schemas import Customer
from src.analysis import group_shap
from src.inference import predict_churn

ID_COLUMN = "customerID"
TARGET = "Churn"
FIELDS = list(Customer.model_fields)
REQUIRED = [name for name, f in Customer.model_fields.items() if f.is_required()]

# skorelowane cechy pokazujemy razem, bo ich pojedyncze wkłady mylą (wniosek z 04_analysis)
FACTOR_GROUPS = {
    "Usługi i cena": ["InternetService", "MonthlyCharges", "StreamingTV", "StreamingMovies", "MultipleLines"],
    "Staż": ["tenure", "Contract × tenure"],
}
FACTOR_LABELS = {
    "Contract": "Typ umowy", "TotalCharges": "Suma opłat", "PaperlessBilling": "E-faktura",
    "PaymentMethod": "Metoda płatności", "OnlineSecurity": "Ochrona online", "OnlineBackup": "Kopia zapasowa",
    "DeviceProtection": "Ochrona urządzeń", "TechSupport": "Wsparcie techniczne",
    "SeniorCitizen": "Senior", "Partner": "Partner", "Dependents": "Osoby na utrzymaniu",
}


class InputFileError(ValueError):
    """Pliku nie da się użyć (zły format albo brak kolumn)."""


def read_csv(content: bytes) -> pd.DataFrame:
    """Wczytaj CSV z przecinkami albo ze średnikami (polski Excel: średnik i przecinek dziesiętny)."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1250", errors="replace")
    if not text.strip():
        raise InputFileError("Plik jest pusty.")
    header = text.splitlines()[0]
    semicolon = header.count(";") > header.count(",")
    try:
        df = pd.read_csv(io.StringIO(text), sep=";" if semicolon else ",", decimal="," if semicolon else ".")
    except (pd.errors.ParserError, csv.Error) as err:
        raise InputFileError(f"Nie udało się odczytać pliku CSV: {err}") from err
    if df.empty:
        raise InputFileError("Plik nie zawiera żadnych klientów.")
    return df


def _error_text(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        field = ".".join(map(str, e["loc"]))
        if not field:
            parts.append(e["msg"].removeprefix("Value error, "))
        elif e["type"] == "literal_error":
            parts.append(f"{field}: niedozwolona wartość {e['input']!r}")
        else:
            parts.append(f"{field}: nieprawidłowa wartość {e['input']!r}")
    return "; ".join(parts)


def validate_customers(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zwróć (poprawni klienci, odrzucone wiersze z powodem). Nic nie znika po cichu.

    Dodatkowe kolumny w pliku są pomijane. Kolumna Churn, jeśli jest, zostaje w wyniku jako 0/1.
    """
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise InputFileError("W pliku brakuje kolumn: " + ", ".join(missing))

    df = raw.reset_index(drop=True).copy()
    # jak w clean_data: nowy klient (staż 0) nie ma jeszcze rachunku
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = total.mask(total.isna() & (df["tenure"] == 0), 0.0)
    ids = df[ID_COLUMN].astype(str) if ID_COLUMN in df else pd.Series([f"wiersz {i + 2}" for i in df.index])

    present = [c for c in FIELDS if c in df.columns]
    good, bad = [], []
    for i, record in enumerate(df[present].to_dict("records")):
        record = {k: (None if pd.isna(v) else v) for k, v in record.items()}
        try:
            good.append((i, Customer(**record).model_dump()))
        except ValidationError as err:
            bad.append({"wiersz w pliku": i + 2, ID_COLUMN: ids[i], "powód": _error_text(err)})

    valid = pd.DataFrame([r for _, r in good], columns=FIELDS)
    rows = [i for i, _ in good]
    valid.insert(0, ID_COLUMN, ids.iloc[rows].to_numpy())
    if TARGET in df.columns:
        actual = df[TARGET].map({"Yes": 1, "No": 0, 1: 1, 0: 0})
        if actual.notna().all():
            valid[TARGET] = actual.iloc[rows].astype(int).to_numpy()
    return valid, pd.DataFrame(bad, columns=["wiersz w pliku", ID_COLUMN, "powód"])


def score(model, metadata: dict, customers: pd.DataFrame) -> pd.DataFrame:
    """Dodaj kolumnę `ryzyko` i posortuj od najbardziej zagrożonych."""
    proba, _ = predict_churn(model, metadata, customers[FIELDS])
    return customers.assign(ryzyko=proba).sort_values("ryzyko", ascending=False, kind="stable").reset_index(drop=True)


def explain(model, customers: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Wkład czynników w ryzyko (log-szanse) względem przeciętnego klienta z `reference`.

    Dla modelu liniowego współczynnik × (wartość - średnia) to dokładnie wartości SHAP
    przy niezależnych cechach, więc biblioteka shap nie jest potrzebna.
    """
    prep, clf = model[:-1], model[-1]
    names = list(model.named_steps["preprocess"].get_feature_names_out())
    center = np.asarray(prep.transform(reference[FIELDS])).mean(axis=0)
    values = (np.asarray(prep.transform(customers[FIELDS])) - center) * clf.coef_[0]
    return group_shap(values, names, FIELDS, FACTOR_GROUPS).rename(columns=FACTOR_LABELS)


def quality(customers: pd.DataFrame, selected: pd.Series) -> dict[str, float] | None:
    """Recall i precision wyboru, jeśli plik zawiera faktyczne odejścia."""
    if TARGET not in customers or not selected.any() or not customers[TARGET].any():
        return None
    hits = int((customers[TARGET] == 1)[selected].sum())
    return {"trafione": hits, "odeszlo": int(customers[TARGET].sum()),
            "recall": hits / customers[TARGET].sum(), "precision": hits / selected.sum()}


def break_even_risk(cost: float, value: float, success: float) -> float:
    """Najniższe ryzyko, przy którym oferta się zwraca: ryzyko × skuteczność × zysk >= koszt."""
    return cost / (success * value)


def campaign_curve(customers: pd.DataFrame, cost: float, value: float, success: float) -> pd.DataFrame:
    """Spodziewany zysk kampanii w zależności od liczby klientów (od najbardziej zagrożonych).

    Założenia: koszt ponosimy przy każdym kontakcie, a oferta zatrzymuje odsetek `success` klientów,
    którzy inaczej by odeszli. Działa dzięki temu, że prawdopodobieństwa modelu są skalibrowane.
    Jeśli plik zawiera faktyczne odejścia, kolumna `zysk_faktyczny` pokazuje wynik policzony na nich.
    """
    d = customers.sort_values("ryzyko", ascending=False, kind="stable")
    n = np.arange(len(d) + 1)
    total = lambda s: np.concatenate([[0.0], np.cumsum(s.to_numpy(dtype=float))])
    out = pd.DataFrame({"klienci": n, "ryzyko": np.concatenate([[np.nan], d["ryzyko"].to_numpy()]),
                        "zysk": total(d["ryzyko"]) * success * value - n * cost})
    if TARGET in d:
        out["zysk_faktyczny"] = total(d[TARGET]) * success * value - n * cost
    return out
