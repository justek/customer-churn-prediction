"""Pobieranie, wczytywanie i czyszczenie danych Telco Customer Churn.

Uruchomienie (z katalogu głównego projektu):
    python -m src.data_loader

Skrypt pobiera dane do data/raw/ (jeśli ich brak), czyści je
i zapisuje wynik do data/processed/telco_clean.csv.
"""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from src.config import load_config, project_path

EXPECTED_COLUMNS = 21


def download_data(url: str, dest: Path) -> Path:
    """Pobierz surowe dane, jeśli jeszcze ich nie ma."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, dest)
    return dest


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Wczytaj surowy CSV (bez żadnych modyfikacji)."""
    cfg = load_config()
    path = path or project_path(cfg["data"]["raw_path"])
    df = pd.read_csv(path)
    if df.shape[1] != EXPECTED_COLUMNS:
        raise ValueError(f"Oczekiwano {EXPECTED_COLUMNS} kolumn, jest {df.shape[1]}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Wyczyść dane.

    - TotalCharges: tekst -> liczba. 11 pustych wartości to klienci z tenure=0
      (nowi, jeszcze bez rachunku), więc uzupełniamy je zerem zamiast usuwać.
    - Churn: "Yes"/"No" -> 1/0.
    - Usunięcie ewentualnych duplikatów.
    """
    cfg = load_config()
    target = cfg["target"]
    df = df.copy()

    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing = total.isna()
    if (df.loc[missing, "tenure"] != 0).any():
        raise ValueError("Braki w TotalCharges u klientów z tenure > 0 - sprawdź dane")
    df["TotalCharges"] = total.fillna(0.0)

    df[target] = df[target].map({"Yes": 1, "No": 0}).astype(int)
    df = df.drop_duplicates(subset=cfg["id_column"]).reset_index(drop=True)
    return df


def load_clean_data() -> pd.DataFrame:
    """Wczytaj dane po czyszczeniu (tworzy je, jeśli trzeba)."""
    cfg = load_config()
    processed = project_path(cfg["data"]["processed_path"])
    if not processed.exists():
        return build_processed_data()
    return pd.read_csv(processed)


def build_processed_data() -> pd.DataFrame:
    """Pełny proces: pobierz -> wczytaj -> wyczyść -> zapisz."""
    cfg = load_config()
    raw_path = download_data(cfg["data"]["source_url"], project_path(cfg["data"]["raw_path"]))
    df = clean_data(load_raw_data(raw_path))
    out = project_path(cfg["data"]["processed_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    data = build_processed_data()
    print(f"Zapisano {data.shape[0]} wierszy, {data.shape[1]} kolumn")
    print(f"Odsetek churn: {data[load_config()['target']].mean():.1%}")
