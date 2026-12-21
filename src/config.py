"""Wczytywanie konfiguracji projektu (config/config.yaml)."""
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: Path = CONFIG_PATH) -> dict:
    """Zwróć konfigurację jako słownik."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Zamień ścieżkę względną z configu na bezwzględną (niezależnie od cwd)."""
    return PROJECT_ROOT / relative
