"""Pomiar kosztu modeli (Green IT): czas i pamięć treningu, efficiency score, wykres.

Uruchomienie (po `python -m src.train`, bo parametry modeli są czytane z MLflow):
    python -m src.green_it

Efficiency score (wzór z kursu) = accuracy / (czas treningu [s] × pamięć [GB]).
- accuracy: predykcje out-of-fold ze zbioru treningowego przy wybranym progu,
- czas: mediana z wielu powtórzeń treningu z najlepszymi parametrami,
- pamięć: szczytowe zużycie RAM całego procesu (Python + biblioteki + dane + trening).
Każdy model jest mierzony w osobnym procesie, jeden po drugim, żeby pomiary się nie zakłócały.
"""
import ast
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src.config import load_config, project_path

REPEATS = 15


def parse_params(raw: dict) -> dict:
    """Parametry z MLflow są tekstem: '93' -> 93, 'None' -> None, 'sqrt' -> 'sqrt'."""
    out = {}
    for k, v in raw.items():
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def efficiency_score(accuracy: float, time_s: float, memory_gb: float) -> float:
    return accuracy / (time_s * memory_gb)


def measure(name: str, params: dict, repeats: int = REPEATS) -> dict:
    """Trening jednego modelu w bieżącym procesie: czas (mediana), CPU i szczyt pamięci."""
    from src.data_loader import load_clean_data
    from src.features import split_data
    from src.model import model_specs

    cfg = load_config()
    X_train, _, y_train, _ = split_data(load_clean_data(), cfg)
    spec = next(s for s in model_specs(cfg["random_state"]) if s.name == name)
    model = spec.pipeline(cfg).set_params(**{f"model__{k}": v for k, v in params.items()})
    model.fit(X_train, y_train)          # rozgrzewka: pierwszy trening ładuje biblioteki
    wall, cpu = [], []
    for _ in range(repeats):
        t, c = time.perf_counter(), time.process_time()
        model.fit(X_train, y_train)
        wall.append(time.perf_counter() - t)
        cpu.append(time.process_time() - c)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 1024**2 if sys.platform == "darwin" else peak / 1024   # macOS: bajty, Linux: kB
    return {"model": name, "fit_median_s": float(np.median(wall)), "fit_min_s": min(wall),
            "fit_max_s": max(wall), "cpu_median_s": float(np.median(cpu)), "peak_ram_mb": peak_mb}


def tuned_params(cfg: dict) -> dict[str, dict]:
    """Najlepsze hiperparametry każdego modelu z ostatniego przebiegu w MLflow."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    from mlflow.tracking import MlflowClient

    client = MlflowClient(f"sqlite:///{project_path(cfg['modeling']['mlflow_db'])}")
    exp = client.get_experiment_by_name(cfg["modeling"]["experiment"])
    skip = {"model", "feature_set", "scale", "search_iterations", "n_features"}
    out: dict[str, dict] = {}
    for run in client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"]):
        p = run.data.params
        out.setdefault(p["model"], parse_params({k: v for k, v in p.items() if k not in skip}))
    return out


def plot(df: pd.DataFrame, best: str, folder) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src import eda

    eda.set_style()
    d = df[df["model"] != "Dummy"].sort_values("efficiency")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, col, title, fmt in [(axes[0], "fit_median_s", "Czas treningu [s]", "{:.3f}"),
                                (axes[1], "peak_ram_mb", "Szczyt pamięci [MB]", "{:.0f}"),
                                (axes[2], "efficiency", "Efficiency score (więcej = lepiej)", "{:.0f}")]:
        bars = ax.barh(d["model"], d[col], height=0.6,
                       color=[eda.STAY if m == best else eda.AXIS for m in d["model"]])
        ax.bar_label(bars, labels=[fmt.format(v).replace(".", ",") for v in d[col]], padding=4, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, d[col].max() * 1.2)
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    fig.suptitle("Wykres 33. Koszt treningu modeli (niebieski = model wybrany)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    eda.save_fig(fig, "green_33_efficiency", folder)


def main() -> None:
    cfg = load_config()
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        print(json.dumps(measure(sys.argv[2], json.loads(sys.argv[3]))))
        return

    reports = project_path(cfg["paths"]["reports"])
    comparison = pd.read_csv(reports / "model_comparison.csv")
    params = tuned_params(cfg)
    rows = []
    for name in comparison["model"]:
        res = subprocess.run([sys.executable, "-m", "src.green_it", "--worker", name, json.dumps(params[name])],
                             capture_output=True, text=True, check=True, cwd=project_path("."))
        rows.append(json.loads(res.stdout.strip().splitlines()[-1]))
    df = pd.DataFrame(rows).merge(
        comparison[["model", "cv_roc_auc", "oof_accuracy", "model_size_kb", "search_time_s"]], on="model")
    df["efficiency"] = [efficiency_score(a, t, m / 1024)
                        for a, t, m in zip(df["oof_accuracy"], df["fit_median_s"], df["peak_ram_mb"])]
    df.to_csv(reports / "green_it.csv", index=False)
    with open(project_path(cfg["paths"]["models"]) / "metadata.json", encoding="utf-8") as f:
        plot(df, json.load(f)["model_name"], project_path(cfg["paths"]["figures"]))
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
