"""Trening, porównanie modeli, logowanie do MLflow i zapis najlepszego modelu.

Uruchomienie (z katalogu głównego projektu):
    python -m src.train            # pełne porównanie
    python -m src.train --quick    # szybki test (mało iteracji)

Zasady:
- strojenie (RandomizedSearchCV) i wybór modelu — wyłącznie na zbiorze treningowym (CV 5-fold),
- próg decyzyjny — z predykcji out-of-fold zbioru treningowego,
- zbiór testowy — tylko do końcowego raportu (nie wpływa na żadną decyzję).
"""
import argparse
import hashlib
import logging
import os
import platform
import time
import warnings
from datetime import datetime, timezone

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict

from src.config import load_config, project_path
from src.data_loader import load_clean_data
from src.evaluate import classification_metrics, meets_targets, threshold_for_recall
from src.features import split_data
from src.model import (ModelSpec, model_size_kb, model_specs, predict_time_ms, save_model)

logging.getLogger("mlflow").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def setup_mlflow(cfg: dict) -> str:
    """SQLite w katalogu projektu + artefakty w mlruns/ (ścieżki bezwzględne)."""
    m = cfg["modeling"]
    mlflow.set_tracking_uri(f"sqlite:///{project_path(m['mlflow_db'])}")
    name = m["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=project_path(m["mlflow_artifacts"]).as_uri())
    mlflow.set_experiment(name)
    return name


def run_one(spec: ModelSpec, X_train, y_train, X_test, y_test, cfg: dict, n_iter: int) -> tuple[dict, object]:
    """Strojenie + próg + metryki + koszty dla jednego modelu. Zwraca (wiersz wyników, model)."""
    rs = cfg["random_state"]
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=rs)
    pipe = spec.pipeline(cfg)

    t0 = time.perf_counter()
    if spec.params:
        search = RandomizedSearchCV(pipe, spec.params, n_iter=n_iter, scoring="roc_auc", cv=cv,
                                    n_jobs=-1, random_state=rs, refit=True)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        # .item() zamienia typy numpy na zwykłe liczby Pythona (czytelny JSON i wydruk)
        best_params = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                       for k, v in search.best_params_.items()}
        i = search.best_index_
        cv_auc, cv_std = search.cv_results_["mean_test_score"][i], search.cv_results_["std_test_score"][i]
    else:
        model, best_params = pipe, {}
    search_time = time.perf_counter() - t0

    # predykcje out-of-fold (każdy klient oceniony przez model, który go nie widział)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    if not spec.params:
        fold_auc = [classification_metrics(y_train.iloc[v], oof[v])["roc_auc"] for _, v in cv.split(X_train, y_train)]
        cv_auc, cv_std = float(np.mean(fold_auc)), float(np.std(fold_auc))
    if np.ptp(oof) < 0.01:
        threshold = 0.5   # model o stałych predykcjach (Dummy) — dobór progu nie ma sensu
    else:
        threshold = threshold_for_recall(y_train, oof, cfg["modeling"]["target_recall"])

    # końcowy model na całym zbiorze treningowym (pomiar czasu treningu = Green IT)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    test_proba = model.predict_proba(X_test)[:, 1]
    row = {
        "model": spec.name, "rodzina": spec.family, "cechy": spec.feature_set,
        "cv_roc_auc": cv_auc, "cv_roc_auc_std": cv_std, "threshold": threshold,
        **{f"oof_{k}@0.5": v for k, v in classification_metrics(y_train, oof, 0.5).items() if k not in ("roc_auc", "pr_auc")},
        **{f"oof_{k}": v for k, v in classification_metrics(y_train, oof, threshold).items()},
        **{f"test_{k}": v for k, v in classification_metrics(y_test, test_proba, threshold).items()},
        "fit_time_s": fit_time, "search_time_s": search_time,
        "predict_ms_per_1000": predict_time_ms(model, X_test),
        "model_size_kb": model_size_kb(model),
        "n_features": len(model.named_steps["preprocess"].get_feature_names_out()),
        "params": best_params,
    }
    return row, model


def log_to_mlflow(row: dict, spec: ModelSpec, n_iter: int) -> str:
    with mlflow.start_run(run_name=spec.name) as run:
        mlflow.set_tags({"family": spec.family, "feature_set": spec.feature_set})
        mlflow.log_params({"model": spec.name, "feature_set": spec.feature_set, "scale": spec.scale,
                           "search_iterations": n_iter if spec.params else 0,
                           "n_features": row["n_features"], **row["params"]})
        mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in row.items()
                            if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)})
        return run.info.run_id


def select_best(results: pd.DataFrame, cfg: dict) -> pd.Series:
    """Najlepszy CV ROC-AUC; spośród modeli w granicy tolerancji — najszybszy w treningu.

    Modele bazowe (rodzina 'baseline') nie biorą udziału w wyborze.
    """
    m = cfg["modeling"]
    cand = results[results["rodzina"] != "baseline"]
    best_score = cand[f"cv_{m['selection_metric']}"].max()
    close = cand[cand[f"cv_{m['selection_metric']}"] >= best_score - m["selection_tolerance"]]
    return close.sort_values(["fit_time_s", "model_size_kb"]).iloc[0]


def build_metadata(best: pd.Series, results: pd.DataFrame, X_train, cfg: dict, run_id: str | None) -> dict:
    raw = project_path(cfg["data"]["raw_path"])
    m = cfg["modeling"]
    test = {k.removeprefix("test_"): float(best[k]) for k in best.index if k.startswith("test_")}
    leader = results[results["rodzina"] != "baseline"].sort_values("cv_roc_auc").iloc[-1]
    return {
        "model_name": best["model"],
        "model_family": best["rodzina"],
        "feature_set": best["cechy"],
        "params": best["params"],
        "threshold": float(best["threshold"]),
        "threshold_rule": f"najwyższy próg z recall >= {m['target_recall']} na predykcjach out-of-fold (train)",
        "selection_rule": (f"najwyższy CV ROC-AUC; modele w odległości <= {m['selection_tolerance']} "
                           f"uznane za równe -> najkrótszy czas treningu"),
        "best_cv_model": {"name": leader["model"], "cv_roc_auc": float(leader["cv_roc_auc"])},
        "metrics_cv": {"roc_auc": float(best["cv_roc_auc"]), "roc_auc_std": float(best["cv_roc_auc_std"]),
                       **{k.removeprefix("oof_"): float(best[k]) for k in best.index
                          if k.startswith("oof_") and "@" not in k and k != "oof_roc_auc"}},
        "metrics_test": test,
        "targets": m["targets"],
        "targets_met_test": meets_targets(test, m["targets"]),
        "green_it": {"fit_time_s": float(best["fit_time_s"]), "model_size_kb": float(best["model_size_kb"]),
                     "predict_ms_per_1000": float(best["predict_ms_per_1000"])},
        "input_columns": {c: str(t) for c, t in X_train.dtypes.items()},
        "n_features_after_preprocessing": int(best["n_features"]),
        "train_rows": int(len(X_train)),
        "data_sha256": hashlib.sha256(raw.read_bytes()).hexdigest() if raw.exists() else None,
        "random_state": cfg["random_state"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "mlflow_run_id": run_id,
    }


def run_experiments(n_iter: int | None = None, names: list[str] | None = None,
                    use_mlflow: bool = True, save: bool = True, verbose: bool = True):
    """Pełne porównanie modeli. Zwraca (tabela wyników, słownik modeli, metadane najlepszego)."""
    cfg = load_config()
    n_iter = n_iter or cfg["modeling"]["search_iterations"]
    X_train, X_test, y_train, y_test = split_data(load_clean_data(), cfg)
    if use_mlflow:
        setup_mlflow(cfg)

    rows, models, run_ids = [], {}, {}
    for spec in model_specs(cfg["random_state"]):
        if names and spec.name not in names:
            continue
        row, model = run_one(spec, X_train, y_train, X_test, y_test, cfg, n_iter)
        if use_mlflow:
            run_ids[spec.name] = log_to_mlflow(row, spec, n_iter)
        rows.append(row)
        models[spec.name] = model
        if verbose:
            print(f"{spec.name:22s} CV AUC {row['cv_roc_auc']:.4f} ± {row['cv_roc_auc_std']:.4f} | "
                  f"próg {row['threshold']:.3f} | trening {row['fit_time_s']:.2f}s "
                  f"| strojenie {row['search_time_s']:.0f}s", flush=True)

    results = pd.DataFrame(rows)
    best = select_best(results, cfg)
    metadata = build_metadata(best, results, X_train, cfg, run_ids.get(best["model"]))

    if use_mlflow:
        with mlflow.start_run(run_id=run_ids[best["model"]]):
            mlflow.set_tag("selected", "true")
            # MLflow 3 zapisuje modele bezpiecznym formatem skops: własne klasy trzeba wskazać jako zaufane
            mlflow.sklearn.log_model(models[best["model"]], name="model",
                                     input_example=X_train.head(3),
                                     skops_trusted_types=["numpy.dtype", "src.features.FeatureEngineer"])
    if save:
        save_model(models[best["model"]], metadata)
        out = project_path(cfg["paths"]["reports"]) / "model_comparison.csv"
        results.drop(columns=["params"]).to_csv(out, index=False)
    return results, models, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Porównanie modeli churn")
    parser.add_argument("--quick", action="store_true", help="3 iteracje strojenia (test)")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    results, _, meta = run_experiments(n_iter=3 if args.quick else None, use_mlflow=not args.no_mlflow)
    print(f"\nWybrany model: {meta['model_name']} (próg {meta['threshold']:.3f})")
    print("Test:", {k: round(v, 3) for k, v in meta["metrics_test"].items()})
    print("Cele spełnione (test):", meta["targets_met_test"])


if __name__ == "__main__":
    main()
