"""Metryki klasyfikacji i dobór progu decyzyjnego."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    """Metryki dla klasy 1 (odchodzi) przy danym progu + metryki niezależne od progu."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def threshold_for_recall(y_true, proba, target_recall: float = 0.75) -> float:
    """Najwyższy próg, przy którym recall >= target_recall.

    Najwyższy taki próg daje najlepszą precision spośród progów spełniających cel recall
    (im niższy próg, tym więcej ofert retencyjnych trafia do klientów, którzy i tak by zostali).
    Próg dobieramy na predykcjach out-of-fold ze zbioru treningowego — NIGDY na zbiorze testowym.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # recall[i] odpowiada thresholds[i] (ostatni punkt krzywej nie ma progu)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        return float(thresholds.min())
    return float(thresholds[ok[-1]])


def meets_targets(metrics: dict[str, float], targets: dict[str, float]) -> dict[str, bool]:
    """Czy metryki spełniają cele z README / config.yaml."""
    return {name: metrics[name] >= value for name, value in targets.items()}
