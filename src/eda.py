"""Funkcje pomocnicze do analizy eksploracyjnej (notebook 01_eda.ipynb)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import chi2_contingency

# Paleta: kolor oznacza zawsze tę samą grupę klientów.
STAY = "#257de0"     # Churn = 0 (zostaje)
CHURN = "#f47230"    # Churn = 1 (odchodzi)
CHURN_COLORS = {0: STAY, 1: CHURN}
CHURN_LABELS = {0: "Zostaje", 1: "Odchodzi"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Sekwencyjna (jeden odcień, jasny -> ciemny) i rozbieżna (niebieski - szary - pomarańczowy).
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"]
)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_orange", ["#1757ac", "#84b9f3", "#efefef", "#f7a77f", "#c94f12"]
)


def set_style() -> None:
    """Spokojny, czytelny styl wykresów: cienkie osie, delikatna siatka."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
    })


def save_fig(fig: plt.Figure, name: str, folder: Path) -> Path:
    """Zapisz wykres do reports/figures/."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, facecolor="white")
    return path


def churn_rate_table(df: pd.DataFrame, col: str, target: str = "Churn") -> pd.DataFrame:
    """Liczba klientów i odsetek churnu w każdej kategorii, malejąco wg churnu."""
    t = df.groupby(col, observed=True)[target].agg(klienci="size", churn_rate="mean")
    t["udzial_klientow"] = t["klienci"] / t["klienci"].sum()
    return t.sort_values("churn_rate", ascending=False)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Siła związku dwóch zmiennych kategorycznych (0 = brak, 1 = pełny)."""
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def association_with_target(df: pd.DataFrame, cols: list[str], target: str = "Churn") -> pd.DataFrame:
    """Test chi-kwadrat + V Craméra dla każdej cechy kategorycznej względem celu."""
    rows = []
    for c in cols:
        table = pd.crosstab(df[c], df[target])
        chi2, p, dof, _ = chi2_contingency(table)
        rows.append({"cecha": c, "cramers_v": cramers_v(df[c], df[target]), "chi2": chi2, "p_value": p})
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)


def plot_churn_rate(ax: plt.Axes, table: pd.DataFrame, title: str, overall: float) -> None:
    """Poziome słupki odsetka churnu w kategoriach + linia średniej."""
    t = table.sort_values("churn_rate")
    ax.barh(t.index.astype(str), t["churn_rate"], color=CHURN, height=0.6)
    ax.axvline(overall, color=INK_2, lw=1, ls="--")
    for i, (rate, n) in enumerate(zip(t["churn_rate"], t["klienci"])):
        ax.text(rate + 0.01, i, f"{rate:.0%}  (n={n})", va="center", fontsize=8, color=INK_2,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(0, max(0.75, t["churn_rate"].max() + 0.2))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
