"""Analiza wyników modelu: grupowanie SHAP, krzywa zysku, typy błędów."""
import numpy as np
import pandas as pd

# Cechy pochodne -> kolumna źródłowa, z której powstały (do grupowania SHAP)
DERIVED_ORIGIN = {
    "log_tenure": "tenure",
    "log_TotalCharges": "TotalCharges",
    "m2m_x_log_tenure": "Contract × tenure",
}


def feature_origin(name: str, input_columns: list[str]) -> str:
    """Nazwa kolumny wejściowej, z której pochodzi cecha po preprocessingu.

    "Contract_One year" -> "Contract" (one-hot), "log_tenure" -> "tenure" (cecha pochodna).
    """
    if name in DERIVED_ORIGIN:
        return DERIVED_ORIGIN[name]
    if name in input_columns:
        return name
    # one-hot: najdłuższa kolumna wejściowa, która jest prefiksem nazwy
    matches = [c for c in input_columns if name.startswith(c + "_")]
    return max(matches, key=len) if matches else name


def group_shap(values: np.ndarray, names: list[str], input_columns: list[str],
               groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Zsumuj wartości SHAP kolumn pochodzących z tej samej cechy wejściowej.

    Dla modelu liniowego SHAP jest addytywny, więc suma po kolumnach one-hot to wkład
    całej cechy (np. całego typu umowy). `groups` pozwala dodatkowo połączyć cechy
    w większe grupy, np. {"staż (wszystkie cechy)": ["tenure", "Contract × tenure"]}.
    """
    origin = [feature_origin(n, input_columns) for n in names]
    df = pd.DataFrame(values, columns=names).T.groupby(origin, sort=False).sum().T
    for group, members in (groups or {}).items():
        present = [m for m in members if m in df.columns]
        df[group] = df[present].sum(axis=1)
        df = df.drop(columns=present)
    return df


def gains_curve(y_true, proba) -> tuple[np.ndarray, np.ndarray]:
    """Krzywa skumulowanego zysku: (odsetek kontaktowanych klientów, odsetek wyłapanych odchodzących)."""
    y = np.asarray(y_true)[np.argsort(-np.asarray(proba))]
    contacted = np.arange(1, len(y) + 1) / len(y)
    captured = np.cumsum(y) / y.sum()
    return np.r_[0, contacted], np.r_[0, captured]


def error_types(y_true, proba, threshold: float) -> pd.Series:
    """Typ predykcji dla każdego klienta: TP, FN (przeoczony), FP (fałszywy alarm), TN."""
    y = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return pd.Series(np.select(
        [(y == 1) & (pred == 1), (y == 1) & (pred == 0), (y == 0) & (pred == 1)],
        ["TP", "FN", "FP"], "TN"))


def plot_force(ax, base: float, values: np.ndarray, names: list[str], data: np.ndarray,
               top: int = 5, up_color: str = "#f47230", down_color: str = "#257de0") -> float:
    """Force plot w matplotlib (odpowiednik shap.plots.force).

    Wkłady zwiększające ryzyko (up_color) dochodzą od lewej do predykcji f(x), wkłady zmniejszające
    (down_color) — od prawej. Na każdej stronie `top` największych wkładów, reszta zsumowana
    w segment "pozostałe". Wartość bazowa + suma wkładów = f(x) w skali log-szans.
    Oś górna pokazuje te same punkty jako prawdopodobieństwo. Zwraca f(x).
    """
    values = np.asarray(values, dtype=float)
    fx = base + values.sum()
    box = dict(facecolor="white", edgecolor="none", pad=1)

    def segments(sign):
        idx = [i for i in np.argsort(-np.abs(values)) if np.sign(values[i]) == sign]
        main = [(values[i], names[i], data[i]) for i in idx[:top]]
        rest = values[idx[top:]].sum() if len(idx) > top else 0.0
        if rest:
            main.append((rest, f"pozostałe ({len(idx) - top})", None))
        return main

    def draw(segs, direction, color):
        x = fx
        for k, (v, name, val) in enumerate(segs):
            w = abs(v)
            left = x - w if direction < 0 else x
            is_rest = val is None
            ax.barh(0, w, left=left, height=0.5, color=color, alpha=0.45 if is_rest else 1.0,
                    edgecolor="white", linewidth=2)
            if w > 0.12:
                ax.text(left + w / 2, 0, f"{v:+.2f}", ha="center", va="center", fontsize=7.5,
                        color="#191919" if is_rest else "white")
            if is_rest:
                label = name
            else:
                val = int(val) if float(val).is_integer() else round(float(val), 1)
                label = f"{name} = {val}"
            if w > 0.15:   # wąskie segmenty bez podpisu (podpisy by się nakładały)
                ax.text(left + w / 2, -0.38 - 0.24 * (k % 2), label, ha="center", va="top",
                        fontsize=7.5, color="#191919", bbox=box)
            x = left if direction < 0 else left + w
        return x

    left_end = draw(segments(+1), -1, up_color)
    right_end = draw(segments(-1), +1, down_color)
    ax.axvline(fx, color="#191919", lw=1.5, ymin=0.25, ymax=0.75)
    ax.axvline(base, color="#666666", lw=1, ls="--", ymin=0.1, ymax=0.75)
    ax.text(fx, 0.42, f" f(x) = {fx:.2f}  →  p = {1 / (1 + np.exp(-fx)):.2f}", ha="left", va="bottom",
            fontsize=9, fontweight="bold", color="#191919", bbox=box)
    ax.text(base, -1.0, f"wartość bazowa {base:.2f} (p = {1 / (1 + np.exp(-base)):.2f})", ha="center",
            va="top", fontsize=8, color="#666666", bbox=box)
    pad = 0.35
    ax.set_xlim(min(left_end, base) - pad, max(right_end, base) + pad)
    ax.set_ylim(-1.25, 0.95)
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("log-szanse odejścia (oś górna: prawdopodobieństwo)")
    to_p = lambda z: 1 / (1 + np.exp(-z))
    to_z = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    top_ax = ax.secondary_xaxis("top", functions=(to_p, to_z))
    top_ax.set_xticks([0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99])
    from matplotlib.ticker import FuncFormatter   # tu, bo dashboard używa modułu bez matplotlib
    top_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".rstrip("0").rstrip(".")))
    return fx


def miss_rate_by(df: pd.DataFrame, col: str, types: str = "typ") -> pd.DataFrame:
    """Odsetek przeoczonych (FN) wśród odchodzących klientów w każdej kategorii."""
    churners = df[df[types].isin(["TP", "FN"])]
    t = churners.groupby(col, observed=True)[types].agg(
        odchodzacych="size", przeoczonych=lambda s: (s == "FN").sum())
    t["odsetek_przeoczonych"] = t["przeoczonych"] / t["odchodzacych"]
    t["udzial_w_przeoczonych"] = t["przeoczonych"] / t["przeoczonych"].sum()
    return t
