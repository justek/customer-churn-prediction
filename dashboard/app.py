"""Dashboard dla działu retencji.

Uruchomienie (z katalogu głównego projektu):
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:      # streamlit dodaje do ścieżki tylko folder dashboard/
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from api.schemas import HIGH_RISK_EXAMPLE, INTERNET_ADDONS, Customer
from src import scoring
from src.config import load_config, project_path
from src.inference import load_model, model_version

BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#c2c2c2", "#191919"

LABELS = {
    "customerID": "Klient", "ryzyko": "Ryzyko odejścia", "Contract": "Umowa", "tenure": "Staż (mies.)",
    "InternetService": "Internet", "MonthlyCharges": "Opłata miesięczna", "PaymentMethod": "Płatność",
}
VALUES = {
    "Yes": "Tak", "No": "Nie", "Month-to-month": "Miesięczna", "One year": "Roczna", "Two year": "Dwuletnia",
    "Fiber optic": "Światłowód", "DSL": "DSL", "Electronic check": "Czek elektroniczny",
    "Mailed check": "Czek pocztowy", "Bank transfer (automatic)": "Przelew automatyczny",
    "Credit card (automatic)": "Karta (automatycznie)", "No phone service": "Brak telefonu",
}
PL_AXIS = "replace(format(datum.value, ',d'), /,/g, '\u00a0')"     # 10 000 zamiast 10,000
CONTRACTS = ["Month-to-month", "One year", "Two year"]


def pl(value: float, digits: int = 0) -> str:
    """Liczba w polskim zapisie: 1 409, 0,848."""
    return f"{value:,.{digits}f}".replace(",", "\u00a0").replace(".", ",")


def pct(value: float) -> str:
    return f"{pl(100 * value)}%"


@st.cache_resource
def get_model():
    model, metadata = load_model()
    return model, metadata, model_version()


@st.cache_data(show_spinner="Przygotowuję dane przykładowe…")
def sample_customers() -> pd.DataFrame:
    """Zbiór testowy: 1 409 klientów, których model nie widział w treningu."""
    from src.data_loader import load_clean_data
    from src.features import split_data

    df = load_clean_data()
    _, X_test, _, _ = split_data(df)
    return df.loc[X_test.index].reset_index(drop=True)


@st.cache_data(show_spinner="Oceniam klientów…")
def prepare(raw: pd.DataFrame, version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    model, metadata, _ = get_model()
    valid, rejected = scoring.validate_customers(raw)
    return (scoring.score(model, metadata, valid) if len(valid) else valid), rejected


def factor_chart(factors: pd.Series, top: int = 6) -> alt.LayerChart:
    """Najważniejsze czynniki: pomarańczowe zwiększają ryzyko, niebieskie zmniejszają."""
    s = factors.reindex(factors.abs().sort_values(ascending=False).index).head(top)
    d = pd.DataFrame({"czynnik": s.index, "wkład": s.to_numpy()})
    d["kierunek"] = ["zwiększa ryzyko" if v > 0 else "zmniejsza ryzyko" for v in d["wkład"]]
    limit = max(1.0, float(d["wkład"].abs().max())) * 1.05
    base = alt.Chart(d).encode(
        y=alt.Y("czynnik:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        x=alt.X("wkład:Q", title="← zmniejsza ryzyko · zwiększa ryzyko →", scale=alt.Scale(domain=[-limit, limit]),
                axis=alt.Axis(labels=False, ticks=False, grid=False)),
        tooltip=["czynnik", "kierunek", alt.Tooltip("wkład:Q", format="+.2f", title="wkład (log-szanse)")],
    )
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        color=alt.Color("kierunek:N", legend=None, scale=alt.Scale(
            domain=["zwiększa ryzyko", "zmniejsza ryzyko"], range=[ORANGE, BLUE])))
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=GRAY).encode(x="x:Q")
    return (bars + zero).properties(height=34 * len(d) + 30)


def tab_customers(raw: pd.DataFrame | None, is_sample: bool) -> None:
    if raw is None:
        st.info("Wgraj plik CSV w panelu po lewej albo wybierz dane przykładowe.")
        return
    model, metadata, version = get_model()
    try:
        df, rejected = prepare(raw, version)
    except scoring.InputFileError as err:
        st.error(str(err))
        return
    if len(rejected):
        st.warning(f"Pominięte wiersze z błędnymi danymi: {len(rejected)} z {len(raw)}.")
        with st.expander("Zobacz, które wiersze i dlaczego"):
            st.dataframe(rejected, hide_index=True, width="stretch")
    if df.empty:
        st.error("Żaden wiersz nie ma poprawnych danych.")
        return

    left, right = st.columns([1, 2], vertical_alignment="center")
    mode = left.radio("Kogo wskazać do kontaktu?", ["Ryzyko powyżej progu", "Klienci o największym ryzyku"], key="mode")
    if mode == "Ryzyko powyżej progu":
        percent = right.slider("Próg ryzyka (%)", 5, 95, round(100 * metadata["threshold"]),
                               help="Domyślny próg dobrano tak, żeby model wykrywał ok. 75% odejść. "
                                    "Niższy próg: więcej wykrytych odejść i więcej niepotrzebnych ofert.")
        # pozycja domyślna = dokładny próg modelu (0,308), taki sam jak w API
        default = percent == round(100 * metadata["threshold"])
        selected = df["ryzyko"] >= (metadata["threshold"] if default else percent / 100)
    else:
        n = right.number_input("Z iloma klientami możesz się skontaktować?", 1, len(df), max(1, len(df) // 10))
        selected = pd.Series(df.index < n, index=df.index)     # df jest posortowane malejąco po ryzyku

    k = st.columns(4)
    k[0].metric("Klienci w pliku", pl(len(df)))
    k[1].metric("Do kontaktu", pl(selected.sum()), f"{pct(selected.mean())} klientów", delta_color="off", delta_arrow="off")
    k[2].metric("Średnie ryzyko wskazanych", pct(df.loc[selected, "ryzyko"].mean()) if selected.any() else "–")
    k[3].metric("Ich opłaty miesięczne", pl(df.loc[selected, "MonthlyCharges"].sum()),
                help="Suma miesięcznych opłat wskazanych klientów, w walucie z pliku.")

    q = scoring.quality(df, selected)
    if q:
        source = "Dane przykładowe zawierają" if is_sample else "Plik zawiera"
        st.caption(f"{source} faktyczne odejścia, więc można sprawdzić model: wśród wskazanych jest "
                   f"**{pl(q['trafione'])} z {pl(q['odeszlo'])}** odchodzących ({pct(q['recall'])}), "
                   f"a trafne jest **{pct(q['precision'])}** wskazań.")

    c1, c2 = st.columns(2)
    d = df.assign(grupa=selected.map({True: "do kontaktu", False: "pozostali"}),
                  przedział=(df["ryzyko"] * 20).clip(upper=19.999).astype(int) / 20)
    h = d.groupby(["przedział", "grupa"], as_index=False).size().rename(columns={"size": "klienci"})
    h["koniec"] = h["przedział"] + 0.05
    c1.markdown("**Rozkład ryzyka**")
    c1.altair_chart(alt.Chart(h).mark_bar(stroke="white", strokeWidth=1).encode(
        x=alt.X("przedział:Q", bin="binned", title="ryzyko odejścia", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", grid=False, tickCount=5)),
        x2="koniec:Q",
        y=alt.Y("klienci:Q", title="liczba klientów", axis=alt.Axis(tickCount=4)),
        color=alt.Color("grupa:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["do kontaktu", "pozostali"], range=[ORANGE, GRAY])),
        tooltip=["grupa", "klienci", alt.Tooltip("przedział:Q", format=".0%", title="ryzyko od"),
                 alt.Tooltip("koniec:Q", format=".0%", title="do")],
    ).properties(height=320), width="stretch")

    g = df.groupby("Contract", as_index=False).agg(ryzyko=("ryzyko", "mean"), klienci=("ryzyko", "size"))
    g["umowa"] = g["Contract"].map(VALUES)
    g["opis"] = [f"{pct(r)} (n = {pl(n)})" for r, n in zip(g["ryzyko"], g["klienci"])]
    bars = alt.Chart(g).encode(
        y=alt.Y("umowa:N", sort=[VALUES[c] for c in CONTRACTS], title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X("ryzyko:Q", title="średnie ryzyko odejścia", scale=alt.Scale(domain=[0, max(0.6, g["ryzyko"].max() * 1.35)]),
                axis=alt.Axis(format="%", grid=False, tickCount=4)),
        tooltip=["umowa", "klienci", alt.Tooltip("ryzyko:Q", format=".0%", title="średnie ryzyko")])
    c2.markdown("**Średnie ryzyko według umowy**")
    c2.altair_chart((bars.mark_bar(size=28, cornerRadiusEnd=4, color=ORANGE)
                     + bars.mark_text(align="left", dx=6, color=INK).encode(text="opis:N")).properties(height=320),
                    width="stretch")

    st.subheader("Lista klientów do kontaktu")
    if not selected.any():
        st.info("Przy tym progu nikt nie trafia na listę. Obniż próg.")
        return
    table = df.loc[selected, list(LABELS)].copy()
    table["ryzyko"] *= 100
    shown = table.replace({c: VALUES for c in ("Contract", "InternetService", "PaymentMethod")}).rename(columns=LABELS)
    st.dataframe(shown, hide_index=True, width="stretch", height=320, column_config={
        LABELS["ryzyko"]: st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
        LABELS["MonthlyCharges"]: st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Pobierz listę (CSV)", shown.round(1).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       "klienci_do_kontaktu.csv", "text/csv", help="Plik otwiera się w polskim Excelu.")

    st.subheader("Dlaczego ten klient?")
    pos = st.selectbox("Klient", table.index, format_func=lambda i: f"{df.at[i, 'customerID']} · ryzyko {pct(df.at[i, 'ryzyko'])}")
    row = df.loc[[pos]]
    a, b = st.columns([1, 2])
    r = row.iloc[0]
    a.metric("Ryzyko odejścia", pct(r["ryzyko"]))
    a.markdown(f"- Umowa: **{VALUES[r['Contract']].lower()}**\n- Staż: **{r['tenure']} mies.**\n"
               f"- Internet: **{'brak' if r['InternetService'] == 'No' else VALUES[r['InternetService']]}**\n"
               f"- Opłata miesięczna: **{pl(r['MonthlyCharges'], 2)}**")
    b.altair_chart(factor_chart(scoring.explain(model, row, df).iloc[0]), width="stretch")
    b.caption("Porównanie z przeciętnym klientem z tych danych. To zależności, a nie dowód przyczyny.")


def tab_profit(raw: pd.DataFrame | None) -> None:
    if raw is None:
        st.info("Wgraj plik CSV w panelu po lewej albo wybierz dane przykładowe.")
        return
    _, metadata, version = get_model()
    try:
        df, _ = prepare(raw, version)
    except scoring.InputFileError as err:
        st.error(str(err))
        return
    if df.empty:
        st.error("Żaden wiersz nie ma poprawnych danych.")
        return

    st.markdown("**Twoje założenia** (nie ma ich w danych, wartości startowe są przykładowe)")
    c = st.columns(3)
    cost = c[0].number_input("Koszt oferty dla jednego klienta", 1, 10_000, 50, step=5, key="cost",
                             help="Rabat i czas konsultanta. Ponosisz go także u klientów, którzy i tak by zostali.")
    value = c[1].number_input("Zysk z zatrzymania klienta", 1, 100_000, 600, step=50, key="value",
                              help="Ile firma zarobi na kliencie, który zostanie dzięki ofercie.")
    success = c[2].slider("Skuteczność oferty (%)", 1, 100, 30, key="success",
                          help="Jaki odsetek klientów, którzy by odeszli, zostaje dzięki ofercie.") / 100

    curve = scoring.campaign_curve(df, cost, value, success)
    limit = scoring.break_even_risk(cost, value, success)
    best = int((df["ryzyko"] >= limit).sum())
    if best == 0:
        st.warning("Przy tych założeniach kampania się nie opłaca: u żadnego klienta spodziewany zysk nie pokrywa kosztu oferty.")
        return
    current = int((df["ryzyko"] >= metadata["threshold"]).sum())
    profit = lambda n: curve["zysk"].iloc[n]

    k = st.columns(4)
    k[0].metric("Spodziewany zysk kampanii", pl(profit(best)))
    k[1].metric("Opłaca się zadzwonić do", pl(best), f"{pct(best / len(df))} klientów", delta_color="off", delta_arrow="off")
    k[2].metric("Ryzyko, od którego warto", pct(limit), help="koszt / (skuteczność × zysk z zatrzymania)")
    k[3].metric("Zysk przy ofercie dla wszystkich", pl(profit(len(df))))

    marks = pd.DataFrame({"klienci": [best, current], "zysk": [profit(best), profit(current)],
                          "punkt": ["największy zysk", f"próg modelu ({pct(metadata['threshold'])})"]})
    x = alt.X("klienci:Q", title="liczba klientów, od najbardziej zagrożonych", axis=alt.Axis(grid=False, tickCount=6, labelExpr=PL_AXIS))
    y = alt.Y("zysk:Q", title="spodziewany zysk", axis=alt.Axis(tickCount=5, labelExpr=PL_AXIS))
    step = max(1, len(curve) // 400)
    line = alt.Chart(curve[(curve["klienci"] % step == 0) | (curve["klienci"] == best)]).encode(x=x, y=y)
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["klienci"], empty=False)
    chart = (alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=GRAY).encode(y="y:Q")
             + line.mark_line(color=BLUE, strokeWidth=2)
             + line.mark_point(size=70, filled=True, color=BLUE).encode(
                 opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                 tooltip=["klienci", alt.Tooltip("zysk:Q", format=",.0f", title="spodziewany zysk"),
                          alt.Tooltip("ryzyko:Q", format=".0%", title="ryzyko ostatniego klienta")]).add_params(hover)
             + alt.Chart(marks).mark_point(size=130, filled=True, opacity=1, stroke="white", strokeWidth=2).encode(
                 x=x, y=y, tooltip=["punkt", "klienci", alt.Tooltip("zysk:Q", format=",.0f")],
                 color=alt.Color("punkt:N", title=None, sort=None, legend=alt.Legend(orient="top", labelLimit=300),
                                 scale=alt.Scale(domain=marks["punkt"].tolist(), range=[ORANGE, INK]))))
    st.markdown("**Spodziewany zysk a liczba klientów, z którymi się kontaktujesz**")
    st.altair_chart(chart.properties(height=340), width="stretch")
    if "zysk_faktyczny" in curve:
        st.caption(f"Sprawdzenie na faktycznych odejściach z tych danych: przy {pl(best)} klientach zysk wyniósłby "
                   f"**{pl(curve['zysk_faktyczny'].iloc[best])}** wobec przewidywanych {pl(profit(best))}. "
                   "Skuteczność oferty nadal jest założeniem.")
    st.caption("Kwoty są w tej walucie, w której wpiszesz założenia. Skuteczność oferty najlepiej zmierzyć w teście A/B.")


def tab_single() -> None:
    model, metadata, _ = get_model()
    ex = HIGH_RISK_EXAMPLE
    show = lambda v: VALUES.get(v, v)
    st.caption("Zmień dane i zobacz, jak zmienia się ryzyko. Na start wpisany jest klient o wysokim ryzyku.")
    c1, c2, c3 = st.columns(3)

    def choice(col, label: str, field: str, options: list[str]) -> str:
        return col.selectbox(label, options, options.index(ex[field]), format_func=show, key=f"one_{field}")

    v = {
        "Contract": choice(c1, "Umowa", "Contract", CONTRACTS),
        "tenure": c1.number_input("Staż (miesiące)", 0, 240, ex["tenure"], key="one_tenure"),
        "MonthlyCharges": c1.number_input("Opłata miesięczna", 1.0, 1000.0, ex["MonthlyCharges"], key="one_MonthlyCharges"),
        "PaymentMethod": choice(c1, "Metoda płatności", "PaymentMethod",
                                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]),
        "PaperlessBilling": choice(c1, "E-faktura", "PaperlessBilling", ["Yes", "No"]),
        "InternetService": choice(c2, "Internet", "InternetService", ["Fiber optic", "DSL", "No"]),
        "MultipleLines": choice(c2, "Kilka linii telefonicznych", "MultipleLines", ["Yes", "No", "No phone service"]),
        "SeniorCitizen": int(c3.checkbox("Klient w wieku 65+", key="one_SeniorCitizen")),
        "Partner": "Yes" if c3.checkbox("Ma partnera lub partnerkę", key="one_Partner") else "No",
        "Dependents": "Yes" if c3.checkbox("Ma osoby na utrzymaniu", key="one_Dependents") else "No",
    }
    addon_labels = {"OnlineSecurity": "Ochrona online", "OnlineBackup": "Kopia zapasowa",
                    "DeviceProtection": "Ochrona urządzeń", "TechSupport": "Wsparcie techniczne",
                    "StreamingTV": "Telewizja", "StreamingMovies": "Filmy"}
    has_internet = v["InternetService"] != "No"
    default = [f for f in INTERNET_ADDONS if ex[f] == "Yes"]
    chosen = c2.multiselect("Usługi dodatkowe", list(INTERNET_ADDONS), default, format_func=addon_labels.get,
                            disabled=not has_internet, placeholder="brak", key="one_addons")
    for f in INTERNET_ADDONS:
        v[f] = "No internet service" if not has_internet else ("Yes" if f in chosen else "No")
    v["TotalCharges"] = min(v["tenure"] * v["MonthlyCharges"], 100_000)     # w danych niemal zawsze staż × opłata
    c3.caption(f"Suma opłat (staż × opłata): {pl(v['TotalCharges'], 2)}")

    person = pd.DataFrame([Customer(**v).model_dump()])
    risk = scoring.score(model, metadata, person)["ryzyko"].iloc[0]
    st.divider()
    a, b = st.columns([1, 2])
    a.metric("Ryzyko odejścia", pct(risk))
    if risk >= metadata["threshold"]:
        a.warning(f"Zaproponuj ofertę: ryzyko jest powyżej progu {pct(metadata['threshold'])}.")
    else:
        a.success(f"Bez działań: ryzyko jest poniżej progu {pct(metadata['threshold'])}.")
    b.altair_chart(factor_chart(scoring.explain(model, person, sample_customers()).iloc[0]), width="stretch")
    b.caption("Porównanie z przeciętnym klientem z danych przykładowych.")


def tab_models() -> None:
    _, metadata, version = get_model()
    reports = project_path(load_config()["paths"]["reports"])
    m = pd.read_csv(reports / "model_comparison.csv").merge(
        pd.read_csv(reports / "green_it.csv")[["model", "fit_median_s", "efficiency"]], on="model")
    best = metadata["model_name"]
    t = metadata["metrics_test"]
    k = st.columns(4)
    for col, (label, key) in zip(k, [("ROC-AUC", "roc_auc"), ("Recall", "recall"), ("Precision", "precision")]):
        col.metric(f"{label} (test)", pl(t[key], 3), f"cel ≥ {pl(metadata['targets'][key], 2)}", delta_color="off", delta_arrow="off")
    k[3].metric("Rozmiar modelu", f"{pl(metadata['green_it']['model_size_kb'])} kB")

    d = m[m["model"] != "Dummy"].sort_values("cv_roc_auc", ascending=False)
    d["low"], d["high"] = d["cv_roc_auc"] - d["cv_roc_auc_std"], d["cv_roc_auc"] + d["cv_roc_auc_std"]
    d["opis"] = [pl(x, 3) for x in d["cv_roc_auc"]]
    enc_y = alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False))
    x = alt.Scale(domain=[0.81, 0.87])
    color = alt.condition(alt.datum.model == best, alt.value(BLUE), alt.value("#8a8a8a"))
    base = alt.Chart(d).encode(y=enc_y, color=color, tooltip=[
        "model", alt.Tooltip("cv_roc_auc:Q", format=".3f", title="ROC-AUC"),
        alt.Tooltip("cv_roc_auc_std:Q", format=".3f", title="odchylenie między foldami")])
    chart = (base.mark_rule(strokeWidth=2).encode(x=alt.X("low:Q", scale=x, title="ROC-AUC (walidacja krzyżowa)",
                                                              axis=alt.Axis(values=[0.81, 0.83, 0.85, 0.87], format=".2f")), x2="high:Q")
             + base.mark_circle(size=110, opacity=1).encode(x=alt.X("cv_roc_auc:Q", scale=x))
             + base.mark_text(dy=-13, color=INK).encode(x=alt.X("cv_roc_auc:Q", scale=x), text="opis:N", color=alt.value(INK)))
    st.markdown("**Jakość modeli** (linia: rozrzut między foldami, niebieski: model wybrany)")
    st.altair_chart(chart.properties(height=330), width="stretch")
    st.caption("Zakresy się nakładają, więc różnice między najlepszymi modelami są nieistotne w praktyce. "
               "Wygrywa najprostszy z nich. Oś zaczyna się od 0,81.")

    table = m.sort_values("cv_roc_auc", ascending=False)[
        ["model", "cv_roc_auc", "oof_accuracy", "fit_median_s", "model_size_kb", "predict_ms_per_1000", "efficiency"]]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "model": "Model",
        "cv_roc_auc": st.column_config.NumberColumn("ROC-AUC (CV)", format="%.3f"),
        "oof_accuracy": st.column_config.NumberColumn("Accuracy (CV)", format="%.3f"),
        "fit_median_s": st.column_config.NumberColumn("Trening (s)", format="%.3f"),
        "model_size_kb": st.column_config.NumberColumn("Rozmiar (kB)", format="%.0f"),
        "predict_ms_per_1000": st.column_config.NumberColumn("Predykcja 1000 klientów (ms)", format="%.1f"),
        "efficiency": st.column_config.NumberColumn("Efficiency score", format="%.0f",
                                                    help="accuracy / (czas treningu × pamięć). Premiuje też Dummy, "
                                                         "dlatego najpierw liczy się jakość.")})
    st.caption(f"Wersja modelu: {version}, wytrenowany {metadata['trained_at'][:10]}.")


def main() -> None:
    st.set_page_config(page_title="Ryzyko odejścia klientów", page_icon="📉", layout="wide")
    st.title("Ryzyko odejścia klientów")

    with st.sidebar:
        st.header("Dane klientów")
        source = st.radio("Źródło", ["Dane przykładowe", "Własny plik CSV"], label_visibility="collapsed")
        raw = None
        if source == "Dane przykładowe":
            raw = sample_customers()
            st.caption("1 409 klientów ze zbioru testowego, których model nie widział w treningu.")
            st.download_button("Pobierz jako wzór CSV", raw.drop(columns="Churn").head(200).to_csv(index=False),
                               "przykladowi_klienci.csv", "text/csv", help="200 klientów, bez kolumny Churn.")
        else:
            file = st.file_uploader("Plik CSV", type="csv", help="Kolumny jak w zbiorze Telco. Wzór pobierzesz, "
                                                                "wybierając dane przykładowe.")
            st.warning("To wersja demonstracyjna. Nie wgrywaj prawdziwych danych klientów.")
            st.caption("Aplikacja nie zapisuje pliku na dysku. Limit: 5 MB.")
            if file is not None:
                try:
                    raw = scoring.read_csv(file.getvalue())
                except scoring.InputFileError as err:
                    st.error(str(err))

    t1, t4, t2, t3 = st.tabs(["Lista klientów", "Opłacalność", "Jeden klient", "Porównanie modeli"])
    with t1:
        tab_customers(raw, is_sample=source == "Dane przykładowe")
    with t4:
        tab_profit(raw)
    with t2:
        tab_single()
    with t3:
        tab_models()


if __name__ == "__main__":
    main()
