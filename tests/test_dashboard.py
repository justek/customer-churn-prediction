"""Testy logiki dashboardu (src/scoring.py) i samej aplikacji Streamlit (bez przeglądarki)."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from api.schemas import HIGH_RISK_EXAMPLE
from src import scoring
from src.config import project_path
from src.data_loader import load_raw_data
from src.data_loader import load_clean_data
from src.inference import load_model, predict_churn


@pytest.fixture(scope="module")
def loaded():
    return load_model()


def test_all_raw_rows_are_valid_and_match_direct_prediction(loaded):
    """Cały surowy plik (z pustymi TotalCharges i Churn = Yes/No) przechodzi kontrolę bez strat."""
    valid, rejected = scoring.validate_customers(load_raw_data())
    clean = load_clean_data()
    assert rejected.empty and len(valid) == len(clean)
    assert valid["Churn"].sum() == clean["Churn"].sum()
    result = scoring.score(*loaded, valid).set_index("customerID")["ryzyko"]
    direct, _ = predict_churn(*loaded, clean.drop(columns=["customerID", "Churn"]))
    np.testing.assert_allclose(result.loc[clean["customerID"]].to_numpy(), direct)


def test_read_csv_accepts_comma_and_polish_excel_format():
    df = pd.DataFrame([{"customerID": "A", **HIGH_RISK_EXAMPLE}])
    comma = scoring.read_csv(df.to_csv(index=False).encode())
    excel = scoring.read_csv(df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"))
    pd.testing.assert_frame_equal(comma, excel)
    assert excel["MonthlyCharges"].iloc[0] == 95.5


def test_bad_rows_are_reported_not_dropped_silently():
    rows = [HIGH_RISK_EXAMPLE, {**HIGH_RISK_EXAMPLE, "Contract": "3 lata"}, {**HIGH_RISK_EXAMPLE, "tenure": None}]
    valid, rejected = scoring.validate_customers(pd.DataFrame(rows))
    assert len(valid) == 1
    assert rejected["wiersz w pliku"].tolist() == [3, 4]
    assert "Contract" in rejected["powód"].iloc[0] and "tenure" in rejected["powód"].iloc[1]


def test_missing_columns_and_empty_file_raise():
    with pytest.raises(scoring.InputFileError, match="Contract"):
        scoring.validate_customers(pd.DataFrame([HIGH_RISK_EXAMPLE]).drop(columns="Contract"))
    with pytest.raises(scoring.InputFileError):
        scoring.read_csv(b"")


def test_explanation_sums_to_model_output(loaded):
    """Wkłady czynników sumują się dokładnie do różnicy log-szans względem średniej."""
    model, _ = loaded
    customers, _ = scoring.validate_customers(load_raw_data().head(300))
    logit = model.decision_function(customers[scoring.FIELDS])
    total = scoring.explain(model, customers, customers).sum(axis=1)
    np.testing.assert_allclose(total, logit - logit.mean(), atol=1e-8)


def test_app_runs_and_reproduces_test_metrics():
    app = AppTest.from_file(str(project_path("dashboard/app.py")), default_timeout=60).run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Do kontaktu"] == "522"            # jak w 03_modeling i w raporcie
    assert any("284 z 374" in c.value for c in app.caption)

    app.radio(key="mode").set_value("Klienci o największym ryzyku").run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Do kontaktu"] == "140"


def test_app_single_customer_reacts_to_contract():
    app = AppTest.from_file(str(project_path("dashboard/app.py")), default_timeout=60).run()
    risk = lambda: [m.value for m in app.metric if m.label == "Ryzyko odejścia"][-1]
    assert risk() == "84%"                             # ten sam klient co w README i API
    app.selectbox(key="one_Contract").set_value("Two year").run()
    assert not app.exception and int(risk()[:-1]) < 84
    app.selectbox(key="one_InternetService").set_value("No").run()
    assert not app.exception


def test_campaign_break_even_gives_maximum_profit(loaded):
    """Próg z wzoru (koszt / (skuteczność × zysk)) trafia w maksimum krzywej zysku."""
    customers, _ = scoring.validate_customers(load_raw_data().head(500))
    df = scoring.score(*loaded, customers)
    for cost, value, success in [(50, 600, 0.3), (20, 400, 0.5), (100, 500, 0.25)]:
        curve = scoring.campaign_curve(df, cost, value, success)
        n = int((df["ryzyko"] >= scoring.break_even_risk(cost, value, success)).sum())
        assert curve["zysk"].iloc[0] == 0
        assert curve["zysk"].iloc[n] == pytest.approx(curve["zysk"].max())


def test_campaign_actual_profit_counts_real_churners():
    df = pd.DataFrame({"ryzyko": [0.9, 0.5, 0.1], "Churn": [1, 0, 1]})
    curve = scoring.campaign_curve(df, cost=10, value=100, success=0.5)
    assert curve["zysk"].tolist() == pytest.approx([0, 35, 50, 45])
    assert curve["zysk_faktyczny"].tolist() == [0, 40, 30, 70]


def test_app_profit_tab_reacts_to_assumptions():
    app = AppTest.from_file(str(project_path("dashboard/app.py")), default_timeout=60).run()
    label = "Opłaca się zadzwonić do"
    before = {m.label: m.value for m in app.metric}[label]
    app.number_input(key="cost").set_value(100).run()
    assert not app.exception
    assert int({m.label: m.value for m in app.metric}[label]) < int(before)
    app.number_input(key="cost").set_value(10_000).run()
    assert not app.exception and any("nie opłaca" in w.value for w in app.warning)
