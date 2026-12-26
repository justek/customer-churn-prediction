"""Schematy Pydantic: walidacja danych wejściowych i format odpowiedzi API.

Dozwolone wartości kategorii i zakresy liczb odpowiadają danym treningowym (Telco).
Błędne dane kończą się odpowiedzią 422 z opisem pola, zamiast cichej, złej predykcji.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]

INTERNET_ADDONS = ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies")

HIGH_RISK_EXAMPLE = {
    "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 190.0,
}


class Customer(BaseModel):
    """Dane jednego klienta (te same kolumny co w zbiorze Telco, bez customerID i Churn)."""

    model_config = ConfigDict(
        extra="forbid",   # literówka w nazwie pola (np. "Tenure") = błąd 422, a nie cicho pominięte pole
        json_schema_extra={"examples": [HIGH_RISK_EXAMPLE]},
    )

    # --- demografia ---
    gender: Literal["Female", "Male"] | None = Field(
        None, description="Opcjonalne — model go nie używa (brak związku z churnem w EDA).")
    SeniorCitizen: Literal[0, 1] = Field(description="1 = klient w wieku 65+")
    Partner: YesNo
    Dependents: YesNo

    # --- staż i umowa ---
    tenure: int = Field(ge=0, le=240, description="Staż w miesiącach")
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(gt=0, le=1000, description="Bieżąca opłata miesięczna")
    TotalCharges: float = Field(ge=0, le=100_000, description="Suma opłat od początku umowy")

    # --- usługi ---
    PhoneService: YesNo | None = Field(
        None, description="Opcjonalne — model go nie używa (informacja jest w MultipleLines).")
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon

    @model_validator(mode="after")
    def check_consistency(self):
        """Spójność pól zależnych — takich kombinacji nie ma w danych."""
        has_internet = self.InternetService != "No"
        for name in INTERNET_ADDONS:
            value = getattr(self, name)
            if has_internet and value == "No internet service":
                raise ValueError(f"{name}='No internet service', a InternetService='{self.InternetService}'")
            if not has_internet and value == "Yes":
                raise ValueError(f"{name}='Yes', a klient nie ma internetu (InternetService='No')")
        if self.PhoneService is not None:
            if self.PhoneService == "No" and self.MultipleLines != "No phone service":
                raise ValueError("PhoneService='No' wymaga MultipleLines='No phone service'")
            if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
                raise ValueError("MultipleLines='No phone service', a PhoneService='Yes'")
        return self


class Prediction(BaseModel):
    churn_probability: float = Field(description="Prawdopodobieństwo odejścia (0-1)")
    churn: bool = Field(description="Decyzja: czy zaproponować ofertę retencyjną")
    threshold: float = Field(description="Próg decyzyjny modelu")
    model_version: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    n_churn: int = Field(description="Liczba klientów zakwalifikowanych do oferty")


class Health(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    trained_at: str
    threshold: float
    threshold_rule: str
    metrics_test: dict[str, float]
    targets: dict[str, float]
    green_it: dict[str, float]
    input_fields: list[str]
    ignored_fields: list[str]
    versions: dict[str, str]
