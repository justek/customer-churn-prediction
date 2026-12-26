# Customer Churn Prediction

Projekt dyplomowy (kurs Data Scientist Online + AI): model uczenia maszynowego, który
przewiduje, czy klient operatora telekomunikacyjnego zrezygnuje z usług, wraz z
wdrożeniem w postaci API.

## Problem

**Pytanie biznesowe:** którzy klienci z dużym prawdopodobieństwem odejdą w najbliższym
okresie rozliczeniowym, tak aby dział utrzymania klienta mógł zawczasu zaproponować im
ofertę retencyjną?

- **Typ zadania:** klasyfikacja binarna (`Churn`: 1 = odchodzi, 0 = zostaje).
- **Dlaczego to ważne:** pozyskanie nowego klienta kosztuje kilkukrotnie więcej niż
  utrzymanie obecnego. Nawet niewielka poprawa trafności kierowania ofert przekłada się
  na niższe koszty i mniejszą utratę przychodu.
- **Użytkownicy wyniku:** dział retencji / CRM (lista klientów do kontaktu), marketing
  (projektowanie ofert), zarząd (raport o głównych przyczynach odejść).

### Metryka sukcesu

Klasy są niezbalansowane (26,5% churnu), więc samo accuracy jest mylące: model, który
zawsze odpowiada „zostaje”, ma 73,5% accuracy i jest bezużyteczny.

| Metryka | Rola | Cel |
|---|---|---|
| **ROC-AUC** | główna metryka porównywania modeli (niezależna od progu) | ≥ 0,84 |
| **Recall (klasa „odchodzi”)** | ilu odchodzących wyłapujemy — pominięty klient = utracony przychód | ≥ 0,75 |
| Precision (klasa „odchodzi”) | ile ofert trafia do właściwych osób — koszt kampanii | ≥ 0,50 |
| F1 (klasa „odchodzi”) | kompromis precision/recall | raportowana |

Warunek minimalny: model musi wyraźnie pobić baseline (DummyClassifier i regresja logistyczna).
Próg decyzyjny zostanie dobrany pod recall, bo pominięcie odchodzącego klienta kosztuje
więcej niż niepotrzebna oferta.

### Ograniczenia

- Dane historyczne z jednego okresu (brak szeregów czasowych) — model ocenia ryzyko „na dziś”.
- Ok. 7 tys. rekordów — wystarczy na modele klasyczne (LogReg, drzewa, boosting); sieci neuronowe nie są potrzebne.
- Obliczenia lokalnie na laptopie — preferowane modele lekkie (również z uwagi na Green IT).

## Dane

- **Źródło:** IBM Telco Customer Churn (ten sam zbiór co na Kaggle „Telco Customer Churn”),
  pobierany automatycznie z
  [repozytorium IBM na GitHubie](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).
- **Rozmiar:** 7 043 klientów × 21 kolumn (identyfikator, 19 cech, zmienna celu).
- **Cechy:**
  - demografia: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  - konto: `tenure` (staż w miesiącach), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
  - usługi: `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Jakość:** brak duplikatów i NaN; 11 pustych `TotalCharges` u klientów z `tenure = 0`
  (uzupełnione zerem). Szczegóły w `notebooks/01_eda.ipynb`.
- Surowe dane nie są przechowywane w Git — odtwarza je skrypt `src/data_loader.py`.

## Najważniejsze wnioski z EDA

- Churn najmocniej zależy od **typu umowy**: miesięczna 43%, roczna 11%, dwuletnia 3%.
- **Pierwsze pół roku** jest krytyczne: 53% churnu przy stażu ≤ 6 miesięcy, 10% po 4 latach.
- Brak usług **OnlineSecurity / TechSupport** podwaja ryzyko (≈ 42% vs 15%).
- **Światłowód + umowa miesięczna** = 55% churnu; płatność **elektronicznym czekiem** = 45%.
- `gender` i `PhoneService` nie mają związku z churnem.

Wykresy: `reports/figures/eda_*.png`.

## Feature engineering (tydzień 2)

Pipeline `FeatureEngineer → ColumnTransformer (StandardScaler + OneHotEncoder) → model` w `src/features.py`.
10 kandydatek na nowe cechy przetestowano w ablacji (RepeatedStratifiedKFold 5×3, ROC-AUC, tylko zbiór treningowy):

- **Wybrane** (`config.yaml`): `log_tenure`, `log_TotalCharges`, `m2m_x_log_tenure` (umowa miesięczna × log stażu) —
  poprawa w 14/15 foldów; usunięte `gender` i `PhoneService`.
- **Odrzucone**: cechy „biznesowe” z EDA (liczba usług, światłowód + umowa miesięczna, płatność automatyczna,
  zmiana opłaty) — nie wnoszą nic ponad one-hot cech surowych.
- Regresja logistyczna (CV): ROC-AUC **0,847 → 0,852** przy 27 kolumnach po preprocessingu.

Szczegóły: `notebooks/02_feature_engineering.ipynb`.

## Modelowanie (tydzień 3)

8 eksperymentów zalogowanych w MLflow: 2 modele bazowe i 6 algorytmów strojonych `RandomizedSearchCV`
(25 zestawów parametrów × CV 5-fold, ROC-AUC). Wybór modelu i progu — wyłącznie na zbiorze treningowym.

| Model | CV ROC-AUC | Rozmiar | Trening |
|---|---|---|---|
| Dummy (baseline) | 0,500 | 8 kB | 0,03 s |
| LogReg (baseline) | 0,847 | 8 kB | 0,03 s |
| **LogReg** ✅ | **0,851** | **8 kB** | **0,04 s** |
| XGBoost | 0,849 | 202 kB | 0,06 s |
| RandomForest | 0,848 | 4,3 MB | 0,46 s |
| HistGradientBoosting | 0,847 | 351 kB | 0,16 s |
| KNN | 0,846 | 1,2 MB | 0,03 s |
| DecisionTree | 0,830 | 15 kB | 0,03 s |

**Wybrany model: regresja logistyczna** z progiem decyzyjnym **0,31** (dobranym pod recall ≥ 0,75
na predykcjach out-of-fold). Wynik na zbiorze testowym (użytym raz, po wyborze):

| Metryka | Test | Cel |
|---|---|---|
| ROC-AUC | 0,848 | ≥ 0,84 ✅ |
| Recall (odchodzi) | 0,759 | ≥ 0,75 ✅ |
| Precision (odchodzi) | 0,544 | ≥ 0,50 ✅ |
| F1 | 0,634 | — |

Model i metadane: `models/best_model.pkl` + `models/metadata.json`. Szczegóły: `notebooks/03_modeling.ipynb`.

## Analiza wyników i interpretacja (tydzień 4)

- **Próg 0,31 zamiast 0,5:** +89 wyłapanych odchodzących kosztem +141 niepotrzebnych ofert (zbiór testowy).
- **Ranking:** 10% klientów o najwyższym ryzyku → precision 0,77 (2,9× lepiej niż losowo);
  20% najbardziej zagrożonych obejmuje 51% odchodzących. Prawdopodobieństwa są dobrze skalibrowane.
- **Najważniejsze czynniki (SHAP, permutation importance):** typ umowy, pakiet usług z ceną (światłowód, streaming),
  historia rachunków i staż; dalej e-faktura i elektroniczny czek. Współczynniki pojedynczych kolumn mylą przy
  współliniowości, dlatego interpretujemy SHAP zgrupowany po cechach.
- **Błędy:** klienci z umową roczną lub dwuletnią, którzy odchodzą, to 11% odchodzących, ale 42% przeoczeń (model nie wyłapuje 93% z nich).
  Fałszywe alarmy mają profil typowego odchodzącego.
- **Propozycje poprawek:** dane o końcu umowy, zgłoszeniach i jakości usług; próg liczony z kosztu oferty
  i wartości klienta; osobne traktowanie umów długoterminowych.

Szczegóły i rekomendacje biznesowe: `notebooks/04_analysis.ipynb` (wykresy 22–32).

## Plan wdrożenia

1. Najlepszy model zapisany jako `models/best_model.pkl` + `models/metadata.json` (wersja, metryki, data treningu).
2. **FastAPI** z endpointami `/predict` (dane klienta → prawdopodobieństwo churnu i decyzja),
   `/health`, `/model/info`; walidacja wejścia przez Pydantic.
3. **Docker** (`python:3.12-slim`), uruchomienie lokalne; opcjonalnie Google Cloud Run
   w regionie zasilanym z OZE.
4. Opcjonalnie dashboard **Streamlit** do predykcji z pliku CSV i porównania modeli.

## Uzasadnienie wyboru tematu

- **Realny problem biznesowy** z czytelnym przełożeniem na pieniądze — dobry materiał na
  storytelling w prezentacji i do portfolio.
- **Dane publiczne i sprawdzone**, dostępne bez ograniczeń — ryzyko projektu jest w modelowaniu, nie w pozyskaniu danych.
- **Średnia trudność** pozwala pokazać cały warsztat: EDA, feature engineering (dużo cech
  kategorycznych i zależności między usługami), niezbalansowane klasy, porównanie i tuning
  modeli, interpretowalność (SHAP) oraz wdrożenie API.
- Mały zbiór danych = szybkie eksperymenty i niski ślad energetyczny (Green IT).

## Uruchomienie

Środowisko wirtualne trzymamy **poza folderem Desktop** — Desktop jest synchronizowany
z iCloud, który usuwa lokalne kopie plików i bardzo spowalnia importy.

```bash
python3.12 -m venv ~/.venvs/customer-churn
source ~/.venvs/customer-churn/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name customer-churn

# Pobranie i czyszczenie danych -> data/processed/telco_clean.csv
python -m src.data_loader

# Notebooki
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_feature_engineering.ipynb
jupyter notebook notebooks/03_modeling.ipynb

# Trening i porównanie modeli (zapisuje models/best_model.pkl, loguje do MLflow).
# Model nie jest przechowywany w Git: po sklonowaniu repo uruchom tę komendę, żeby go utworzyć.
python -m src.train

# Analiza wyników i SHAP (wymaga modelu z poprzedniego kroku)
jupyter notebook notebooks/04_analysis.ipynb

# MLflow UI -> http://127.0.0.1:5001 (port 5000 na macOS zajmuje AirPlay)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

# Testy
pytest
```

## Struktura projektu

```
customer-churn-prediction/
├── config/config.yaml     # parametry: ścieżki, random_state, listy cech
├── data/raw/              # oryginalne dane (poza Git)
├── data/processed/        # dane po czyszczeniu (poza Git, odtwarzalne)
├── notebooks/             # 01_eda, 02_feature_engineering, 03_modeling, 04_analysis
├── src/
│   ├── config.py          # wczytywanie konfiguracji
│   ├── data_loader.py     # pobranie, wczytanie, czyszczenie danych
│   ├── eda.py             # funkcje pomocnicze do EDA i wykresów
│   ├── features.py        # nowe cechy, ColumnTransformer, Pipeline, podział train/test
│   ├── model.py           # definicje modeli, zapis/wczytanie modelu z metadanymi
│   ├── evaluate.py        # metryki, dobór progu decyzyjnego
│   ├── train.py           # porównanie modeli, MLflow, wybór i zapis najlepszego
│   └── analysis.py        # analiza błędów, gains, grupowanie SHAP, wykres force
├── models/                # zapisane modele + metadane
├── api/                   # FastAPI
├── tests/                 # testy pytest
├── reports/figures/       # wykresy
├── Dockerfile
└── requirements.txt
```

## Postęp

| Tydzień | Zakres | Status |
|---|---|---|
| 1 | Definicja problemu, dane, EDA | ✅ |
| 2 | Feature engineering, pipeline | ✅ |
| 3 | Modelowanie, MLflow | ✅ |
| 4 | Analiza wyników, SHAP | ✅ |
| 5 | API, Docker, dokumentacja | ⏳ |
| 6 | Prezentacja, Green IT | ⏳ |

## Autor

Justyna Pietrzyńska
