# Customer Churn Prediction

**[📊 Dashboard](https://churn-dashboard-327791081823.europe-north2.run.app)** ·
**[⚙️ API](https://churn-api-327791081823.europe-north2.run.app/docs)** ·
**[📄 Raport końcowy](reports/raport_koncowy.md)** ·
**[🎤 Prezentacja](reports/prezentacja.pdf)**

[![churn-ci](https://github.com/justek/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/justek/customer-churn-prediction/actions/workflows/ci.yml)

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
| Dummy (baseline) | 0,500 | 8 kB | 0,02 s |
| LogReg (baseline) | 0,847 | 8 kB | 0,03 s |
| **LogReg** ✅ | **0,851** | **8 kB** | **0,04 s** |
| XGBoost | 0,849 | 202 kB | 0,06 s |
| RandomForest | 0,848 | 4,3 MB | 0,41 s |
| HistGradientBoosting | 0,847 | 351 kB | 0,14 s |
| KNN | 0,846 | 1,2 MB | 0,02 s |
| DecisionTree | 0,830 | 15 kB | 0,04 s |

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

## Wdrożenie: API i Docker (tydzień 5)

Model jest udostępniony jako REST API (**FastAPI**). Dokumentacja interaktywna (Swagger)
jest pod adresem `/docs`.

| Endpoint | Metoda | Opis |
|---|---|---|
| `/health` | GET | czy serwis działa i model jest wczytany (503, gdy brak modelu) |
| `/model/info` | GET | nazwa i wersja modelu, próg, metryki testowe, cele, dane Green IT, lista pól |
| `/predict` | POST | dane jednego klienta → prawdopodobieństwo churnu i decyzja |
| `/predict/batch` | POST | do 1000 klientów naraz, np. eksport z CRM |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
  "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.5, "TotalCharges": 190.0}'
# {"churn_probability":0.841,"churn":true,"threshold":0.3078,"model_version":"bf262fca23e1"}
```

**Walidacja (Pydantic, `api/schemas.py`).** Błędne dane dają odpowiedź 422 z opisem pola zamiast
cichej, złej predykcji:
- dozwolone wartości kategorii i zakresy liczb zgodne z danymi treningowymi;
- nieznane pola (np. literówka `Tenure`) są odrzucane;
- spójność usług: przy `InternetService = "No"` usługi internetowe nie mogą mieć wartości `"Yes"` i odwrotnie;
- `gender` i `PhoneService` są opcjonalne, bo model ich nie używa (wniosek z EDA).

**Decyzje projektowe:**
- Model jest wczytywany raz, przy starcie serwera. Wersja modelu to skrót SHA-256 pliku,
  więc zmienia się po każdym retreningu.
- API importuje tylko lekki moduł `src/inference.py`, bez xgboost, mlflow i shap.
- Gotowy model (8 kB) jest w repozytorium. Obraz go kopiuje, więc build nie trenuje modelu
  i nie pobiera danych z internetu.
- Czas odpowiedzi `/predict` lokalnie: mediana 2,8 ms, p95 3,8 ms (200 zapytań).

**Docker** (`Dockerfile`): `python:3.12-slim`, osobny plik zależności `requirements-api.txt`
(8 pakietów zamiast pełnego środowiska), serwer działa jako użytkownik bez uprawnień roota,
`HEALTHCHECK` sprawdza `/health`, port można ustawić zmienną `PORT` (wymaga tego Google Cloud Run).
Obraz ma ok. 720 MB, z czego 406 MB to pandas, numpy i scikit-learn. Build trwa ok. 30 s,
kontener odpowiada po ok. 2 s od startu, a testy `tests/test_api_live.py` przechodzą na kontenerze.

**Testy API:** `tests/test_api.py` (FastAPI TestClient, bez uruchamiania serwera) oraz
`tests/test_api_live.py` (biblioteka `requests`, działający serwer lub kontener, włączany zmienną `API_URL`).

### CI/CD (GitHub Actions)

Workflow `.github/workflows/ci.yml` uruchamia się przy każdym pushu na `main` i przy każdym pull requeście:

1. **test**: instaluje środowisko z `requirements.txt` (z cache pakietów), pobiera dane i uruchamia `pytest`
   (dane, cechy, model, zgodność zapisanego modelu z metadanymi, API).
2. **docker** (tylko gdy testy przejdą): buduje obraz (z cache warstw), uruchamia kontener i testuje go
   przez HTTP (`tests/test_api_live.py`). Po pushu na `main` wysyła obraz do GitHub Container Registry
   jako `ghcr.io/justek/customer-churn-prediction:latest` i z tagiem SHA commita.

Green IT: push zmieniający tylko dokumentację (`*.md`) nie uruchamia testów ani builda, a nowy push anuluje
poprzednie, niedokończone uruchomienie, żeby nie liczyć tego samego dwa razy.

### Chmura (Google Cloud Run)

API działa publicznie: **https://churn-api-327791081823.europe-north2.run.app/docs**
(po dłuższej przerwie pierwsze zapytanie trwa dłużej, bo kontener dopiero startuje).

- **Ten sam obraz co w CI:** Cloud Run pobiera z `ghcr.io` obraz przetestowany w GitHub Actions
  (przez zdalne repozytorium Artifact Registry `ghcr`), bez osobnego builda.
- **Region Sztokholm (`europe-north2`):** 100% energii bezemisyjnej i 19 gCO₂eq/kWh w sieci
  wobec 81% i 499 gCO₂eq/kWh w Warszawie
  ([dane Google za 2025](https://github.com/GoogleCloudPlatform/region-carbon-info)); cennik w niższym progu (Tier 1).
- **Skalowanie do zera:** bez ruchu nie działa żadna instancja; limit to 2 instancje (1 vCPU, 512 MB).

Wdrożenie jest ręczne. Nowa wersja, po zielonym CI (`PROJECT_ID` = identyfikator projektu Google Cloud,
`SHA` = pełny SHA ostatniego commita, dla którego CI zbudowało obraz; commity zmieniające tylko `*.md` go nie mają):

```bash
gcloud run deploy churn-api --region=europe-north2 --project=$PROJECT_ID \
  --image=europe-north2-docker.pkg.dev/$PROJECT_ID/ghcr/justek/customer-churn-prediction:$SHA

# Testy na działającym API
API_URL=https://churn-api-327791081823.europe-north2.run.app pytest tests/test_api_live.py
```

## Dashboard (tydzień 6)

Działa publicznie: **https://churn-dashboard-327791081823.europe-north2.run.app**
(wersja demonstracyjna, bez prawdziwych danych klientów; po dłuższej przerwie uruchamia się kilka sekund dłużej).

Aplikacja **Streamlit** dla działu retencji (`dashboard/app.py`), korzysta z tego samego modelu co API:

- **Lista klientów:** plik CSV (albo dane przykładowe ze zbioru testowego) → ranking ryzyka, wybór według progu
  lub liczby klientów, z którymi można się skontaktować, wykresy i lista do pobrania.
- **Opłacalność:** z kosztu oferty, zysku z zatrzymania klienta i skuteczności oferty (założenia użytkownika)
  liczy spodziewany zysk kampanii i ryzyko, od którego warto dzwonić: `koszt / (skuteczność × zysk)`.
- **Dlaczego ten klient:** które czynniki zwiększają lub zmniejszają ryzyko.
- **Jeden klient:** formularz „co, jeśli”, np. zmiana umowy z miesięcznej na roczną.
- **Porównanie modeli:** jakość i koszt (Green IT).

Plik przechodzi tę samą kontrolę danych co zapytania do API. Błędne wiersze są pokazywane z powodem odrzucenia,
a nie pomijane po cichu. Obsługiwany jest też format polskiego Excela (średniki i przecinek dziesiętny).

**Wdrożenie:** osobny obraz (`Dockerfile.dashboard`), Google Cloud Run w Sztokholmie, od 0 do 1 instancji.
Obraz jest budowany i wysyłany ręcznie, poza CI:

```bash
IMAGE=europe-north2-docker.pkg.dev/$PROJECT_ID/churn/churn-dashboard:v3   # kolejny numer wersji
gcloud auth configure-docker europe-north2-docker.pkg.dev                 # tylko za pierwszym razem
docker build --platform linux/amd64 --provenance=false -f Dockerfile.dashboard -t $IMAGE .
docker push $IMAGE
gcloud run deploy churn-dashboard --image=$IMAGE --region=europe-north2 --project=$PROJECT_ID
```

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
git clone https://github.com/justek/customer-churn-prediction.git
cd customer-churn-prediction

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

# Trening i porównanie modeli (nadpisuje models/best_model.pkl, loguje do MLflow).
# Gotowy model jest w repo; ta komenda jest potrzebna tylko do ponownego treningu.
python -m src.train

# Analiza wyników i SHAP (wymaga modelu z poprzedniego kroku)
jupyter notebook notebooks/04_analysis.ipynb

# Koszt modeli: czas, pamięć, efficiency score (wymaga wyników treningu w MLflow)
python -m src.green_it

# MLflow UI -> http://127.0.0.1:5001 (port 5000 na macOS zajmuje AirPlay)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

# API lokalnie -> http://127.0.0.1:8000/docs
uvicorn api.main:app --reload

# Dashboard -> http://localhost:8501
streamlit run dashboard/app.py

# API w Dockerze
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api

# Testy (test na działającym serwerze uruchamia się tylko z ustawionym API_URL)
pytest
API_URL=http://127.0.0.1:8000 pytest tests/test_api_live.py
```

## Struktura projektu

```
customer-churn-prediction/
├── .github/workflows/ci.yml  # CI/CD: testy, build i test obrazu, push do ghcr.io
├── config/config.yaml     # parametry: ścieżki, random_state, listy cech
├── data/raw/              # oryginalne dane (poza Git)
├── data/processed/        # dane po czyszczeniu (poza Git, odtwarzalne)
├── notebooks/             # 01_eda, 02_feature_engineering, 03_modeling, 04_analysis
├── src/
│   ├── config.py          # wczytywanie konfiguracji
│   ├── data_loader.py     # pobranie, wczytanie, czyszczenie danych
│   ├── eda.py             # funkcje pomocnicze do EDA i wykresów
│   ├── features.py        # nowe cechy, ColumnTransformer, Pipeline, podział train/test
│   ├── model.py           # definicje porównywanych modeli, zapis modelu z metadanymi
│   ├── inference.py       # wczytanie modelu i predykcja (lekki moduł dla API)
│   ├── scoring.py         # ocena klientów z pliku CSV i wyjaśnienie wyniku (dla dashboardu)
│   ├── evaluate.py        # metryki, dobór progu decyzyjnego
│   ├── train.py           # porównanie modeli, MLflow, wybór i zapis najlepszego
│   ├── analysis.py        # analiza błędów, gains, grupowanie SHAP, wykres force
│   └── green_it.py        # pomiar czasu i pamięci treningu, efficiency score
├── models/                # wybrany model (best_model.pkl) + metadane, wersjonowane w Git
├── api/
│   ├── main.py            # FastAPI: /health, /model/info, /predict, /predict/batch
│   └── schemas.py         # walidacja wejścia i format odpowiedzi (Pydantic)
├── dashboard/app.py       # dashboard Streamlit
├── tests/                 # testy pytest
├── reports/               # raport_koncowy.md, prezentacja.pdf, tabele wyników (CSV), figures/ (wykresy)
├── Dockerfile             # obraz z API (python:3.12-slim)
├── Dockerfile.dashboard   # obraz z dashboardem
├── .dockerignore
├── requirements.txt       # pełne środowisko (trening, notebooki, testy)
├── requirements-api.txt   # tylko serwowanie modelu (obraz API)
└── requirements-dashboard.txt  # obraz z dashboardem
```

## Postęp

| Tydzień | Zakres | Status |
|---|---|---|
| 1 | Definicja problemu, dane, EDA | ✅ |
| 2 | Feature engineering, pipeline | ✅ |
| 3 | Modelowanie, MLflow | ✅ |
| 4 | Analiza wyników, SHAP | ✅ |
| 5 | API, Docker, CI/CD, Cloud Run, dokumentacja | ✅ |
| 6 | Raport końcowy, Green IT, dashboard, prezentacja | ✅ |

## Autor

Justyna Pietrzyńska
