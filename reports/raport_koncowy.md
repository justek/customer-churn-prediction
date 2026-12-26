# Przewidywanie odejść klientów operatora telekomunikacyjnego

**Raport końcowy projektu dyplomowego** · kurs Data Scientist Online + AI · Justyna Pietrzyńska · grudzień 2026

Kod: [github.com/justek/customer-churn-prediction](https://github.com/justek/customer-churn-prediction) ·
[Dashboard](https://churn-dashboard-327791081823.europe-north2.run.app) ·
[API](https://churn-api-327791081823.europe-north2.run.app/docs)

## 1. Podsumowanie

Projekt odpowiada na pytanie, którym klientom operator powinien zaproponować ofertę retencyjną, zanim odejdą.
Wybrany model, regresja logistyczna, wskazuje **76% odchodzących klientów**, a **54% wskazanych** osób faktycznie odchodzi.
Wszystkie cele postawione na początku projektu zostały spełnione na zbiorze testowym:

| Metryka (zbiór testowy, 1 409 klientów) | Wynik | Cel |
|---|---|---|
| ROC-AUC | 0,848 | ≥ 0,84 ✅ |
| Recall (odsetek wykrytych odejść) | 0,759 | ≥ 0,75 ✅ |
| Precision (odsetek trafnych wskazań) | 0,544 | ≥ 0,50 ✅ |

- **Prosty model wystarczył.** Lasy losowe i boosting nie dały lepszego wyniku, a są od 24 do 513 razy większe.
- **Najsilniejszy sygnał odejścia to umowa miesięczna**, a najbardziej ryzykowny okres to pierwsze pół roku.
- **Główna słabość:** model przeocza 93% odejść wśród klientów z umową roczną lub dwuletnią.
  Bez danych o końcu umowy trudno to poprawić.
- **Model działa publicznie jako API i dashboard** w regionie zasilanym według Google w 100% energią bezemisyjną.

## 2. Problem i miara sukcesu

Pozyskanie nowego klienta zwykle kosztuje więcej niż utrzymanie obecnego. Dział retencji może skontaktować się
tylko z częścią klientów, więc potrzebuje listy osób o najwyższym ryzyku odejścia. To zadanie klasyfikacji
binarnej: klient odchodzi (1) albo zostaje (0).

Odchodzi 26,5% klientów. Model, który każdemu przewiduje „zostaje”, ma więc 73,5% accuracy i jest bezużyteczny.
Dlatego modele porównuję po **ROC-AUC**, a próg decyzyjny dobieram pod **recall**: pominięty odchodzący klient
to utracony przychód, a niepotrzebna oferta kosztuje zwykle znacznie mniej.

## 3. Dane i ich analiza

Dane to publiczny zbiór IBM Telco Customer Churn: 7 043 klientów i 21 kolumn (demografia, umowa, usługi, płatności).
Nie ma w nim duplikatów. Jedyny problem to 11 pustych wartości `TotalCharges` u klientów z zerowym stażem,
które uzupełniłam zerem.

| Czynnik | Odsetek odejść |
|---|---|
| Umowa miesięczna / roczna / dwuletnia | 43% / 11% / 3% |
| Staż do 6 miesięcy / ponad 5 lat | 53% / 7% |
| Światłowód / DSL | 42% / 19% |
| Płatność czekiem elektronicznym / inne metody | 45% / 15–19% |

![Odsetek odejść według typu umowy](figures/eda_05_contract.png)

![Odsetek odejść według stażu klienta](figures/eda_04_tenure_churn.png)

Płeć i posiadanie telefonu nie mają związku z odejściami, dlatego model ich nie używa. W przypadku płci to też
korzyść etyczna, bo jest cechą wrażliwą.

## 4. Nowe cechy

Sprawdziłam 10 pomysłów na nowe cechy, dodając każdą osobno i mierząc zmianę ROC-AUC w walidacji krzyżowej
(5 foldów × 3 powtórzenia, tylko zbiór treningowy).

- **Zostały trzy:** logarytm stażu, logarytm sumy opłat oraz interakcja umowy miesięcznej ze stażem.
  Każda poprawiła wynik w 14 z 15 foldów. Ryzyko spada najszybciej w pierwszych miesiącach, a sam staż
  w skali liniowej tego nie oddaje.
- **Odpadły cechy „biznesowe”**, np. liczba usług czy światłowód z umową miesięczną. Regresja logistyczna
  ma już tę informację w kolumnach, z których powstały.

Razem dało to wzrost ROC-AUC z 0,847 do 0,852. To niewiele, ale poprawa jest systematyczna.

![Wpływ pojedynczych cech na ROC-AUC](figures/fe_16_feature_ablation.png)

## 5. Modelowanie

Porównałam dwa modele bazowe i sześć algorytmów strojonych losowym przeszukiwaniem (25 zestawów parametrów × 5 foldów).
Przygotowanie danych jest częścią pipeline'u, więc uczy się wyłącznie na danych treningowych każdego foldu.
Zbiór testowy (20% danych) nie wpłynął na wybór modelu, cech ani progu. Eksperymenty zapisałam w MLflow.

| Model | ROC-AUC (walidacja krzyżowa) | Rozmiar |
|---|---|---|
| **Regresja logistyczna (wybrana)** | **0,851 ± 0,012** | **8 kB** |
| XGBoost | 0,849 ± 0,013 | 202 kB |
| Las losowy | 0,848 ± 0,011 | 4 271 kB |
| HistGradientBoosting | 0,847 ± 0,012 | 351 kB |
| Regresja logistyczna bez nowych cech (bazowa) | 0,846 ± 0,013 | 8 kB |
| KNN | 0,846 ± 0,010 | 1 240 kB |
| Drzewo decyzyjne | 0,830 ± 0,011 | 15 kB |
| Dummy (bazowy) | 0,500 | 8 kB |

Różnice między pięcioma najlepszymi strojonymi modelami są mniejsze niż rozrzut między foldami, więc nie można
powiedzieć, że regresja logistyczna jest dokładniejsza. Jest za to co najmniej równie dobra, a przy tym
najmniejsza i najłatwiejsza do wyjaśnienia.

### Próg decyzyjny

Przy domyślnym progu 0,5 model wykrywa tylko 52% odejść w zbiorze testowym. Próg **0,31**, dobrany na danych treningowych,
pozwala wykryć 89 odchodzących klientów więcej (284 zamiast 195 z 374) kosztem 141 dodatkowych
niepotrzebnych ofert.

![Macierz pomyłek przy progu 0,5 i 0,31](figures/analysis_22_confusion_matrix.png)

## 6. Co wynika z modelu

**Ranking jest przydatny przy ograniczonym budżecie.** W grupie 10% klientów o najwyższym ryzyku odchodzi 77%,
czyli 2,9 razy więcej niż przy losowym wyborze. Kontakt z 20% klientów obejmuje 51% wszystkich odchodzących.
Prawdopodobieństwa są też dobrze skalibrowane: gdy model podaje 60%, odchodzi mniej więcej 60% takich klientów.

![Krzywa zysku i kalibracja](figures/analysis_24_gains_calibration.png)

**Najważniejsze czynniki według SHAP** to typ umowy oraz pakiet usług wraz z ceną, a potem suma opłat i staż.
To zależności, a nie dowód przyczynowości: model nie mówi, że zmiana umowy zatrzyma klienta.

![Ważność cech według SHAP](figures/analysis_28_shap_importance_grouped.png)

### Czy kampania się opłaca

Dashboard zawiera kalkulator: użytkownik podaje koszt oferty, zysk z zatrzymania klienta i skuteczność oferty,
a aplikacja liczy spodziewany zysk. Ofertę warto złożyć, gdy ryzyko klienta przekracza `koszt / (skuteczność × zysk)`.

Przykład dla zbioru testowego przy założeniach: koszt 50, zysk 600, skuteczność 30%:

| Kogo objąć ofertą | Spodziewany zysk |
|---|---|
| 564 klientów o ryzyku co najmniej 28% | 26 209 |
| wszystkich 1 409 klientów | −2 670 |

Ten sam rachunek dla 564 klientów, ale na faktycznych odejściach zamiast prawdopodobieństw, daje 24 360, czyli
ok. 7% mniej. Kwoty i skuteczność są założeniami, bo nie ma ich w danych. Skuteczność trzeba zmierzyć w teście A/B.

### Gdzie model się myli

Błędy analizowałam na zbiorze treningowym (predykcje out-of-fold), żeby nie dopasowywać wniosków do testu.

- **Przeoczone odejścia** to głównie klienci, którzy wyglądają na lojalnych. Umowę roczną lub dwuletnią ma tylko 11%
  odchodzących, ale aż 42% przeoczonych.
- **Fałszywe alarmy** mają profil typowego odchodzącego: krótki staż, umowa miesięczna, światłowód.
  Na podstawie dostępnych danych nie da się ich odróżnić.

![Odsetek przeoczonych odejść według segmentu](figures/analysis_32_miss_rate_segments.png)

## 7. Wdrożenie

| Element | Rozwiązanie |
|---|---|
| API | FastAPI: predykcja dla jednego klienta i do 1000 naraz, informacje o modelu, kontrola stanu |
| Dashboard | Streamlit: ranking klientów z pliku CSV, opłacalność kampanii, wyjaśnienie wyniku, porównanie modeli |
| Walidacja | błędne lub niespójne dane są odrzucane z opisem błędu |
| Docker | obraz `python:3.12-slim`, serwer bez uprawnień roota |
| CI/CD | GitHub Actions: testy, budowa obrazu, test kontenera, publikacja obrazu |
| Chmura | API i dashboard w Google Cloud Run, Sztokholm; bez ruchu nie działa żadna instancja |

API działa w chmurze z tego samego obrazu, który przeszedł testy w CI. Obraz dashboardu jest budowany osobno,
a nowe wersje obu usług wdrażam ręcznie.
Odpowiedź serwera (test na `/health`, razem z siecią) trwa ok. 0,14 s, a po dłuższej przerwie dłużej,
bo kontener musi się uruchomić.

## 8. Green IT

### Jakość a koszt modeli

Każdy model wytrenowałam 15 razy z najlepszymi parametrami, w osobnym procesie na komputerze z procesorem Apple M4.
Tabela podaje medianę czasu i szczytowe zużycie pamięci całego procesu. Wzór z kursu:

> efficiency score = accuracy / (czas treningu [s] × pamięć [GB])

| Model | Accuracy | Trening | Pamięć | Predykcja dla 1000 klientów | Efficiency score |
|---|---|---|---|---|---|
| Dummy | 0,735 | 0,023 s | 207 MB | 3,4 ms | 161 |
| KNN | 0,774 | 0,024 s | 214 MB | 18,8 ms | 155 |
| Regresja logistyczna (bazowa) | 0,773 | 0,034 s | 214 MB | 3,6 ms | 109 |
| **Regresja logistyczna (wybrana)** | **0,772** | **0,035 s** | **206 MB** | **3,8 ms** | **108** |
| Drzewo decyzyjne | 0,745 | 0,039 s | 215 MB | 3,4 ms | 92 |
| XGBoost | 0,774 | 0,057 s | 217 MB | 4,2 ms | 65 |
| HistGradientBoosting | 0,770 | 0,141 s | 214 MB | 11,6 ms | 26 |
| Las losowy | 0,772 | 0,408 s | 219 MB | 15,7 ms | 9 |

*Accuracy pochodzi z walidacji krzyżowej przy progu dobranym dla każdego modelu.*

![Czas, pamięć i efficiency score](figures/green_33_efficiency.png)

**Dlaczego nie wybrałam modelu z najwyższym wynikiem?** Sam wzór prowadzi tu na manowce: wygrywa Dummy, który nie wykrywa
żadnego odejścia. Są trzy powody:

1. Accuracy słabo rozróżnia modele przy niezbalansowanych klasach.
2. Pamięć prawie się nie różni, bo zajmują ją głównie Python i biblioteki, więc o wyniku decyduje czas treningu.
3. Wzór pomija koszt predykcji. KNN trenuje się szybko, bo tylko zapamiętuje dane, ale przewiduje 5 razy wolniej
   od wybranego modelu i zajmuje 149 razy więcej miejsca. Wdrożony model trenuje się rzadko, a używa stale.

Dlatego najpierw stosuję kryterium jakości, a dopiero potem koszt. Za równie dobre uznaję modele, których ROC-AUC jest niższe
od najlepszego o najwyżej 0,005, i spośród nich wybieram najszybszy w treningu. Regresja logistyczna wygrywa
w obu krokach. KNN minimalnie nie mieści się w tej granicy.

**Czy dłuższy trening by się opłacił?** Nie. Las losowy trenuje się około 12 razy dłużej i nie daje lepszego wyniku.

### Ślad węglowy

- **Trening:** strojenie wszystkich modeli trwało łącznie 31 s, z czego 78% przypadło na las losowy i HistGradientBoosting.
  Przy założonym poborze 50 W to ok. 0,4 Wh, czyli ok. 0,2 g CO₂ przy emisji sieci w Polsce. To szacunek rzędu
  wielkości, bo poboru mocy nie mierzyłam.
- **Region chmury:** serwer stoi w Sztokholmie, gdzie emisja sieci jest ok. 26 razy niższa niż w Warszawie.

| Region Google Cloud (dane za 2025) | Energia bezemisyjna | Emisja sieci (gCO₂eq/kWh) |
|---|---|---|
| **Sztokholm (wybrany)** | **100%** | **19** |
| Finlandia | 98% | 30 |
| Paryż | 96% | 16 |
| Warszawa | 81% | 499 |

*Źródło: [Google Cloud, region-carbon-info](https://github.com/GoogleCloudPlatform/region-carbon-info).*

### Pozostałe decyzje

- **Bez ruchu nie działa żaden serwer**, bo Cloud Run skaluje się do zera.
- **Model (8 kB) jest w repozytorium**, więc budowa obrazu nie wymaga treningu ani pobierania danych.
- **Obraz API ma 8 pakietów** potrzebnych do predykcji, bez narzędzi do treningu. Nadal zajmuje ok. 720 MB, głównie przez
  pandas, numpy i scikit-learn, więc tu jest jeszcze miejsce na poprawę.
- **CI korzysta z cache** pakietów, danych i warstw obrazu, a zmiany samej dokumentacji go nie uruchamiają.

## 9. Rekomendacje dla biznesu

1. **Zachęcać do przejścia z umowy miesięcznej na roczną**, np. rabatem. To segment o największym ryzyku.
2. **Zaopiekować się klientem w pierwszych 6 miesiącach**, np. kontaktując się po 1. i 3. miesiącu.
3. **Zbadać ofertę światłowodową**, bo odejścia są tam ponad dwa razy częstsze niż przy DSL.
4. **Sprawdzić działania w teście A/B**, zanim obejmą wszystkich, bo model pokazuje zależności, a nie skutki.

## 10. Ograniczenia i dalsze kroki

**Ograniczenia.** Dane pochodzą z jednego okresu i od jednego operatora, więc nie wiadomo, jak model zadziała na innych
klientach ani jak szybko się zestarzeje. Próg wynika z przyjętego celu recall, a nie z rzeczywistych kosztów.

**Dalsze kroki, od najważniejszego:**

1. Dodać datę końca umowy, zgłoszenia do obsługi i awarie. To największa szansa na wykrycie przeoczanych odejść.
2. Wstawić do kalkulatora opłacalności rzeczywiste koszty i skuteczność oferty, a potem na ich podstawie ustalić próg.
3. Sprawdzić osobny próg dla umów długoterminowych.
4. Monitorować jakość i automatycznie trenować model na nowych danych.

## Jak odtworzyć wyniki

Instrukcja instalacji jest w [README](../README.md). Podział danych i modele używają `random_state = 42`.

```bash
python -m src.data_loader   # dane
python -m src.train         # porównanie modeli -> reports/model_comparison.csv
python -m src.green_it      # koszt modeli -> reports/green_it.csv
```

Szczegóły kolejnych etapów są w notebookach: [EDA](../notebooks/01_eda.ipynb),
[cechy](../notebooks/02_feature_engineering.ipynb), [modelowanie](../notebooks/03_modeling.ipynb),
[analiza wyników](../notebooks/04_analysis.ipynb).

*Kod i raport powstały z pomocą asystenta AI (Claude Code).*
