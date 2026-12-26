# Obraz z API do predykcji churnu.
#   docker build -t churn-api .
#   docker run --rm -p 8000:8000 churn-api        ->  http://127.0.0.1:8000/docs
#
# Green IT: obraz slim, tylko zależności do predykcji (bez xgboost, mlflow, shap, jupyter),
# gotowy model kopiowany z repo zamiast trenowania przy każdym buildzie.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# zależności osobno, przed kodem: zmiana kodu nie wymusza ponownej instalacji pakietów (cache warstw)
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# serwer nie działa jako root
RUN useradd --create-home --uid 1000 appuser

COPY config ./config
COPY src/__init__.py src/config.py src/features.py src/inference.py ./src/
COPY api ./api
COPY models/best_model.pkl models/metadata.json ./models/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# PORT ustawia np. Google Cloud Run; lokalnie domyślnie 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
