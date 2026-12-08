# Image de l'API de score. Ordre pensé pour le cache : dépendances d'abord, code ensuite, modèle en dernier.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    MODEL_PATH=/app/models/model.joblib META_PATH=/app/models/model_meta.json LOG_DIR=/app/monitoring/logs

WORKDIR /app
# 1. Couche la plus stable : les dépendances (reconstruite seulement si requirements-api.txt change)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2. Code applicatif
COPY src/__init__.py src/common.py src/features.py src/motifs.py ./src/
COPY params.yaml .
COPY api/ ./api/

# 3. Modèle : change à chaque promotion, donc en dernier
COPY models/model.joblib models/model_meta.json ./models/

RUN useradd --create-home api && mkdir -p /app/monitoring/logs && chown -R api /app/monitoring
USER api
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://localhost:8000/health').status!=200)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
