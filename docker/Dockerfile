FROM python:3.12-slim

# libgomp: requerido por LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY pyproject.toml README.md ./
COPY src ./src
COPY conf ./conf
COPY app ./app
RUN pip install --no-cache-dir ".[app,explain]"

ENV FORECASTER_ENV=prod
EXPOSE 8000 8501
# API por defecto; para el dashboard: docker run ... streamlit run app/dashboard.py
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
