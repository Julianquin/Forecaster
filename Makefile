PY ?= .venv/bin/python
DATA ?= data/raw/retail_sintetico.parquet


.PHONY: help setup setup-full setup-gpu ingest demo-data validate forecast backtest benchmark hierarchical anomalies test lint format api dashboard docker clean

help:            ## Lista de comandos
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup:           ## Crea .venv e instala núcleo + app + dev (sin Nixtla)
	python3 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[app,explain,dev]"

setup-full:      ## setup + datos + Nixtla (benchmark) + redes en CPU
	$(PY) -m pip install -e ".[app,explain,dev,data,nixtla,boost]"
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu

setup-gpu:       ## setup-full con PyTorch CUDA 12.8 (requerido por RTX 50xx / Blackwell)
	$(PY) -m pip install -e ".[app,explain,dev,data,nixtla,boost]"
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cu128
	$(PY) -c "from forecaster.core.device import device_info; print(device_info())"

ingest:          ## Ingiere los datasets públicos (requiere data/raw/DATA FORECAST)
	$(PY) -m forecaster.cli ingest all

demo-data:       ## Genera datos sintéticos en data/raw
	$(PY) -m forecaster.cli demo-data

validate:        ## Valida DATA
	$(PY) -m forecaster.cli validate $(DATA)

forecast:        ## Pipeline de demanda sobre DATA
	$(PY) -m forecaster.cli forecast $(DATA)

backtest:        ## Backtest de modelos locales sobre DATA
	$(PY) -m forecaster.cli backtest $(DATA)

benchmark:       ## Núcleo propio vs Nixtla
	$(PY) -m forecaster.cli benchmark $(DATA)

hierarchical:    ## Pronóstico jerárquico reconciliado
	$(PY) -m forecaster.cli hierarchical $(DATA)

anomalies:       ## Detección de anomalías
	$(PY) -m forecaster.cli anomalies $(DATA)

test:            ## Tests
	$(PY) -m pytest

lint:            ## Ruff
	$(PY) -m ruff check src app tests

format:          ## Formatea el código
	$(PY) -m ruff format src app tests

api:             ## API REST en :8000 (docs en /docs)
	$(PY) -m uvicorn app.api:app --reload --port 8000

dashboard:       ## Dashboard demo en :8501
	$(PY) -m streamlit run app/dashboard.py

docker:          ## Construye la imagen
	docker build -f docker/Dockerfile -t forecaster:latest .

clean:           ## Borra artefactos regenerables
	rm -rf data/processed/* data/interim/* .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
