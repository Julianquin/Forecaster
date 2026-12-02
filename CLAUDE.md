# CLAUDE.md — contexto del proyecto Forecaster

> Archivo que Claude Code carga automáticamente. Mantenerlo CORTO y VIGENTE.
> El detalle vive en `docs/`. Al terminar cada sesión: actualizar `docs/bitacora.md`
> y, si cambió el estado, la sección "Estado actual" de este archivo.

## Qué es
Producto/servicio de **forecasting para retail en Colombia** (SaaS + consultoría).
Inspirado en el ecosistema Nixtla, pero con **núcleo propio** en `src/forecaster/core`
(numpy/pandas/scipy/LightGBM). Nixtla es solo un **motor opcional** para benchmark y
modelos que aún no tenemos (decisión del usuario, ver `docs/adr/0002`).

## Reglas del proyecto (no negociables)
1. **Ninguna importación de Nixtla fuera de `src/forecaster/engines/nixtla_adapter.py`.**
   Todo el producto debe funcionar con `pip install -e ".[app,explain,dev]"` (sin Nixtla).
2. Formato canónico largo: `unique_id, ds, y` (+ exógenas). Salidas de modelos con el mismo
   formato que Nixtla: `<alias>`, `<alias>-lo-<nivel>`, `<alias>-hi-<nivel>`.
3. Configuración en `conf/config.yaml` (overrides en `conf/use_cases/*.yaml`). Nada de
   rutas absolutas ni secretos en código (`.env`, ver `.env.example`).
4. `data/raw` es inmutable y no va a git. Datasets del cliente: ver `docs/05_datos.md`.
5. Sin leakage: features futuras solo con información conocida a futuro (calendario,
   precio/promo planificados). Validar con backtest (`cross_validation`), nunca in-sample.
6. Toda decisión de arquitectura -> ADR en `docs/adr/`. Todo experimento relevante ->
   `docs/06_experimentos.md`.
7. Idioma: código en inglés (nombres), docstrings/docs en español.
8. **Git: el usuario hace los commits y el push.** Claude deja los cambios en el árbol de
   trabajo y entrega la lista de archivos + un mensaje de commit listo para pegar, **sin**
   líneas `Co-Authored-By` ni ninguna atribución a Claude.

## Mapa rápido
| Necesito…                         | Dónde                                       |
|-----------------------------------|---------------------------------------------|
| Modelos locales (ETS, Theta, Croston…) | `src/forecaster/core/models/`          |
| Orquestar por serie / backtest    | `core/engine.py` (`LocalEngine`)            |
| Modelo global con exógenas        | `core/ml.py` (`GlobalMLForecaster`)         |
| Intervalos / métricas / jerarquía | `core/intervals.py`, `metrics.py`, `reconciliation.py` |
| Casos de uso (12)                 | `src/forecaster/usecases/`                  |
| Explicabilidad (SHAP etc.)        | `src/forecaster/explain/`                   |
| Calendario Colombia (festivos, quincena, prima) | `src/forecaster/data/calendar.py` |
| CLI / API / Dashboard             | `src/forecaster/cli.py`, `app/api.py`, `app/dashboard.py` |

## Comandos
```bash
make setup        # entorno sin Nixtla      | make setup-full  # + Nixtla (benchmark)
make demo-data    # datos sintéticos         | make test / make lint
make forecast     # pipeline demanda         | make benchmark   # núcleo vs Nixtla
make dashboard    # :8501                    | make api         # :8000/docs
```

## Estado actual (actualizar al cerrar sesión)
- Fase 1 completa (12 casos de uso, CLI/API/dashboard). Datasets públicos ingeridos
  (`forecaster.data.loaders`, data cards en `docs/datasets/`). M4: paridad con Nixtla,
  2–6× más rápido (EXP-003). M5 CA_1: AutoETS gana a LightGBM (EXP-004).
- **En curso: catálogo de modelos con exógenas** (épica E1 del backlog). Código de las
  familias A (`core/models/exog_stats.py`), B (`core/regressors.py`, `core/ml_direct.py`) y
  C (`core/neural/`, PyTorch CPU/GPU) escrito y probado a mano; falta integrarlo y evaluarlo.
- **Cómputo:** `compute.device: auto` (env `FORECASTER_DEVICE`). Máquina principal desde la
  sesión 2: laptop con RTX 5090 → `make setup-gpu` (CUDA 12.8).
- **Datos:** `data/raw/DATA FORECAST/` (12 GB) NO está en git: copiarlo a mano y correr
  `make ingest`.
- **Portal del cliente (prototipo)** con ventas reales de Favorita: `app/prototype/` +
  `scripts/build_client_demo.py`; artifact https://claude.ai/artifact/Ft4YMC1qwRT6H2WqSWygRr
  (`docs/08_experiencia_cliente.md`), 3 fuentes (Favorita, M5, Walmart). Modelo: LightGBM Tweedie +
  rezago 364 para TODAS las series (`selection="global"`, EXP-007); XGBoost no mejora (no se usa).
- snowclaw (proyecto externo del usuario): decisión de NO integrar por ahora.
- **Siguiente:** validar el portal con compradores → E1 (catálogo) → escalar Favorita.
  E0 (traspaso a GPU) cuando el usuario cambie de máquina. Backlog: `docs/04_backlog.md`.
