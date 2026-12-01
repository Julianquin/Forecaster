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
- **Fase 1 (MVP técnico) completa** sobre datos sintéticos: 12 casos de uso + 4 de
  explicabilidad, CLI, API, dashboard. 36 tests verdes (incluye test que prohíbe importar Nixtla fuera del adaptador), ruff limpio.
- Núcleo propio ≈ Nixtla en precisión (AutoETS WAPE 56.09 vs 55.98) — `docs/06_experimentos.md`.
- Datasets públicos ingeridos (M5, Favorita, Walmart 2014, Electricidad, M4) → `data/interim/`
  con `forecaster.data.loaders` (DuckDB). Data cards en `docs/datasets/`.
- M4: paridad con Nixtla, 2–6× más rápido (EXP-003). M5 CA_1: AutoETS gana a LightGBM (EXP-004).
- **Siguiente:** Favorita (más cercano a Colombia) y mejoras del modelo global (backlog P1).
- Última sesión: ver final de `docs/bitacora.md`.
