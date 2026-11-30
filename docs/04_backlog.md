# Backlog

Prioridad: **P0** bloquea la fase actual · **P1** importante · **P2** deseable.
Estado: `[ ]` pendiente · `[~]` en curso · `[x]` hecho (mover a "Hecho" con fecha).

## P0 — Fase 2: datos reales
- [ ] Copiar los datasets del usuario a `data/raw/` y registrar cada uno en `docs/05_datos.md`.
- [ ] Script/notebook de mapeo de cada dataset al formato largo (`data.io.to_nixtla_format`).
- [ ] `make validate` + EDA por dataset (`notebooks/01_eda_<dataset>.ipynb`), data card.
- [ ] Backtest por dataset y entrada en `06_experimentos.md`.
- [ ] Baseline "método del cliente" (promedio móvil 4/8 semanas) para comparar en pilotos.

## P1 — Calidad de modelos
- [ ] AutoARIMA propio (hoy solo vía motor Nixtla).
- [ ] ETS con error/estacionalidad multiplicativa; MSTL para estacionalidad múltiple (tráfico).
- [ ] Elasticidad: restricción monótona en LightGBM para `price_index` (`monotone_constraints`)
      y/o modelo log-log por categoría; comparar contra la verdad sintética.
- [ ] Anomalías: detector global con exógenas (promo, calendario) por defecto y
      distribución de conteo (Poisson/NegBin) para series de bajo volumen.
- [ ] Conformal: más ventanas por defecto cuando haya historia suficiente; medir cobertura.
- [ ] Rendimiento ETS: probar extra `[fast]` (numba) y medir.

## P1 — Producto
- [ ] Reporte automático de piloto (HTML/PDF) con leaderboard, gráficos y ahorro estimado.
- [ ] Persistir modelos entrenados (`models/`) con versión y config.
- [ ] Endpoint API para pipeline completo de demanda (hoy solo modelos locales).

## P2
- [ ] Adaptador opcional TimeGPT (extra `[timegpt]`) solo para benchmark.
- [ ] Modelos neuronales propios ligeros (N-BEATS).
- [ ] i18n del dashboard; tema oscuro.

## Hecho
- [x] 2026-12-01 Scaffold, núcleo propio, 12 casos de uso, explicabilidad, CLI/API/dashboard, tests, CI, docs.
- [x] 2026-12-01 Fix: métricas premiaban modelos no aplicados (NaN → WAPE 0).
- [x] 2026-12-01 Fix: tráfico recursivo "abría" la tienda en horas cerradas (exógena `is_open`).
- [x] 2026-12-01 Fix: `price_index` confundía inflación con precio (ADR 0004).
