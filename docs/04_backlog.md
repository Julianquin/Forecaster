# Backlog

Prioridad: **P0** bloquea la fase actual · **P1** importante · **P2** deseable.
Estado: `[ ]` pendiente · `[~]` en curso · `[x]` hecho (mover a "Hecho" con fecha).

## P0 — Fase 2: datos reales
- [x] Datasets del usuario en `data/raw/DATA FORECAST/` (M5, Favorita, Walmart 2014, Electricidad, M4) — 2026-12-01.
- [x] Ingesta al formato canónico con DuckDB → `data/interim/` + data cards (`docs/datasets/`).
- [x] Benchmark M4 (Hourly, Weekly, Daily muestra) núcleo vs Nixtla — EXP-003.
- [x] Benchmark M5 holdout oficial (tienda CA_1) — EXP-004: AutoETS 72.2 WAPE > LightGBM 73.4 (Tweedie).
- [ ] Favorita: pipeline de demanda tienda×familia con `promo_share`, `oil`, festivos (el más cercano a Colombia).
- [ ] Favorita: tráfico con `transactions`; terremoto 2016-04-16 como anomalía real conocida.
- [ ] Walmart 2014: jerárquico tienda→depto y señales (clima, CPI, combustible, markdowns).
- [ ] Electricidad: anomalías online sobre cortes reales; escalado a 370 series × 26k horas.
- [ ] M4 Monthly/Quarterly/Yearly (grandes) cuando el núcleo sea más rápido.
- [ ] Baseline "método del cliente" (promedio móvil 4/8 semanas) en todos los reportes.
- [ ] Conseguir un dataset real de retail colombiano (piloto) — ningún dataset actual es de Colombia.

## P1 — Calidad de modelos
- [ ] Modelo global: objetivo Tweedie configurable (ganó a L2 en M5: 73.4 vs 74.5 WAPE).
- [ ] Modelo global: más features (desviación móvil, cambio/momentum de precio, días desde
      la última venta, rezagos de exógenas) y entrenamiento multi-tienda en M5.
- [ ] Ensamble AutoETS + LightGBM (promedio o por clase de demanda) y medir en M5.
- [ ] Exógenas solo-históricas (petróleo, clima observado): soporte como exógenas rezagadas
      en el modelo global (hoy solo se aceptan exógenas conocidas a futuro).
- [ ] Modelo estadístico con exógenas (regresión + ETS de residuos / ARIMAX) para series cortas.
- [ ] Adaptador Nixtla: pasar exógenas a AutoARIMA (hoy solo envía unique_id, ds, y).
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
- [ ] Embeddings de combinaciones de promociones (idea del notebook `EMB PROMOS.ipynb`, Word2Vec) como feature del modelo global cuando el cliente tenga promos con nombre/mecánica.
- [ ] Adaptador opcional TimeGPT (extra `[timegpt]`) solo para benchmark.
- [ ] Modelos neuronales propios ligeros (N-BEATS).
- [ ] i18n del dashboard; tema oscuro.

## Hecho
- [x] 2026-12-01 Scaffold, núcleo propio, 12 casos de uso, explicabilidad, CLI/API/dashboard, tests, CI, docs.
- [x] 2026-12-01 Fix: métricas premiaban modelos no aplicados (NaN → WAPE 0).
- [x] 2026-12-01 Fix: tráfico recursivo "abría" la tienda en horas cerradas (exógena `is_open`).
- [x] 2026-12-01 Fix: `price_index` confundía inflación con precio (ADR 0004).
