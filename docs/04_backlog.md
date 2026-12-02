# Backlog del proyecto Forecaster

Fuente única de tareas. Actualizado: **2026-12-01** (fin de sesión 1).

- **Prioridad:** **P0** = bloquea la fase actual · **P1** = importante · **P2** = deseable
- **Estado:** `[ ]` pendiente · `[~]` en curso / parcial · `[x]` hecho
- **Esfuerzo:** S (< 1 día) · M (1–3 días) · L (> 3 días)

Para retomar: [CLAUDE.md](../CLAUDE.md) → última entrada de [bitacora.md](bitacora.md) →
la épica **E0** y luego **E1** de este documento.

---

## E0 · Traspaso a la máquina con GPU (RTX 5090 laptop) — P0

| Estado | Tarea | Esf. | Notas |
|---|---|---|---|
| [ ] | Clonar `git@github.com:Julianquin/Forecaster.git` en la máquina nueva (crear allá su propia llave SSH) | S | Pasos en `docs/github.md` |
| [ ] | Llevar los datos (no están en git): `forecaster_data_interim_2026-12-01.tar.gz` (190 MB, en el Escritorio de Windows de WIN-MINIPC) → `tar -xzf` en la raíz del repo | S | Alternativa: `data/raw` (12 GB) + `make ingest`. Ver `docs/github.md` |
| [ ] | `make setup-gpu` (PyTorch CUDA 12.8; obligatorio para Blackwell sm_120) | S | Verificar `device_info()` → `device: cuda`, `sm_120` |
| [ ] | Correr `make test` y `make lint` en la máquina nueva | S | |
| [ ] | Medir CPU vs GPU en las 7 redes (tiempo y WAPE) → EXP-005 | S | `FORECASTER_DEVICE=cpu` vs `cuda` |
| [ ] | Probar `precision="bf16"` en GPU (velocidad vs precisión) | S | |
| [ ] | Si se quiere LightGBM en GPU: compilarlo con CUDA (la rueda pip es solo CPU) o usar XGBoost/CatBoost con `device=cuda` | M | Opcional |

## E1 · Catálogo de modelos con exógenas — P0 (en curso)

Objetivo: un catálogo propio, al estilo de las librerías de Nixtla, **solo con modelos que
usan exógenas**: futuras (F), históricas (H) y estáticas (S). Sin dependencia de Nixtla.

### Estado de lo implementado (código en el repo, probado a mano, aún sin integrar)
| Familia | Modelos | Exógenas | Archivo | Estado |
|---|---|---|---|---|
| A · Estadísticos locales | AutoARIMAX, ARIMAX, ETSX, MSTLX, CalendarRegression, CountGLM (Poisson/Tweedie) | F | `core/models/exog_stats.py` | [~] Probados en sintético: con exógenas el MAE baja ~50%; ARIMAX recupera los coeficientes (promo 19.35 vs 20 real) |
| B · ML global recursivo | 16 regresores: LightGBM (L2, Tweedie, Poisson, mediana), XGBoost, CatBoost, HistGB, RandomForest, ExtraTrees, Ridge, Lasso, ElasticNet, KNN, MLP, GLM Poisson/Tweedie | F, S | `core/regressors.py` + `core/ml.py` | [~] 8 probados en sintético (WAPE 24–27) |
| B · ML global directo | `DirectMLForecaster` (un modelo por paso) | F, **H**, S | `core/ml_direct.py` | [~] Probado: con una exógena histórica WAPE 24.5 → 23.6 |
| C · Redes (PyTorch, CPU/GPU) | MLP, NBEATSx, NHITS, TiDE, LSTM, GRU, TSMixerx | F, H, S | `core/neural/` | [~] Prueba de humo de 20 pasos OK en las 7; **sin evaluación de precisión** |
| Soporte | `LocalEngine(exog=...)` + `X_df`; `core/device.py` (auto/cpu/cuda/mps) | — | `core/engine.py` | [x] |

### Pendiente para cerrar E1
| Estado | Tarea | Esf. |
|---|---|---|
| [ ] | Registrar la familia A en `core/models/REGISTRY` y en `engines.get_local_engine(..., exog=)` | S |
| [ ] | Registro único del catálogo (`forecaster/catalog.py`): nombre, familia, tipos de exógena F/H/S, local/global, CPU/GPU, extra requerido, equivalente Nixtla, estado | S |
| [ ] | Comando `forecaster models` que liste el catálogo + documento `docs/07_catalogo_modelos.md` generado desde el registro | S |
| [ ] | Tests unitarios por modelo: ajusta/predice con F/H/S, y "con exógena ≤ error sin exógena" en una serie con efecto conocido | M |
| [ ] | Evaluación completa de las redes (600–1000 pasos) en sintético y M5 → EXP-005 (idealmente en GPU) | M |
| [ ] | Benchmark del catálogo completo en M5 CA_1 y Favorita → leaderboard por familia | M |
| [ ] | Adaptador Nixtla: pasar exógenas a AutoARIMA / MLForecast / NeuralForecast para comparar | M |
| [ ] | TFT (Temporal Fusion Transformer) con F/H/S | L |
| [ ] | DeepAR (probabilístico, Normal / Binomial negativa) con F/S | L |
| [ ] | BiTCN / TCN con exógenas | M |
| [ ] | Pérdidas probabilísticas en redes (cuantiles) además de intervalos conformales | M |
| [ ] | Exógenas históricas en el modelo recursivo (rezagos ≥ h) | S |
| [ ] | Transformaciones de exógenas estilo coreforecast: rezagos, medias/desviaciones móviles y EWM de exógenas | M |
| [ ] | Explicabilidad (SHAP) para `DirectMLForecaster` (por paso) y para las redes (gradientes integrados) | M |
| [ ] | Rendimiento de AutoARIMAX (~1.8 s/serie): medir en 3.000 series con paralelismo | S |

## E2 · Validación con datos (datasets públicos) — P0/P1

| Estado | Tarea | Esf. | Notas |
|---|---|---|---|
| [x] | Ingesta de M5, Favorita, Walmart 2014, Electricidad y M4 → `data/interim` (DuckDB) | — | ADR 0005, data cards en `docs/datasets/` |
| [x] | Benchmark M4 Hourly/Weekly/Daily: paridad con Nixtla, 2–6× más rápido | — | EXP-003 |
| [x] | Benchmark M5 CA_1 (holdout oficial): AutoETS 72.2 WAPE > LightGBM 73.4 | — | EXP-004 |
| [~] | **Favorita**: demanda tienda×familia con promociones, festivos y quincena — hecho para 72 series (EXP-005); falta escalar a las 1.729 series, petróleo y tráfico (`transactions`) | M | P0 |
| [ ] | Favorita: terremoto 2016-04-16 como anomalía real para el detector | S | |
| [ ] | Walmart 2014: jerárquico tienda→depto; señales (clima, CPI, combustible); efecto de markdowns | M | |
| [ ] | Electricidad: anomalías online sobre cortes reales; escalado a 370 series × 26k horas | M | |
| [ ] | M5 multi-tienda y jerarquía completa (5 niveles) con reconciliación | M | |
| [ ] | M4 Monthly/Quarterly/Yearly | M | Más grandes; mejor en GPU/servidor |
| [ ] | Baseline "método del cliente" (promedio móvil 4/8 semanas) en todos los reportes | S | |
| [ ] | **Conseguir un dataset real de retail colombiano** (piloto) | — | Ningún dataset actual es de Colombia |

## E3 · Calidad de modelos — P1

| Estado | Tarea | Esf. | Origen |
|---|---|---|---|
| [x] | Rezago anual (364) + Tweedie configurables en el pipeline (`ml_lags`, `ml_model`) | — | EXP-005 |
| [~] | Validación fuera de muestra del procedimiento completo como métrica estándar — hecha en el generador del portal; falta función de librería (`honest_validation`) | S | EXP-005 |
| [ ] | Efecto de promociones fuera del rango histórico (campañas grandes): features de intensidad y alerta de extrapolación | M | EXP-005 |
| [x] | Pronósticos planos: `selection="global"` por defecto (planos 11.8% → 0.9%, WAPE 15.9 → 15.6) | — | EXP-007 |
| [ ] | XGBoost como ensamble con LightGBM (S4) en GPU: hoy empate (0.1 pp) y 4× más lento en CPU | S | EXP-005, EXP-007 |
| [x] | Objetivo Tweedie configurable en el pipeline de demanda (`ml_model`) | — | EXP-004 |
| [x] | Features del modelo global: volatilidad, días sin venta, momentum de precio — evaluadas, no mejoran > 0.1 pp; quedan opcionales | — | EXP-008 |
| [ ] | Entrenar el modelo global multi-tienda / con más series (M5 completo, Favorita 1.729 series) y medir | M | EXP-004 |
| [ ] | Ensamble AutoETS + ML (promedio o por clase de demanda) | S | EXP-004 |
| [ ] | ETS multiplicativo (error/estacionalidad) en AutoETS | M | EXP-003 |
| [ ] | Doble estacionalidad para series horarias (SeasonalNaive gana en M4 Hourly) | M | EXP-003 |
| [ ] | Theta: revisar desestacionalización (brecha de MAE vs Nixtla en sintético) | S | EXP-001 |
| [x] | Elasticidad: restricción monótona (`monotone` en el modelo global) — M5 por producto: −0.69 mediana | — | EXP-006 |
| [ ] | Elasticidad cruzada (canibalización entre productos) en el simulador de precios | M | EXP-006 |
| [ ] | Anomalías: detector global con exógenas por defecto + distribución de conteo (Poisson/NegBin) | M | EXP-002 |
| [ ] | Conformal: más ventanas cuando haya historia; medir cobertura en datos reales | S | ADR 0003 |
| [ ] | Bandas conformales adaptativas en línea (ACI, conformal PID con scorecaster) implementadas desde los papers; ensanchar en días con eventos exógenos | M | Cobertura Favorita 71% |
| [ ] | Rendimiento ETS: extra `[fast]` (numba) o kernels con `lfilter` como en ARIMAX | S | |

## E4 · Producto — P1

| Estado | Tarea | Esf. |
|---|---|---|
| [x] | Prototipo del portal del cliente con ventas reales de Favorita (6 pantallas) — `docs/08_experiencia_cliente.md` | — |
| [ ] | Validar el recorrido del portal con 3–5 compradores reales antes de construir la app | M |
| [ ] | App real del portal conectada a la API (login, carga de archivos, jobs, historial de pedidos) | L |
| [ ] | Exportar pedido sugerido a Excel / ERP; comparar pedido vs venta real | M |
| [x] | Portal multi-fuente (Favorita, M5 con precios, Walmart semanal) con simulador de promoción/precio/descuentos — EXP-006 | — |
| [ ] | Reporte automático de piloto (HTML/PDF): leaderboard, gráficos, ahorro estimado vs método del cliente | M |
| [ ] | Selector de modelos del catálogo en el pipeline de demanda (`run_demand_pipeline(models=...)`) | S |
| [ ] | Persistir modelos entrenados (`models/`) con versión, config y hash de datos | M |
| [ ] | API: endpoint del pipeline completo (hoy solo modelos locales); jobs asíncronos | M |
| [ ] | Dashboard: pestaña "Catálogo" y comparación de modelos con/sin exógenas | M |
| [ ] | Conectores de datos: Excel/CSV subido, SQL, plantillas de ERP/POS comunes en Colombia | L |
| [ ] | Multi-cliente (tenant) con autenticación real (JWT/OAuth) y aislamiento de datos | L |
| [ ] | Seguimiento de experimentos (MLflow o CSV versionado) y model cards por cliente | M |

## E5 · MLOps y despliegue — P1/P2

| Estado | Tarea | Esf. |
|---|---|---|
| [x] | CI: simulado en entorno limpio (OK); workflow con matriz pandas 2/3, caché y concurrencia — verificar la primera corrida en la pestaña Actions de GitHub | — |
| [ ] | Construir y probar la imagen Docker (CPU) y una variante GPU (base `nvidia/cuda`) | M |
| [ ] | Monitoreo: drift de datos, degradación del WAPE, reentrenamiento programado | L |
| [ ] | Despliegue cloud con región cercana a Colombia y opción on-premise | L |

## E6 · Negocio — P1 (paralelo)

| Estado | Tarea | Esf. |
|---|---|---|
| [ ] | 3–5 entrevistas de descubrimiento con retailers colombianos | M |
| [ ] | Guion de entrevista de 30 min con el portal (recorrido, preguntas por pantalla, qué medir: confianza en el número, uso del rango, decisión de pedido) | S |
| [ ] | 1–2 pilotos con datos reales; caso de éxito documentado | L |
| [ ] | Definir precios y empaquetado (piloto / SaaS / servicios) | S |
| [ ] | Contrato de tratamiento de datos (Ley 1581 de 2012) y plantilla de NDA | S |
| [ ] | Revisar licencias: los datasets de Kaggle son solo para I+D, no para material comercial | S |

## E7 · Ideas — P2

- [ ] Embeddings de combinaciones de promociones (notebook `EMB PROMOS.ipynb`, Word2Vec) como feature.
- [ ] Adaptador TimeGPT opcional (extra `[timegpt]`) solo para benchmark.
- [ ] Optimización de inventario (stock de seguridad desde los intervalos) y de precios.
- [ ] Modelos fundacionales abiertos de series de tiempo como benchmark (con GPU).
- [ ] i18n del dashboard y tema oscuro.

---

## Hecho (histórico)
- [x] 2026-12-01 Scaffold, núcleo propio, 12 casos de uso, explicabilidad, CLI/API/dashboard, tests, CI, docs.
- [x] 2026-12-01 Fix: métricas premiaban modelos no aplicados (NaN → WAPE 0).
- [x] 2026-12-01 Fix: tráfico recursivo "abría" la tienda en horas cerradas (exógena `is_open`).
- [x] 2026-12-01 Fix: `price_index` confundía inflación con precio (ADR 0004).
- [x] 2026-12-01 Ingesta de datasets públicos + benchmarks M4 y M5 (EXP-003, EXP-004).
- [x] 2026-12-01 Base del catálogo con exógenas: familias A, B y C implementadas (sin integrar); motor local con `exog`; selección de dispositivo CPU/GPU; ARIMAX 16× más rápido con `lfilter`.
