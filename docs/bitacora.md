# Bitácora de sesiones

Registro cronológico para retomar el trabajo sin perder contexto. **Al cerrar cada
sesión** agregar una entrada (plantilla abajo) y actualizar "Estado actual" en `CLAUDE.md`.

**Para retomar:** leer `CLAUDE.md` → la última entrada de esta bitácora → `docs/04_backlog.md` (P0).

---

## 2026-12-01 · Sesión 1 — Creación del proyecto
**Objetivo:** crear el proyecto de forecasting retail para Colombia inspirado en Nixtla.

**Decisiones:**
- Arquetipo *service* (ADR 0001).
- A pedido del usuario: **no depender de Nixtla** → núcleo propio + Nixtla como motor
  opcional (ADR 0002). Opción elegida entre: núcleo propio / vendorizar / reimplementar todo / pip.
- Intervalos conformales por defecto (ADR 0003); `price_index` sobre precio regular (ADR 0004).

**Hecho:**
- Núcleo propio completo; 12 casos de uso + 4 de explicabilidad; CLI, API, dashboard.
- Datos sintéticos colombianos (festivos, quincenas, primas, promos, canibalización, anomalías).
- 36 tests, ruff limpio, CI, Dockerfile. Benchmark: paridad con Nixtla (EXP-001).
- Bugs encontrados y corregidos: métricas con NaN, tráfico en horas cerradas,
  confusión inflación/precio, umbral de anomalías (MAD → desviación recortada),
  inicialización estacional de ETS.

**Pendiente / siguiente sesión:**
- Los datasets reales del usuario **aún no están en el repo** → copiarlos a `data/raw/` y
  seguir el P0 del backlog.

---

## 2026-12-01 · Sesión 1 (cont.) — Datasets públicos y benchmarks
**Objetivo:** incorporar los datasets del usuario y validar el núcleo con datos reales.

**Hecho:**
- Commit inicial `cc88457`.
- Datos del usuario en `data/raw/DATA FORECAST/`: M5, Favorita (Ecuador), Walmart 2014,
  Electricidad UCI, M4 + notebooks previos (cargadores; embeddings Word2Vec de promos).
  Todos públicos; **ninguno colombiano**.
- `forecaster/data/loaders.py` (DuckDB → Parquet, ADR 0005): 12 GB CSV → ~220 MB en `data/interim/`.
  CLI `forecaster ingest|bench-m4|bench-m5`. Data cards en `docs/datasets/`.
- EXP-003 M4: paridad con Nixtla y 2–6× más rápido.
- EXP-004 M5 CA_1: AutoETS 72.2 WAPE gana; LightGBM 74.5 (L2) / 73.4 (Tweedie).

**Preguntas abiertas al usuario:** ¿implementar ya exógenas rezagadas y un modelo
estadístico con exógenas, o dejarlo en el backlog? (pregunta hecha, sin respuesta aún).

**Pendiente / siguiente sesión:** Favorita (el más cercano a Colombia) con promos y
festivos; mejoras del modelo global (backlog P1); Walmart jerárquico; electricidad anomalías.

---

## 2026-12-01 · Sesión 1 (cierre) — Catálogo con exógenas (en curso) y traspaso a GPU
**Objetivo:** catálogo propio de modelos que usan exógenas (como statsforecast /
mlforecast / neuralforecast, pero solo los que aceptan exógenas).

**Decisiones del usuario:**
- Redes neuronales con **PyTorch como extra opcional** `[neural]`.
- Debe correr en **CPU o GPU**: el proyecto continúa en una laptop con **RTX 5090**
  (Blackwell → PyTorch con CUDA ≥ 12.8: `make setup-gpu`). `compute.device: auto`.
- Se detuvo la sesión a pedido del usuario; backlog completo en `docs/04_backlog.md`.

**Hecho:**
- `LocalEngine(exog=[...])` + `X_df`; modelos locales con `supports_exog`.
- Familia A (`core/models/exog_stats.py`): AutoARIMAX, ARIMAX, ETSX, MSTLX,
  CalendarRegression, CountGLM. ARIMAX con `lfilter` (16× más rápido, resultado idéntico).
- Familia B: `core/regressors.py` (16 regresores) y `core/ml_direct.py` (estrategia directa
  con exógenas históricas).
- Familia C: `core/neural/` con 7 arquitecturas (MLP, NBEATSx, NHITS, TiDE, LSTM, GRU,
  TSMixerx) y `core/device.py`. Solo prueba de humo (20 pasos).

**Estado al cerrar:** 39 tests verdes, ruff limpio. El catálogo NO está integrado aún
(registro, CLI `models`, tests por modelo, documento) → épica E1 del backlog.
La evaluación completa de las 7 redes se interrumpió (sin resultados) → hacerla en la GPU.

**Repo remoto:** `git@github.com:Julianquin/Forecaster.git` (privado), rama `main`.

**Siguiente sesión (máquina GPU):** épica E0 (setup, copiar `data/raw`, `make ingest`,
`make test`) → cerrar E1 → Favorita (E2).

---

## 2026-12-02 · Sesión 2 — Portal del cliente con datos reales (Favorita)
**Objetivo:** ver cómo sería lo que el cliente ve y hace.

**Decisiones del usuario:** usar Favorita (ventas reales), no sintéticos; LightGBM sigue como
base salvo que XGBoost mejore (no mejoró de forma significativa: 13.2 vs 13.4).
Se sigue en esta máquina; los datos ya están en Drive para la máquina con GPU.

**Hecho:**
- Prototipo del portal (6 pantallas) publicado como artifact privado:
  https://claude.ai/artifact/Ft4YMC1qwRT6H2WqSWygRr — fuente en `app/prototype/`,
  datos con `scripts/build_client_demo.py`. Ver `docs/08_experiencia_cliente.md`.
- `retail_alerts` (alertas sin ruido de quincena/promo + venta en cero), respaldo de modelo
  en el pipeline cuando una serie no tiene métrica, `ml_lags`/`ml_model`, `xgboost_tweedie`.
- EXP-005: rezago 364 + Tweedie bajan WAPE 15.5 → 13.4; validación honesta 9.1 vs 19.5.
- 41 tests verdes.

**Siguiente:** validar el portal con compradores reales (E6), cerrar catálogo E1, escalar
Favorita (E2).

---

## 2026-12-02 · Sesión 2 (cont.) — Portal multi-fuente
**Pedido del usuario:** probar el portal con otras fuentes de datos.

**Hecho:**
- Generador multi-fuente (`scripts/build_client_demo.py`): Favorita, M5 (por producto, con
  precios) y Walmart 2014 (semanal, USD); selector de fuente en el portal; textos derivados
  de los datos; simulador genérico (promoción / precio / descuentos); alertas agrupadas.
- Pipeline: `freq`, `season_length`, `exog`, `date_features`, `rolling_windows`, `ml_monotone`.
  Modelo global: restricciones monótonas. Alertas: `season_length`.
- EXP-006: precio por departamento no da elasticidad; por producto + monótono → −0.69.
- Artifact actualizado (misma URL, versión 2). 41 tests verdes.

**Siguiente:** validar el portal con compradores; elasticidad cruzada; E1.

---

## 2026-12-02 · Sesión 2 (cont.) — Pronósticos planos, XGBoost y bandas
**Pedido del usuario:** evitar pronósticos planos (Walmart tienda 43), evaluar XGBoost, mejorar
bandas; agregar al backlog lo propuesto; evaluar integrar el proyecto snowclaw.

**Decisiones del usuario:**
- **snowclaw: no integrar por ahora** (código con señales de ser de una empresa: esquemas
  corporativos y reglas de negocio de un cliente). No se copió nada; la copia de lectura se borró.
- XGBoost solo si mejora a LightGBM → no mejora de forma significativa, no se cambia.

**Hecho:**
- EXP-007 (`scripts/exp_model_strategy.py`): 7 estrategias × 3 fuentes × 2 periodos. La causa de
  los planos era elegir el mejor modelo por serie. Nuevo `selection="global"` por defecto:
  planos 11.8% → 0.9%, WAPE 15.9 → 15.6, cobertura 80% 75.8 → 78.9.
- Portal regenerado (artifact versión 3): validación honesta Favorita 8.7 vs 19.5, M5 30.5 vs
  36.3, Walmart 5.6 vs 6.1; cobertura 80% ≈ 80% en las tres.
- Backlog: guion de entrevista de 30 min; bandas adaptativas ACI/PID desde papers; XGBoost como
  ensamble en GPU.

**Siguiente:** bandas adaptativas (cambio de nivel de Favorita en agosto: cobertura 71%),
guion de entrevista, E1.

---

## 2026-12-03 · Sesión 3 — Precisión (features) + CI
**Pedido del usuario:** adelantar "precisión + CI" del backlog. **Nueva regla:** el usuario
hace sus propios commits y push; Claude deja los cambios y el mensaje de commit.

**Hecho:**
- Features opcionales del modelo global (volatilidad, días sin venta, momentum de precio) con
  tests de consistencia; EXP-008: ninguna mejora > 0.1 pp → no se adoptan por defecto.
- CI simulado en entorno limpio: OK con pandas 3.1; workflow con matriz pandas 2/3.
- Backlog depurado (Tweedie configurable y CI marcados).

**Pendiente del usuario:** commit + push; revisar la primera corrida en GitHub → Actions.

**Siguiente:** bandas adaptativas (Favorita agosto 71%), modelo global con más series,
salida comercial (reporte de piloto, guion de entrevista).

---

<!-- Plantilla
## AAAA-MM-DD · Sesión N — Título
**Objetivo:**
**Decisiones:**
**Hecho:**
**Resultados / números:**
**Pendiente / siguiente sesión:**
-->
