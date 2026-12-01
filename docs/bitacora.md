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

<!-- Plantilla
## AAAA-MM-DD · Sesión N — Título
**Objetivo:**
**Decisiones:**
**Hecho:**
**Resultados / números:**
**Pendiente / siguiente sesión:**
-->
