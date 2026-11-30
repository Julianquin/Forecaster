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

<!-- Plantilla
## AAAA-MM-DD · Sesión N — Título
**Objetivo:**
**Decisiones:**
**Hecho:**
**Resultados / números:**
**Pendiente / siguiente sesión:**
-->
