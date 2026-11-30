# Roadmap

Fechas tentativas; se ajustan en cada revisión (anotar cambios en `bitacora.md`).

## Fase 1 — MVP técnico ✅ (completada 2026-12-01)
- Núcleo propio: modelos locales, global ML, intervalos, métricas, reconciliación.
- 12 casos de uso + 4 de explicabilidad sobre datos sintéticos colombianos.
- CLI, API REST, dashboard demo, tests, CI, Docker.
- Benchmark núcleo vs Nixtla: paridad de precisión.

## Fase 2 — Validación con datos reales (siguiente, ~4 semanas)
- Incorporar los datasets del usuario (`docs/05_datos.md`), EDA y data cards.
- Backtest por dataset: núcleo vs Nixtla vs baseline "método actual" (promedio móvil).
- Ajustar modelos donde pierdan: AutoARIMA propio, ETS multiplicativo, MSTL.
- Corregir limitaciones 🟡 (elasticidad atenuada, precisión de anomalías).
- Entregable: reporte de piloto replicable (plantilla de resultados para clientes).

## Fase 3 — Producto piloto (~6 semanas)
- Conectores de datos: CSV/Excel subido, base de datos (SQL), API de POS/ERP comunes.
- Jobs asíncronos (cola) para entrenar miles de series; almacenamiento de corridas.
- Multi-cliente (tenant) con autenticación real (JWT/OAuth), aislamiento de datos.
- Registro de experimentos (MLflow o CSV versionado) y model cards por cliente.
- Monitoreo: drift de datos, degradación del WAPE, reentrenamiento programado.

## Fase 4 — Comercial (paralelo a fase 3)
- 3–5 entrevistas de descubrimiento con retailers colombianos.
- 1–2 pilotos con datos reales; caso de éxito documentado.
- Definir precios y empaquetado (piloto / SaaS / servicios).

## Fase 5 — Escala
- Modelos neuronales propios (N-BEATS/NHITS ligeros) si los datos lo justifican.
- Optimización de inventario (stock de seguridad desde intervalos) y de precios.
- Despliegue cloud (región con baja latencia a Colombia) y on-premise.
