# ADR 0001 — Arquetipo "service": librería + CLI + API + dashboard

- **Estado:** aceptada · 2026-12-01

## Contexto
El objetivo es un producto/servicio vendible a empresas, no un análisis puntual. Se
necesita reproducibilidad (pilotos repetibles), una interfaz para demos comerciales y
una vía de integración con sistemas del cliente.

## Decisión
Paquete Python instalable (`src/forecaster`) con capas: datos → núcleo → casos de uso →
entrega (CLI Typer, API FastAPI, dashboard Streamlit). Configuración declarativa en
`conf/`. Tests, CI y Docker desde el día 1.

## Consecuencias
- (+) Un mismo código sirve para pilotos (CLI), demos (dashboard) y producción (API).
- (+) Los notebooks quedan para exploración; nada crítico vive en ellos.
- (−) Más estructura inicial que un proyecto de análisis.
- La API es síncrona (válida para pilotos); la fase 3 añade cola de jobs y multi-tenant.
