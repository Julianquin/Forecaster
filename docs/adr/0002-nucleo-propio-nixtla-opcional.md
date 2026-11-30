# ADR 0002 — Núcleo propio; Nixtla como motor opcional

- **Estado:** aceptada · 2026-12-01 · decidida por el usuario

## Contexto
El producto se inspira en las librerías open-source de Nixtla (statsforecast, mlforecast,
hierarchicalforecast, neuralforecast, coreforecast). El usuario pidió "tenerlo todo en mi
repo y no depender del repo de Nixtla". Opciones evaluadas:

| Opción | Pros | Contras |
|---|---|---|
| **Núcleo propio + Nixtla opcional** | control total; producto funciona sin Nixtla; benchmark contra referencia | hay que implementar y mantener los modelos |
| Vendorizar código Nixtla (Apache-2.0) | cero dependencias externas | ~100k líneas ajenas que mantener; coreforecast requiere compilar C++ |
| Reimplementar todo sin Nixtla | máximo control | meses de trabajo; sin referencia para validar |
| Usar Nixtla vía pip | lo más rápido | dependencia total de un tercero |

## Decisión
Núcleo propio en `src/forecaster/core` (numpy, pandas, scipy, scikit-learn, LightGBM).
Nixtla solo en `src/forecaster/engines/nixtla_adapter.py`, instalado con el extra
`[nixtla]`, para (1) benchmark y (2) modelos aún no implementados (AutoARIMA, MSTL, AutoCES).
El formato de salida replica el de Nixtla para que los motores sean intercambiables.

## Consecuencias
- (+) `pip install -e ".[app,explain,dev]"` no instala nada de Nixtla y todo funciona.
- (+) Paridad verificada (EXP-001): diferencia ≤ 0.3 pp de WAPE.
- (−) Modelos complejos (AutoARIMA, neuronales) deben implementarse o usarse vía el adaptador.
- Regla: ninguna importación de Nixtla fuera del adaptador (vigilar en code review).
