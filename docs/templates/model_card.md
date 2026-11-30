# Model card — <cliente / caso de uso / versión>

| Campo | Valor |
|---|---|
| Fecha | |
| Dataset(s) | (enlazar data card) |
| Caso de uso | |
| Motor / modelos | native · AutoETS, LightGBM global, … |
| Config | commit + `conf/...yaml` |
| Horizonte / frecuencia | |

## Evaluación (backtest)
| Modelo | WAPE | Bias | MASE | Cobertura 80 | Cobertura 95 | Victorias |
|---|---|---|---|---|---|---|

Baseline del cliente: …   Mejora: …

## Explicabilidad
Principales drivers (SHAP agrupado).

## Limitaciones conocidas
## Monitoreo y reentrenamiento
Frecuencia, umbral de degradación de WAPE que dispara reentrenamiento.
