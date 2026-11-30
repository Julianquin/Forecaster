# Catálogo de casos de uso

Estado: ✅ implementado y probado en sintéticos · 🟡 implementado con limitación conocida ·
⬜ pendiente. **Ningún caso está validado aún con datos reales.**

Resultados de referencia: datos sintéticos (`make demo-data`), sesión 2026-12-01.

## Forecasting

| # | Caso | Módulo / función | Modelos | Métrica | Estado | Resultado sintético |
|---|---|---|---|---|---|---|
| 1 | **Demanda** (auto-selección por serie) | `demand.run_demand_pipeline` | AutoETS, Theta, SeasonalNaive, WindowAverage, Croston*, LightGBM global | WAPE, bias | ✅ | AutoETS gana en series continuas (WAPE ~20%) |
| 2 | **Demanda intermitente** | `intermittent.forecast_intermittent`, `classify_demand` | Croston, SBA, CrostonOpt, TSB, ADIDA, IMAPA | MAE | ✅ | TSB/SBA mejores (MAE ~0.55 u/día) |
| 3 | **Precios** | `prices.forecast_prices` | Naive, RW+drift, AutoETS, Theta (escala log) | sMAPE | ✅ | sMAPE ~1.7% |
| 4 | **Tráfico** (horario) | `traffic.forecast_traffic` | LightGBM global (hora, día, `is_open`), SeasonalNaive 168h | WAPE | ✅ | LightGBM 6.8% vs SeasonalNaive 17.1% |
| 5 | **Timestamps irregulares** | `irregular.forecast_irregular` | estrategias integer / regularize / aggregate | — | ✅ | — |
| 6 | **Pronósticos acotados** | `bounded.forecast_bounded` | ScaledLogit [a,b], Log1p ≥0 | — | ✅ | pronóstico e intervalos dentro de [0,100] |
| 7 | **Jerárquico** | `hierarchical.forecast_hierarchical` | BottomUp, TopDown, MinTrace (ols, wls_struct, mint_shrink) | WAPE por nivel | ✅ | 100% coherente; error base sin reconciliar = 188 u |

## Decisiones de negocio

| # | Caso | Módulo | Cómo | Estado | Resultado sintético |
|---|---|---|---|---|---|
| 8 | **What-if: efecto precio** | `what_if.WhatIfSimulator` | LightGBM global con `price_index`; escenarios ±x% | 🟡 | Signo y orden correctos; elasticidad atenuada en ítems muy elásticos (gaseosa −1.14 vs −1.8 real; arroz −0.59 vs −0.6) |
| 9 | **Promociones con simulación acoplada** | `promotions.simulate_plans` | plan completo simulado de una vez; acople temporal (recursivo) y entre ítems (`store_promo_share`) | ✅ | detecta canibalización (−1.6% / −2.0% en otros ítems) y margen negativo de promos profundas |

## Anomalías

| # | Caso | Módulo | Estado | Resultado sintético |
|---|---|---|---|---|
| 10 | **Online (tiempo real)** | `anomalies.OnlineDetector`, `run_online` | ✅ | precisión 0.75 / recall 0.6 (arroz, 1 serie) |
| 11 | **Control del proceso** | `AnomalyConfig` (nivel, dirección, persistencia), `tune_level` | ✅ | nivel 99 → 153 alertas; 99.99 → 31 alertas |
| 12 | **Local vs global** | `detect_local` vs `detect_global` | 🟡 | precisión baja (0.1–0.2): el modelo local no conoce promos/quincenas → picos legítimos marcados. Ver backlog |

## Understanding forecasts (explicabilidad)

| Capacidad | Módulo | Estado | Nota |
|---|---|---|---|
| **Explain a forecast with SHAP** | `explain/shap_explain.py` | ✅ | TreeSHAP nativo de LightGBM (`pred_contrib`), suma exacta al pronóstico (test) |
| **Test forecast sensitivity** | `explain/sensitivity.py` | ✅ | por driver (quincena +30%, promo +12%, festivo −16%) y estabilidad ante ruido |
| **Find predictive signals in history** | `explain/signals.py` | ✅ | correlación rezagada desestacionalizada + ganancia en backtest |
| **Advanced explanations** | `explain/advanced.py` | ✅ | PDP (elasticidad global −1.1), SHAP por grupos de factores y por segmento |

## Cómo agregar un caso de uso
1. Módulo en `src/forecaster/usecases/` con una función `df -> dict` de resultados.
2. Override de config en `conf/use_cases/<caso>.yaml` si aplica.
3. Test de integración en `tests/integration/test_usecases.py`.
4. Fila en este catálogo + entrada en `06_experimentos.md` con su resultado.
