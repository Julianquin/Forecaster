# Registro de experimentos

Una entrada por experimento relevante. Formato: fecha · objetivo · datos · config ·
resultado · conclusión. Los resultados se reproducen con el comando indicado.

---

## EXP-001 · 2026-12-01 · Núcleo propio vs Nixtla (statsforecast 2.1.1)
- **Objetivo:** verificar que el núcleo propio no pierde precisión frente a la referencia.
- **Datos:** `retail_sintetico.parquet`, 42 series diarias.
- **Config:** h=28, 2 ventanas de backtest, modelos AutoETS, Theta, SeasonalNaive, CrostonSBA.
- **Comando:** `make benchmark`

| Modelo | WAPE núcleo | WAPE Nixtla | MAE núcleo | MAE Nixtla |
|---|---|---|---|---|
| AutoETS | 56.09 | 55.98 | 7.23 | 7.18 |
| Theta | 56.94 | 56.66 | 7.53 | 7.21 |
| CrostonSBA | 56.42 | 56.42 | 7.52 | 7.52 |
| SeasonalNaive | 69.38 | 69.38 | 9.57 | 9.57 |

Tiempo: núcleo 15.0 s · Nixtla 19.2 s (una sola corrida; Nixtla incluye arranque).
- **Conclusión:** paridad (diferencia ≤ 0.3 pp WAPE). Theta tiene la mayor brecha en MAE
  (7.53 vs 7.21): revisar la desestacionalización (Nixtla usa otra prueba/descomposición).
  El WAPE alto (~56%) se debe al ruido de las series sintéticas a nivel SKU-tienda-día.

## EXP-002 · 2026-12-01 · Casos de uso de punta a punta (sintético)
- **Comando:** script e2e de la sesión (ver tests de integración para versión reducida).
- **Resultados clave:**
  - Tráfico: LightGBM WAPE 6.8 vs SeasonalNaive 17.1 (tras agregar `is_open`; antes 49.1).
  - What-if: elasticidades estimadas vs reales — arroz −0.59/−0.6, aceite −0.98/−1.1,
    detergente −0.88/−1.2, café −0.79/−1.4, gaseosa −1.14/−1.8. PDP global −1.1.
    Antes del ADR 0004 (price_index con mediana fija) eran ≈ −0.1 a −0.3.
  - Promociones: canibalización detectada (−1.6% a −2.0% en otros ítems).
  - Jerárquico: los 5 métodos dan coherencia exacta; error base sin reconciliar = 188 u.
  - Anomalías local, nivel 99 → 99.99: alertas 153 → 31, precisión 0.08 → 0.16.
- **Conclusión:** el producto funciona de punta a punta. Limitaciones a trabajar:
  atenuación de elasticidad en ítems muy elásticos y precisión de anomalías (backlog P1).

## EXP-003 · 2026-12-01 · M4 (test oficial): núcleo propio vs Nixtla
- **Objetivo:** validar el núcleo estadístico en el benchmark estándar de la industria.
- **Datos:** M4 Hourly (414 series, completo), Weekly (359, completo), Daily (muestra 1.000 de 4.227, seed 0).
- **Config:** horizontes oficiales (H 48, W 13, D 14); MASE con estacionalidad H 24, D/W 1.
- **Comando:** `forecaster bench-m4 --group Hourly` (resultados CSV en `reports/benchmarks/`).

| Frecuencia | Modelo | sMAPE propio | sMAPE Nixtla | MASE propio | MASE Nixtla |
|---|---|---|---|---|---|
| Hourly | SeasonalNaive | 13.912 | 13.912 | 1.193 | 1.193 |
| Hourly | AutoETS | 17.364 | 17.192 | **1.549** | 1.606 |
| Hourly | Theta | 18.135 | 18.133 | 2.454 | 2.454 |
| Weekly | AutoETS | 9.041 | **8.706** | **2.356** | 2.548 |
| Weekly | Theta | **9.063** | 9.143 | 2.637 | 2.641 |
| Weekly | Naive | 9.161 | 9.161 | 2.777 | 2.777 |
| Daily | Theta | 3.080 | 3.080 | 3.348 | 3.348 |
| Daily | AutoETS | 3.147 | **3.092** | 3.386 | **3.353** |
| Daily | Naive | 3.070 | 3.070 | 3.361 | 3.361 |

Tiempo (s, 4 núcleos): Hourly 87.7 vs 172.9 · Weekly 29.4 vs 47.1 · Daily 85.8 vs 512.9.

- **Conclusiones:**
  - Paridad de precisión: Theta y baselines idénticos; AutoETS alterna (mejor MASE en H/W,
    peor sMAPE) por diferencias en el espacio de modelos (Nixtla incluye ETS multiplicativo).
  - Núcleo propio 2–6× más rápido en este hardware.
  - En Hourly, SeasonalNaive gana a todos: la estacionalidad diaria de 24 h domina y ETS
    aditivo con m=24 no la captura bien → prioridad para MSTL / doble estacionalidad.
  - En Daily nada le gana claramente a Naive (resultado conocido de M4 Daily).

## EXP-004 · 2026-12-01 · M5 holdout oficial, tienda CA_1
- **Objetivo:** primer benchmark retail real: modelos locales vs LightGBM global con exógenas.
- **Datos:** M5 tienda CA_1, 3.047 ítems con ≥112 días de historia, desde 2014-01-01.
  Test = últimos 28 días (2016-04-25 → 2016-05-22). 68% de ceros en M5.
- **Comando:** `forecaster bench-m5 --stores CA_1`

| Modelo | WAPE global | Sesgo | RMSSE medio |
|---|---|---|---|
| AutoETS | **72.20** | −4.9% | 0.770 |
| TSB | 74.40 | −2.7% | 0.779 |
| LightGBM L2 (precio, SNAP, eventos) | 74.50 | +2.3% | **0.768** |
| WindowAverage | 74.77 | −4.5% | 0.783 |
| CrostonSBA | 75.94 | −5.3% | 0.785 |
| SeasonalNaive | 86.79 | −5.5% | 1.003 |

Prueba adicional de LightGBM: Tweedie (p=1.1, sin escalado) WAPE 73.44 / sesgo −1.2%;
Tweedie sin exógenas 74.06 → las exógenas aportan ~0.6 pp.
Tiempo: locales 429 s (5 modelos × 3.047 series), LightGBM 63 s.

- **Conclusiones:**
  - En una sola tienda, AutoETS es el mejor en WAPE; LightGBM es el mejor en RMSSE.
  - Tweedie > L2 para demanda intermitente: debe ser opción de primera clase del global.
  - El LightGBM actual es básico frente a las soluciones ganadoras de M5 (más features,
    todas las tiendas, ensambles). Las tareas están en el backlog P1; no se iteró más en esta sesión.
  - Todos los modelos quedan con sesgo negativo (subpronóstico), salvo LightGBM L2:
    importante para retail porque subpronosticar causa quiebres de stock.

## EXP-005 · 2026-12-02 · Favorita (ventas reales): modelo base del portal
- **Datos:** Favorita, 6 tiendas × 12 familias (72 series), historia desde 2015-06.
  Hoy = 2017-07-30, h = 16 (31-jul → 15-ago). Exógenas: % de la familia en promoción,
  promos en la tienda, festivo nacional, quincena.
- **Comando:** `.venv/bin/python scripts/build_client_demo.py`

Modelo global solo (WAPE sobre las 2 semanas reales, 72 series):

| Variante | WAPE | Sesgo |
|---|---|---|
| LightGBM L2, rezagos 1/7/14/28 | 15.5 | +8.8% |
| + rezago 364 (mismo día del año anterior) | 14.2 | +8.7% |
| **+ rezago 364 + Tweedie (base elegida)** | **13.4** | +7.9% |
| XGBoost Tweedie (mismas features) | 13.2 | +7.9% |
| XGBoost L2 | 14.4 | +9.9% |

Pipeline completo (mejor modelo por serie): 2 semanas reales WAPE **13.9** vs 18.8 del
promedio de 4 semanas (método típico del cliente). Validación honesta en la quincena previa
(15–30 jul, mismo procedimiento): **9.1 vs 19.5**, sesgo −1.7%, cobertura del 80% = 78%.

- **Conclusiones:**
  - El rezago anual y Tweedie mejoran claramente al modelo global → nuevas opciones
    `ml_lags`/`ml_model` en `run_demand_pipeline`.
  - XGBoost no mejora de forma significativa a LightGBM (0.2 pp en una ventana) y es 4× más
    lento en CPU → **se mantiene LightGBM como base** (decisión del usuario: solo cambiar si
    mejora). Reevaluar XGBoost en GPU (RTX 5090) con más ventanas.
  - El backtest usado para elegir modelo es optimista (9.0 vs 21.8): reportar al cliente
    siempre una validación fuera de muestra.
  - Útiles escolares Quito Norte: 6.300 reales vs < 1.000 previstas (campaña con 98% de la
    familia en promo, sin precedente). Límite conocido: efectos de promoción fuera del rango
    histórico.

## EXP-006 · 2026-12-02 · Portal multi-fuente: M5 y Walmart 2014
- **Objetivo:** probar el portal y el pipeline con otras fuentes de ventas reales.
- **Comando:** `.venv/bin/python scripts/build_client_demo.py` (todas) o `... m5`.
- **Validación honesta** (periodo anterior a "hoy", mismo procedimiento sin ver esos días):

| Fuente | Nivel | Periodo validado | WAPE | Método actual | Sesgo | Cobertura 80% |
|---|---|---|---|---|---|---|
| Favorita | tienda × familia, diario | 15–30 jul 2017 | 9.1 | 19.5 | −1.7% | 78.0% |
| M5 (agregado) | tienda × departamento, diario | 28 mar–24 abr 2016 | 10.3 | 17.5 | +1.3% | 77.5% |
| M5 (usado) | tienda × producto, diario | 28 mar–24 abr 2016 | 31.5 | 36.3 | +3.6% | 78.3% |
| Walmart 2014 | tienda × depto, semanal USD | 13 jul–31 ago 2012 | 5.7 | 6.1 | +1.5% | 77.8% |

- **Hallazgos:**
  - **Precio a nivel departamento no sirve para elasticidad:** el precio promedio de cientos de
    productos casi no varía → curva plana y absurda (−30% de precio vendía menos). A nivel
    **producto** sí hay señal (precio ≠ mediana el 19% de los días).
  - **Restricción monótona** (`monotone={"price_index": -1}`, nuevo en `GlobalMLForecaster` y
    `run_demand_pipeline(ml_monotone=...)`): elasticidad mediana −0.22 → **−0.69** (rango −1.78 a
    −0.45, plausible para supermercado) sin perder precisión (WAPE 30.2 → 30.1 en prueba).
  - Walmart semanal en verano: el pronóstico casi no mejora al promedio de 4 semanas (5.7 vs 6.1):
    en periodos estables el valor está en los intervalos y en las temporadas, no en el punto.
  - Markdowns de Walmart: curva casi plana → efecto débil (consistente con la literatura de la
    competencia); el portal lo muestra con nota de baja confianza.
  - Alertas M5: varios departamentos de una tienda caen el mismo día (incidente de tienda) y un
    producto sin venta varios días seguidos (quiebre) → el portal las agrupa (16 → 12 tarjetas).

## EXP-007 · 2026-12-02 · Estrategia de modelo: pronósticos planos, XGBoost y bandas
- **Pregunta del usuario:** hay pronósticos planos (p.ej. Walmart tienda 43, tipo C); ¿se evitan
  con otro modelo? ¿XGBoost?
- **Diagnóstico:** los planos vienen de elegir "el mejor modelo por serie" en backtest: gana un
  modelo constante (WindowAverage, Theta, ETS sin estacionalidad, Croston) en 19/72 series de
  Walmart y 12/72 de M5. En series estables el número acierta, pero se pierde el patrón dentro
  del mes y el comprador no confía en una línea recta.
- **Diseño:** 7 estrategias × 3 fuentes × 2 periodos fuera de muestra (anterior a "hoy" y el
  horizonte real). Bandas conformales a partir del backtest de cada estrategia.
  Comando: `.venv/bin/python scripts/exp_model_strategy.py` → `reports/benchmarks/exp007_estrategias.csv`.

Promedio de las 6 corridas:

| Estrategia | WAPE | Sesgo | Cobertura 80 | Cobertura 95 | Ancho 80 | Planos |
|---|---|---|---|---|---|---|
| S1 mejor por serie (anterior) | 15.9 | +1.8 | 75.8 | 89.3 | 46.0 | 11.8% |
| **S2 LightGBM global (elegida)** | 15.6 | +2.4 | **78.9** | 90.6 | 47.6 | **0.9%** |
| S3 XGBoost global | 15.5 | +1.5 | 78.0 | 90.3 | 48.5 | 3.0% |
| S4 LightGBM + XGBoost | 15.5 | +1.9 | 78.1 | 90.4 | 47.5 | 2.3% |
| S5 LightGBM + mejor local | 15.7 | +2.4 | 77.8 | 90.4 | 46.8 | 9.5% |
| S6 LightGBM + XGBoost + AutoETS | 15.4 | +2.3 | 78.4 | 90.5 | 47.3 | 9.0% |
| S7 mejor global/ensamble por serie | 15.5 | +2.0 | 77.3 | 89.6 | 45.7 | 4.9% |

- **Decisión:** `run_demand_pipeline(selection="global")` por defecto (LightGBM para todas las
  series; local solo si el global no tiene pronóstico). "best" queda como opción.
- **XGBoost:** 0.1 pp mejor que LightGBM (dentro del ruido) y 4× más lento en CPU → no se cambia
  (regla del usuario). Reevaluar como ensamble S4 en GPU.
- **Bandas:** bien calibradas en promedio con S2 (78.9% / 90.6%), pero Favorita en el horizonte
  real queda en ~71% para TODAS las estrategias (cambio de nivel en agosto, sesgo +8%): no es un
  problema de modelo sino de adaptación → bandas conformales adaptativas (backlog E3).
- "Planos" se mide como CV del pronóstico < 2%; en series muy estables (Walmart) es un umbral
  estricto.

## EXP-008 · 2026-12-03 · Nuevas features del modelo global
- **Features (opcionales en `GlobalMLForecaster`):** `rolling_stds` (volatilidad reciente),
  `days_since_sale` (periodos desde la última venta, topado en `memory`) y
  `add_price_momentum` (cambio de precio vs hace 7 periodos, sobre el plan de precios).
  Sin fuga: usan ventas hasta t-1; tests de consistencia entrenamiento = predicción
  (`tests/unit/test_ml_features.py`; se detectó y corrigió un desfase de 1 en días sin venta).
- **Protocolo:** EXP-007 (3 fuentes × 2 periodos fuera de muestra), solo modelo global.
  Comando: `.venv/bin/python scripts/exp_features.py` → `reports/benchmarks/exp008_features.csv`.

| Variante | Favorita ant. | Favorita hor. | M5 ant. | M5 hor. | Walmart ant. | Walmart hor. | Δ medio | Mejora en |
|---|---|---|---|---|---|---|---|---|
| base | 8.66 | 13.38 | 30.46 | 30.07 | 5.59 | 5.31 | — | — |
| +volatilidad | 8.77 | 13.01 | 30.16 | 30.35 | 5.36 | 5.24 | −0.10 | 4/6 |
| +días sin venta | 8.71 | 13.81 | 30.50 | 30.10 | 5.65 | 5.59 | +0.15 | 0/6 |
| +ambas | 8.79 | 13.65 | 30.15 | 30.18 | 5.49 | 5.28 | +0.01 | 3/6 |
| +momentum precio | — | — | 30.80 | 30.02 | — | — | +0.14 | 1/2 |

- **Decisión:** no se cambia la configuración por defecto (mejoras ≤ 0.1 pp, dentro del ruido;
  misma regla que XGBoost). Las features quedan como opciones para clientes con quiebres
  frecuentes o cambios de precio más fuertes que los de estos datasets.

## CI · 2026-12-03 · Simulación de GitHub Actions
- Clon limpio + entorno nuevo con solo las dependencias declaradas: ruff OK, tests OK
  (3 saltados: cargadores sin datos). Una instalación nueva trae **pandas 3.1** (desarrollo
  local: 2.3) → workflow con matriz `pandas<3` / `pandas>=3`, caché de pip y cancelación de
  corridas viejas. Corregido un aviso de pandas 4 (`.all(1)` → `.all(axis=1)`).
