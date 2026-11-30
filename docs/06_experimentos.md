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
