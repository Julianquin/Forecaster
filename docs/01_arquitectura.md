# Arquitectura

## Capas

```mermaid
flowchart TB
  subgraph Entrega
    CLI[CLI · forecaster]:::e
    API[API REST · FastAPI]:::e
    DASH[Dashboard · Streamlit]:::e
  end
  subgraph Producto
    UC[usecases/ · 10 casos]:::p
    EX[explain/ · SHAP, sensibilidad, señales]:::p
  end
  subgraph Motores
    ENG[engines/get_local_engine]:::m
    NAT[core · núcleo propio]:::m
    NIX[nixtla_adapter · OPCIONAL]:::o
  end
  subgraph Datos
    DATA[data/ · io, validación, calendario CO, features, sintéticos]:::d
  end
  CLI --> UC
  API --> UC
  DASH --> UC
  DASH --> EX
  UC --> ENG
  UC --> NAT
  EX --> NAT
  ENG --> NAT
  ENG -.-> NIX
  UC --> DATA
```

## Núcleo propio (`src/forecaster/core`)

| Componente | Contenido | Referencia |
|---|---|---|
| `models/baselines.py` | Naive, SeasonalNaive, HistoricAverage, WindowAverage, RW+drift | — |
| `models/smoothing.py` | SES, ETS aditivo (N/A/Ad × N/A), AutoETS por AICc, Theta | Hyndman et al. 2008; Assimakopoulos 2000 |
| `models/intermittent.py` | Croston, SBA, Croston optimizado, TSB, ADIDA, IMAPA | Croston 1972; Syntetos-Boylan 2005; Teunter 2011 |
| `engine.py` | `LocalEngine`: un modelo por serie, paralelo (joblib), forecast/CV/fitted | API compatible con StatsForecast |
| `ml.py` | `GlobalMLForecaster`: un regresor (LightGBM) para todas las series, rezagos, ventanas, calendario, exógenas, estáticas, escalado por serie, predicción recursiva | API tipo MLForecast |
| `intervals.py` | intervalos residuales (normales) y conformales (backtest) | split conformal |
| `metrics.py` | MAE, RMSE, sMAPE, WAPE, bias, MASE, cobertura, leaderboard | — |
| `reconciliation.py` | `aggregate` (matriz S), BottomUp, TopDown, MinTrace (ols, wls_struct, wls_var, mint_shrink) | Wickramasuriya 2019 |
| `transforms.py` | Log1p, ScaledLogit (acotado), BoxCox | — |
| `_jit.py` | usa numba si está instalado (extra `[fast]`), si no Python puro | — |

### Contrato de modelos locales
```python
m = Modelo(...).clone(); m.fit(y)  # y: np.ndarray 1D
m.fitted_                          # pronóstico in-sample 1 paso
m.predict(h)                       # np.ndarray (h,)
```
Agregar un modelo = una clase + registrarla en `core/models/__init__.py::REGISTRY`.

### Formato de salida (idéntico a Nixtla, motores intercambiables)
`unique_id, ds, [cutoff, y], <alias>, <alias>-lo-95, <alias>-lo-80, <alias>-hi-80, <alias>-hi-95`

## Motores
`engines.get_local_engine(names, engine="native"|"nixtla")`. El motor Nixtla solo se
importa bajo demanda; si no está instalado, `native` funciona igual. Usos del motor
Nixtla: benchmark (`make benchmark`) y acceso a AutoARIMA/MSTL/AutoCES mientras no existan
en el núcleo.

## Decisiones clave (ADRs)
- [0001](adr/0001-arquetipo-service.md) Arquetipo *service*: librería + CLI + API + dashboard.
- [0002](adr/0002-nucleo-propio-nixtla-opcional.md) Núcleo propio, Nixtla opcional.
- [0003](adr/0003-intervalos-conformales.md) Intervalos conformales por defecto.
- [0004](adr/0004-price-index-precio-regular.md) `price_index` sobre precio regular reciente.

## Rendimiento actual (42 series diarias × ~1000 días, laptop WSL)
- Backtest 4 modelos × 2 ventanas: ~15 s (núcleo) vs ~19 s (Nixtla).
- Cuello de botella: bucles ETS en Python puro. Opciones: extra `[fast]` (numba),
  limitar `max_history`, paralelismo ya activo. Ver backlog.
