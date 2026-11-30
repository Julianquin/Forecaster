# Forecaster

Plataforma de **forecasting para retail en Colombia**: demanda, demanda intermitente,
precios, tráfico, what-if de precios, simulación de promociones, detección de anomalías,
pronóstico jerárquico y explicabilidad — con calendario colombiano (festivos con Ley
Emiliani, quincenas, primas) incorporado.

**Núcleo propio** (numpy · pandas · scipy · LightGBM). El ecosistema open-source de
[Nixtla](https://github.com/Nixtla) es la inspiración y un **motor opcional** de
referencia, no una dependencia.

## Inicio rápido

```bash
make setup          # crea .venv e instala (sin Nixtla)
make demo-data      # genera datos sintéticos en data/raw/
make test           # 36 tests
make forecast       # pipeline de demanda -> data/processed/forecast_<fecha>.parquet
make dashboard      # demo visual en http://localhost:8501
make api            # API REST en http://localhost:8000/docs
```

Con tus propios datos: formato largo `unique_id, ds, y` (+ columnas opcionales como
`price`, `promo`, `region`, `store`, `item`) en `data/raw/`, luego
`make validate DATA=data/raw/mis_datos.parquet`. Detalle en [docs/05_datos.md](docs/05_datos.md).

## Uso como librería

```python
from forecaster.engines import get_local_engine
from forecaster.usecases.demand import run_demand_pipeline

eng = get_local_engine(["AutoETS", "Theta", "CrostonSBA"])
fc = eng.forecast(df, h=28, level=[80, 95])          # intervalos conformales
cv = eng.cross_validation(df, h=28, n_windows=3)      # backtest

res = run_demand_pipeline(df, h=28, X_future=precios_y_promos_futuras)
res["leaderboard"], res["forecast"]                    # mejor modelo por serie
```

## Casos de uso

| Caso | Módulo |
|---|---|
| Demanda (auto-selección por serie) | `usecases/demand.py` |
| Demanda intermitente | `usecases/intermittent.py` |
| Precios | `usecases/prices.py` |
| Tráfico (horario) | `usecases/traffic.py` |
| What-if: efecto precio | `usecases/what_if.py` |
| Promociones con simulación acoplada | `usecases/promotions.py` |
| Anomalías: online, control, local vs global | `usecases/anomalies.py` |
| Timestamps irregulares | `usecases/irregular.py` |
| Pronósticos acotados | `usecases/bounded.py` |
| Jerárquico (BottomUp, TopDown, MinTrace) | `usecases/hierarchical.py` |
| SHAP · sensibilidad · señales · avanzadas | `explain/` |

Catálogo completo con modelos, métricas y estado: [docs/02_casos_de_uso.md](docs/02_casos_de_uso.md).

## Documentación

| Documento | Para qué |
|---|---|
| [CLAUDE.md](CLAUDE.md) | Contexto vivo del proyecto (reglas, mapa, estado) |
| [docs/00_vision_producto.md](docs/00_vision_producto.md) | Propuesta de valor y mercado |
| [docs/01_arquitectura.md](docs/01_arquitectura.md) | Componentes y decisiones técnicas |
| [docs/03_roadmap.md](docs/03_roadmap.md) · [docs/04_backlog.md](docs/04_backlog.md) | Plan y tareas |
| [docs/06_experimentos.md](docs/06_experimentos.md) | Resultados de benchmark y experimentos |
| [docs/bitacora.md](docs/bitacora.md) | Registro de sesiones de trabajo |
| [docs/adr/](docs/adr/) | Decisiones de arquitectura |

## Licencia y atribución

Código propio. Los algoritmos implementados son métodos publicados (referencias en cada
módulo). Nixtla (Apache-2.0) se usa solo como dependencia opcional, sin copiar su código.
