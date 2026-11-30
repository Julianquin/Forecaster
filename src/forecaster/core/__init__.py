"""Núcleo propio de forecasting (sin dependencias de Nixtla).

Componentes:
- models/        modelos locales: baselines, ETS/AutoETS, Theta, intermitentes
- engine.py      LocalEngine: orquesta modelos por serie (forecast, CV, fitted)
- ml.py          GlobalMLForecaster: modelo global con exógenas (LightGBM por defecto)
- intervals.py   intervalos residuales y conformales
- metrics.py     métricas y leaderboard
- reconciliation.py  jerarquías: aggregate + BottomUp/TopDown/MinTrace
- transforms.py  transformaciones para pronósticos acotados
"""

from forecaster.core.engine import LocalEngine
from forecaster.core.ml import GlobalMLForecaster

__all__ = ["LocalEngine", "GlobalMLForecaster"]
