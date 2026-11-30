"""Caso de uso: Forecasting Intermittent Demand.

Clasificación Syntetos-Boylan (2005) por ADI (intervalo medio entre demandas) y CV²
(variabilidad del tamaño de la demanda):

              CV² < 0.49     CV² >= 0.49
  ADI < 1.32  smooth         erratic
  ADI >= 1.32 intermittent   lumpy

smooth/erratic -> modelos continuos (ETS, Theta, ML); intermittent/lumpy -> Croston/TSB/ADIDA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.core.metrics import evaluate, leaderboard
from forecaster.engines import get_local_engine

ADI_CUT, CV2_CUT = 1.32, 0.49
INTERMITTENT_MODELS = ["CrostonClassic", "CrostonSBA", "CrostonOptimized", "TSB", "ADIDA", "IMAPA"]


def classify_demand(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for uid, g in df.groupby("unique_id"):
        y = g["y"].to_numpy(dtype=float)
        nz = np.flatnonzero(y > 0)
        if len(nz) < 2:
            rows.append((uid, np.inf, np.nan, 1 - len(nz) / max(len(y), 1), "sin_demanda"))
            continue
        adi = len(y) / len(nz)
        sizes = y[nz]
        cv2 = (sizes.std() / sizes.mean()) ** 2
        if adi < ADI_CUT:
            cls = "smooth" if cv2 < CV2_CUT else "erratic"
        else:
            cls = "intermittent" if cv2 < CV2_CUT else "lumpy"
        rows.append((uid, adi, cv2, 1 - len(nz) / len(y), cls))
    return pd.DataFrame(rows, columns=["unique_id", "adi", "cv2", "zero_share", "demand_class"])


def forecast_intermittent(
    df: pd.DataFrame,
    h: int = 28,
    level=(80, 95),
    n_windows: int = 3,
    engine: str = "native",
    models=INTERMITTENT_MODELS,
) -> dict:
    """Backtest de modelos intermitentes + pronóstico (dict: cv, leaderboard, forecast)."""
    eng = get_local_engine(list(models), engine=engine)
    cv = eng.cross_validation(df[["unique_id", "ds", "y"]], h=h, n_windows=n_windows, step_size=h)
    ev = evaluate(cv, metrics=("mae", "rmse", "wape", "bias"), train_df=df)
    fc = eng.forecast(df[["unique_id", "ds", "y"]], h=h, level=list(level))
    return {"cv": cv, "evaluation": ev, "leaderboard": leaderboard(ev, "mae"), "forecast": fc}
