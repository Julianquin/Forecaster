"""Caso de uso: Bounded Forecasts.

Ejemplos: % de disponibilidad en góndola (0-100), tasa de conversión (0-1), ventas >= 0.
Se transforma la serie, se pronostica en el espacio libre y se invierte, de modo que
pronóstico e intervalos respetan los límites.
"""

from __future__ import annotations

import pandas as pd

from forecaster.core.transforms import Log1p, ScaledLogit
from forecaster.engines import get_local_engine


def forecast_bounded(
    df: pd.DataFrame,
    h: int,
    lower: float | None = 0.0,
    upper: float | None = None,
    models=("AutoETS", "Theta"),
    level=(80, 95),
    freq="D",
    season_length: int = 7,
    engine: str = "native",
) -> pd.DataFrame:
    if lower is not None and upper is not None:
        tf = ScaledLogit(lower, upper)
    elif lower == 0 and upper is None:
        tf = Log1p()
    else:
        raise ValueError("Soportado: [lower, upper] o solo lower=0")
    eng = get_local_engine(
        list(models), freq=freq, season_length=season_length, engine=engine, nonnegative=False
    )
    fc = eng.forecast(tf.apply(df[["unique_id", "ds", "y"]]), h=h, level=list(level))
    return tf.invert(fc)
