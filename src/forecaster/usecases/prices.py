"""Caso de uso: Forecasting Prices.

Precios de proveedores / commodities (arroz, aceite, café) o precio de góndola de la
competencia. Características: positivos, tendencia multiplicativa (inflación), choques.
Se modela log(precio) -> errores relativos, pronóstico siempre > 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.core.metrics import evaluate, leaderboard
from forecaster.core.transforms import BoxCox
from forecaster.engines import get_local_engine

PRICE_MODELS = ["Naive", "RandomWalkWithDrift", "AutoETS", "Theta"]


def forecast_prices(
    df: pd.DataFrame,
    h: int = 28,
    level=(80, 95),
    n_windows: int = 3,
    freq="D",
    season_length: int = 7,
    engine: str = "native",
) -> dict:
    """df: unique_id, ds, y (precio). Modela en escala log y revierte."""
    log = BoxCox(lmbda=0)
    base = log.apply(df[["unique_id", "ds", "y"]])
    eng = get_local_engine(
        PRICE_MODELS, freq=freq, season_length=season_length, engine=engine, nonnegative=False
    )
    cv = log.invert(eng.cross_validation(base, h=h, n_windows=n_windows, step_size=h))
    fc = log.invert(eng.forecast(base, h=h, level=list(level)))
    ev = evaluate(cv, metrics=("mae", "smape", "wape", "bias"), train_df=df)
    return {"cv": cv, "evaluation": ev, "leaderboard": leaderboard(ev, "smape"), "forecast": fc}


def price_series_from_retail(df: pd.DataFrame, item: str | None = None) -> pd.DataFrame:
    """Precio promedio diario por ítem (sin descuentos promo) a partir del dataset retail."""
    d = df[df["promo"] == 0] if "promo" in df.columns else df
    if item:
        d = d[d["item"] == item]
    out = d.groupby(["item", "ds"], as_index=False)["price"].mean()
    out = out.rename(columns={"item": "unique_id", "price": "y"})
    # rellenar días de promo con el último precio regular
    full = []
    for uid, g in out.groupby("unique_id"):
        idx = pd.date_range(g.ds.min(), g.ds.max(), freq="D")
        g = g.set_index("ds").reindex(idx).ffill().rename_axis("ds").reset_index()
        g["unique_id"] = uid
        full.append(g)
    res = pd.concat(full, ignore_index=True)
    res["y"] = res["y"].astype(float)
    assert np.isfinite(res["y"]).all()
    return res[["unique_id", "ds", "y"]]
