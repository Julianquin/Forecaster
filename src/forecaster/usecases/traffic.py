"""Caso de uso: Forecasting Traffic (visitantes / transacciones por hora por tienda).

Sirve para programar turnos de personal y cajas. Retos: doble estacionalidad (hora del
día y día de la semana) y horario de apertura. Las horas cerradas se completan con 0 para
tener una grilla horaria regular (tráfico real = 0 cuando la tienda está cerrada).
"""

from __future__ import annotations

import pandas as pd

from forecaster.core import GlobalMLForecaster
from forecaster.core.metrics import evaluate, leaderboard
from forecaster.data.calendar import add_calendar_features
from forecaster.engines import get_local_engine


def regularize_hourly(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for uid, g in df.groupby("unique_id"):
        idx = pd.date_range(
            g.ds.min().normalize(), g.ds.max().normalize() + pd.Timedelta(hours=23), freq="h"
        )
        g = g.set_index("ds")[["y"]].reindex(idx, fill_value=0.0).rename_axis("ds").reset_index()
        g["unique_id"] = uid
        out.append(g)
    return pd.concat(out, ignore_index=True)[["unique_id", "ds", "y"]]


def _hourly_calendar(ds: pd.Series) -> pd.DataFrame:
    cal = add_calendar_features(pd.DataFrame({"ds": ds.dt.normalize().unique()}))
    return (
        pd.DataFrame({"ds": ds})
        .assign(day=ds.dt.normalize())
        .merge(cal.rename(columns={"ds": "day"}), on="day", how="left")
        .drop(columns="day")
    )


def opening_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Horario aprendido de la historia: (unique_id, dayofweek, hour) con tráfico > 0."""
    d = df.assign(dow=df.ds.dt.dayofweek, hour=df.ds.dt.hour)
    g = d.groupby(["unique_id", "dow", "hour"])["y"].mean().reset_index()
    g["is_open"] = (g["y"] > 0).astype(int)
    return g.drop(columns="y")


def add_is_open(df: pd.DataFrame, hours: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(dow=df.ds.dt.dayofweek, hour=df.ds.dt.hour)
    d = d.merge(hours, on=["unique_id", "dow", "hour"], how="left")
    d["is_open"] = d["is_open"].fillna(0).astype(int)
    return d.drop(columns=["dow", "hour"])


def forecast_traffic(
    df: pd.DataFrame, h: int = 24 * 7, level=(80, 95), n_windows: int = 2, engine: str = "native"
) -> dict:
    hourly = regularize_hourly(df)
    # is_open evita que el ruido de la predicción recursiva en horas cerradas "abra" la tienda
    exog = ["is_open", "festivo", "quincena"]
    hours = opening_hours(hourly)
    hourly = add_is_open(hourly, hours)
    hourly = hourly.merge(_hourly_calendar(hourly["ds"]).drop_duplicates("ds"), on="ds")
    ml = GlobalMLForecaster(
        freq="h",
        lags=[24, 48, 168],
        rolling_windows=[24, 168],
        date_features=("hour", "dayofweek"),
        exog=exog,
        scaling="mean",
        alias="LightGBM",
    )
    last = hourly.groupby("unique_id")["ds"].max()
    fut = pd.concat(
        [
            pd.DataFrame({"unique_id": u, "ds": pd.date_range(t, periods=h + 1, freq="h")[1:]})
            for u, t in last.items()
        ]
    )
    fut = add_is_open(fut, hours)
    fut = fut.merge(_hourly_calendar(fut["ds"]).drop_duplicates("ds"), on="ds")
    cv = ml.cross_validation(hourly, h=h, n_windows=n_windows, step_size=h)
    cv = cv.merge(hourly[["unique_id", "ds", "is_open"]], on=["unique_id", "ds"])
    cv.loc[cv.is_open == 0, "LightGBM"] = 0.0
    cv = cv.drop(columns="is_open")
    local = get_local_engine(["SeasonalNaive"], freq="h", season_length=168, engine=engine)
    cv_l = local.cross_validation(
        hourly[["unique_id", "ds", "y"]], h=h, n_windows=n_windows, step_size=h
    )
    cv = cv.merge(cv_l[["unique_id", "ds", "SeasonalNaive"]], on=["unique_id", "ds"])
    fc = ml.forecast(hourly, h=h, X_df=fut[["unique_id", "ds"] + exog], level=list(level))
    closed = (
        fc[["unique_id", "ds"]]
        .merge(fut[["unique_id", "ds", "is_open"]], on=["unique_id", "ds"])["is_open"]
        .to_numpy()
        == 0
    )
    fc.loc[closed, [c for c in fc.columns if c not in ("unique_id", "ds")]] = 0.0
    ev = evaluate(cv, metrics=("mae", "rmse", "wape"), train_df=hourly, season_length=168)
    return {"cv": cv, "evaluation": ev, "leaderboard": leaderboard(ev), "forecast": fc, "model": ml}
