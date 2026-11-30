"""API REST del servicio.  Ejecutar: `make api`  ->  http://localhost:8000/docs

MVP síncrono pensado para pilotos (cientos de series). Para producción: cola de jobs
(ver docs/03_roadmap.md, fase 3) y autenticación por cliente (tenant).
"""

from __future__ import annotations

import os
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from forecaster import __version__
from forecaster.data.validation import validate_long_df

app = FastAPI(
    title="Forecaster API",
    version=__version__,
    description="Forecasting retail para Colombia (núcleo propio)",
)


def auth(x_api_token: str = Header(default="")):
    expected = os.getenv("FORECASTER_API_TOKEN", "change-me")
    if x_api_token != expected:
        raise HTTPException(401, "Token inválido")


class Point(BaseModel):
    unique_id: str
    ds: str
    y: float | None = None
    extra: dict[str, float | str] = Field(default_factory=dict)


class ForecastRequest(BaseModel):
    data: list[Point]
    h: int = Field(28, ge=1, le=365)
    level: list[int] = [80, 95]
    freq: str = "D"
    models: list[str] = ["AutoETS", "Theta", "SeasonalNaive"]


class AnomalyRequest(BaseModel):
    data: list[Point]
    level: float = Field(99.9, gt=50, lt=100)
    direction: Literal["both", "up", "down"] = "both"


def _to_df(points: list[Point]) -> pd.DataFrame:
    df = pd.DataFrame([{"unique_id": p.unique_id, "ds": p.ds, "y": p.y, **p.extra} for p in points])
    df["ds"] = pd.to_datetime(df["ds"])
    return df


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/forecast", dependencies=[Depends(auth)])
def forecast(req: ForecastRequest):
    from forecaster.engines import get_local_engine

    df = _to_df(req.data)
    rep = validate_long_df(df, freq=req.freq)
    if not rep.ok:
        raise HTTPException(422, {"errors": rep.errors})
    try:
        eng = get_local_engine(req.models, freq=req.freq)
    except KeyError as e:
        raise HTTPException(422, str(e)) from e
    fc = eng.forecast(df[["unique_id", "ds", "y"]], h=req.h, level=req.level)
    fc["ds"] = fc["ds"].astype(str)
    return {"warnings": rep.warnings, "forecast": fc.round(3).to_dict(orient="records")}


@app.post("/anomalies", dependencies=[Depends(auth)])
def anomalies(req: AnomalyRequest):
    from forecaster.usecases.anomalies import AnomalyConfig, detect_local

    df = _to_df(req.data)
    res = detect_local(df, AnomalyConfig(level=req.level, direction=req.direction))
    res = res[res.anomaly].copy()
    res["ds"] = res["ds"].astype(str)
    return {
        "n_anomalies": len(res),
        "anomalies": res[["unique_id", "ds", "y", "expected", "lo", "hi"]]
        .round(3)
        .to_dict(orient="records"),
    }
