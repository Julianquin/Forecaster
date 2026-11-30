"""Caso de uso: Irregular Timestamps.

Pedidos B2B, ventas en días hábiles, sensores que reportan cuando quieren. Tres estrategias:

- "integer": re-indexa cada serie como 0,1,2,... (freq=1). Pronostica "los próximos h
  eventos"; útil cuando el intervalo no importa (p.ej. próximos pedidos de un cliente).
- "regularize": lleva a una grilla regular (freq) rellenando con `fill` (0 para ventas,
  'ffill' para niveles/precios, 'interpolate' para medidas continuas).
- "aggregate": agrega a una frecuencia más gruesa (p.ej. semanal) donde ya es regular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.engines import get_local_engine


def irregularity_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for uid, g in df.sort_values("ds").groupby("unique_id"):
        gaps = g["ds"].diff().dropna().dt.total_seconds() / 86400
        rows.append(
            {
                "unique_id": uid,
                "n_obs": len(g),
                "gap_median_days": gaps.median(),
                "gap_max_days": gaps.max(),
                "gap_cv": gaps.std() / gaps.mean() if len(gaps) else np.nan,
                "inferred_freq": pd.infer_freq(g["ds"]) if len(g) > 2 else None,
            }
        )
    return pd.DataFrame(rows)


def to_integer_index(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.sort_values(["unique_id", "ds"]).copy()
    mapping = out[["unique_id", "ds"]].copy()
    out["ds"] = out.groupby("unique_id").cumcount()
    mapping["idx"] = out["ds"].to_numpy()
    return out, mapping


def regularize(df: pd.DataFrame, freq: str = "D", fill="zero") -> pd.DataFrame:
    out = []
    for uid, g in df.groupby("unique_id"):
        idx = pd.date_range(g.ds.min(), g.ds.max(), freq=freq)
        s = g.set_index("ds")["y"].groupby(level=0).sum().reindex(idx)
        if fill == "zero":
            s = s.fillna(0)
        elif fill == "ffill":
            s = s.ffill()
        elif fill == "interpolate":
            s = s.interpolate(method="time")
        out.append(pd.DataFrame({"unique_id": uid, "ds": idx, "y": s.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def aggregate_freq(df: pd.DataFrame, freq: str = "W-SUN") -> pd.DataFrame:
    return df.set_index("ds").groupby("unique_id")["y"].resample(freq).sum().reset_index()


def forecast_irregular(
    df: pd.DataFrame,
    h: int,
    strategy: str = "integer",
    models=("AutoETS", "Theta", "Naive"),
    level=(80, 95),
    freq: str = "D",
    season_length: int = 1,
    engine: str = "native",
) -> dict:
    if strategy == "integer":
        data, mapping = to_integer_index(df[["unique_id", "ds", "y"]])
        eng = get_local_engine(list(models), freq=1, season_length=season_length, engine=engine)
    elif strategy == "regularize":
        data, mapping = regularize(df, freq=freq), None
        eng = get_local_engine(list(models), freq=freq, season_length=season_length, engine=engine)
    elif strategy == "aggregate":
        data, mapping = aggregate_freq(df, freq=freq), None
        eng = get_local_engine(list(models), freq=freq, season_length=season_length, engine=engine)
    else:
        raise ValueError(strategy)
    fc = eng.forecast(data, h=h, level=list(level), intervals="residual")
    return {"data": data, "mapping": mapping, "forecast": fc, "report": irregularity_report(df)}
