"""Intervalos de predicción agnósticos al modelo.

- residual: normal sobre residuos in-sample, ancho creciendo con sqrt(h). Rápido, asume
  errores ~ normales e independientes (suele subestimar).
- conformal: cuantiles de |error| obtenidos en ventanas de backtest, por serie, modelo y
  paso del horizonte (split conformal). No asume distribución; es el método recomendado.
  Con pocas ventanas se suaviza combinando pasos vecinos (`smooth`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from forecaster.core.utils import model_columns


def residual_intervals(point: np.ndarray, residuals: np.ndarray, levels: list[int]) -> dict:
    out = {}
    sigma = np.nanstd(residuals) if np.isfinite(residuals).sum() > 1 else 0.0
    steps = np.sqrt(np.arange(1, len(point) + 1))
    for lv in levels:
        z = norm.ppf(0.5 + lv / 200)
        out[lv] = (point - z * sigma * steps, point + z * sigma * steps)
    return out


def conformal_scores(
    cv_df: pd.DataFrame, h: int, levels: list[int], smooth: int = 7
) -> pd.DataFrame:
    """cross_validation -> cuantiles de |error| por (unique_id, step, modelo, nivel).

    Devuelve df largo: unique_id, step, model, level, q.
    """
    models = model_columns(cv_df)
    df = cv_df.copy()
    df["step"] = df.groupby(["unique_id", "cutoff"]).cumcount() + 1
    rows = []
    for uid, g in df.groupby("unique_id"):
        for mdl in models:
            err = np.abs(g["y"].to_numpy() - g[mdl].to_numpy())
            steps = g["step"].to_numpy()
            for s in range(1, h + 1):
                mask = np.abs(steps - s) <= smooth // 2 if smooth > 1 else steps == s
                e = err[mask]
                e = e[np.isfinite(e)]
                for lv in levels:
                    q = np.quantile(e, lv / 100, method="higher") if len(e) else np.nan
                    rows.append((uid, s, mdl, lv, q))
    return pd.DataFrame(rows, columns=["unique_id", "step", "model", "level", "q"])


def apply_conformal(fcst_df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    out = fcst_df.copy()
    out["step"] = out.groupby("unique_id").cumcount() + 1
    for (mdl, lv), sc in scores.groupby(["model", "level"]):
        if mdl not in out.columns:
            continue
        q = (
            out[["unique_id", "step"]]
            .merge(sc[["unique_id", "step", "q"]], on=["unique_id", "step"], how="left")["q"]
            .to_numpy()
        )
        out[f"{mdl}-lo-{lv}"] = out[mdl].to_numpy() - q
        out[f"{mdl}-hi-{lv}"] = out[mdl].to_numpy() + q
    return order_columns(out.drop(columns="step"))


def order_columns(df: pd.DataFrame) -> pd.DataFrame:
    """unique_id, ds, [cutoff, y], y por cada modelo: punto, lo-*, hi-*."""
    head = [c for c in ("unique_id", "ds", "cutoff", "y") if c in df.columns]
    cols = list(head)
    for mdl in model_columns(df):
        cols.append(mdl)
        cols += sorted(
            [c for c in df.columns if c.startswith(f"{mdl}-lo-")],
            key=lambda c: -int(c.rsplit("-", 1)[1]),
        )
        cols += sorted(
            [c for c in df.columns if c.startswith(f"{mdl}-hi-")],
            key=lambda c: int(c.rsplit("-", 1)[1]),
        )
    cols += [c for c in df.columns if c not in cols]
    return df[cols]


def clip_nonnegative(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c not in {"unique_id", "ds", "cutoff", "y"}]
    df[cols] = df[cols].clip(lower=0)
    return df
