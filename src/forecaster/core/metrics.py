"""Métricas de error y evaluación de backtests.

En retail se reporta a negocio el WAPE (error ponderado por volumen) y el sesgo (bias):
un modelo sesgado hacia abajo causa quiebres de stock; hacia arriba, sobreinventario.
MASE se usa para comparar entre series de escalas distintas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.core.utils import model_columns


def mae(y, f):
    return float(np.nanmean(np.abs(y - f)))


def rmse(y, f):
    return float(np.sqrt(np.nanmean((y - f) ** 2)))


def smape(y, f):
    denom = np.abs(y) + np.abs(f)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(denom == 0, 0.0, 2 * np.abs(y - f) / denom)
    return float(np.nanmean(r) * 100)


def wape(y, f):
    s = np.nansum(np.abs(y))
    return float(np.nansum(np.abs(y - f)) / s * 100) if s else np.nan


def bias(y, f):
    """Sesgo relativo (%): positivo = sobrepronóstico."""
    s = np.nansum(np.abs(y))
    return float(np.nansum(f - y) / s * 100) if s else np.nan


def mase(y, f, y_train, season_length=7):
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= season_length:
        return np.nan
    scale = np.nanmean(np.abs(y_train[season_length:] - y_train[:-season_length]))
    return float(np.nanmean(np.abs(y - f)) / scale) if scale else np.nan


def coverage(y, lo, hi):
    return float(np.nanmean((y >= lo) & (y <= hi)) * 100)


METRICS = {"mae": mae, "rmse": rmse, "smape": smape, "wape": wape, "bias": bias}


def evaluate(
    cv_df: pd.DataFrame,
    metrics=("mae", "rmse", "smape", "wape", "bias"),
    train_df: pd.DataFrame | None = None,
    season_length: int = 7,
    levels: list[int] | None = None,
) -> pd.DataFrame:
    """Métricas por unique_id y modelo. Si se pasa train_df incluye MASE."""
    models = model_columns(cv_df)
    rows = []
    for uid, g in cv_df.groupby("unique_id"):
        y = g["y"].to_numpy(dtype=float)
        ytr = None
        if train_df is not None:
            first_cut = g["cutoff"].min()
            tr = train_df[(train_df["unique_id"] == uid) & (train_df["ds"] <= first_cut)]
            ytr = tr["y"].to_numpy(dtype=float)
        y_all = y
        for mdl in models:
            f = g[mdl].to_numpy(dtype=float)
            # modelo no aplicado a esta serie (NaN) => sin fila; nunca debe "ganar" con error 0
            valid = np.isfinite(f) & np.isfinite(y_all)
            if not valid.any():
                continue
            y, f = y_all[valid], f[valid]
            row = {"unique_id": uid, "model": mdl}
            for name in metrics:
                if name == "mase":
                    continue
                row[name] = METRICS[name](y, f)
            if "mase" in metrics or ytr is not None:
                row["mase"] = mase(y, f, ytr, season_length) if ytr is not None else np.nan
            for lv in levels or []:
                lo, hi = f"{mdl}-lo-{lv}", f"{mdl}-hi-{lv}"
                if lo in g:
                    row[f"coverage_{lv}"] = coverage(
                        y, g[lo].to_numpy()[valid], g[hi].to_numpy()[valid]
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def leaderboard(eval_df: pd.DataFrame, sort_by: str = "wape") -> pd.DataFrame:
    """Promedio por modelo + nº de series en que cada modelo es el mejor."""
    num = eval_df.select_dtypes("number").columns
    board = eval_df.groupby("model")[list(num)].mean()
    # ojo: si los modelos se evaluaron sobre conjuntos distintos de series, los promedios
    # no son comparables entre sí; n_series lo hace explícito
    board["n_series"] = eval_df.groupby("model")["unique_id"].nunique()
    if sort_by in eval_df:
        best = eval_df.loc[eval_df.groupby("unique_id")[sort_by].idxmin(), "model"].value_counts()
        board["wins"] = best.reindex(board.index).fillna(0).astype(int)
    return board.sort_values(sort_by if sort_by in board else board.columns[0])


def best_model_per_series(eval_df: pd.DataFrame, metric: str = "wape") -> pd.Series:
    return eval_df.loc[eval_df.groupby("unique_id")[metric].idxmin()].set_index("unique_id")[
        "model"
    ]
