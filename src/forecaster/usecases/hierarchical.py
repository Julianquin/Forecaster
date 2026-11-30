"""Caso de uso: Hierarchical Forecasting (total -> región -> tienda -> SKU)."""

from __future__ import annotations

import pandas as pd

from forecaster.core.metrics import evaluate
from forecaster.core.reconciliation import aggregate, reconcile
from forecaster.engines import get_local_engine

DEFAULT_METHODS = (
    "BottomUp",
    "TopDown",
    "MinTrace_ols",
    "MinTrace_wls_struct",
    "MinTrace_mint_shrink",
)


def forecast_hierarchical(
    df: pd.DataFrame,
    spec: list[list[str]],
    h: int = 28,
    model: str = "AutoETS",
    methods=DEFAULT_METHODS,
    engine: str = "native",
    holdout: bool = True,
) -> dict:
    """Si holdout=True reserva los últimos h días para evaluar por nivel jerárquico."""
    Y, S, tags = aggregate(df, spec)
    if holdout:
        cutoff = Y["ds"].max() - pd.Timedelta(days=h)
        train, test = Y[Y.ds <= cutoff], Y[Y.ds > cutoff]
    else:
        train, test = Y, None
    eng = get_local_engine([model], engine=engine)
    yhat = eng.forecast(train, h=h, fitted=True)
    yhat = yhat[["unique_id", "ds", model]]
    fitted = eng.forecast_fitted_values()[["unique_id", "ds", "y", model]]
    rec = reconcile(yhat, S, tags, methods, Y_df=fitted)
    result = {"Y": Y, "S": S, "tags": tags, "forecast": rec}
    if test is not None:
        ev = test.merge(rec, on=["unique_id", "ds"]).assign(cutoff=cutoff)
        e = evaluate(ev, metrics=("mae", "rmse", "wape"))
        level_of = {uid: lvl for lvl, ids in tags.items() for uid in ids}
        e["level"] = e["unique_id"].map(level_of)
        result["evaluation_by_level"] = (
            e.groupby(["level", "model"])["wape"].mean().unstack("model").round(2)
        )
    return result
