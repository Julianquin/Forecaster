"""Test forecast sensitivity.

Dos preguntas distintas:
1. Sensibilidad a drivers futuros: ¿cuánto cambia el pronóstico si muevo cada exógena?
   (precio ±x%, activar/desactivar promo o festivo). Ranking de palancas de negocio.
2. Estabilidad frente a la historia: ¿cambia mucho el pronóstico si la historia tiene
   ruido o le quito las últimas semanas? Un pronóstico frágil no debe usarse para comprar.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster


def driver_sensitivity(
    ml: GlobalMLForecaster, h: int, X_future: pd.DataFrame, pct: float = 0.10
) -> pd.DataFrame:
    """Cambio % en la suma del pronóstico por serie al perturbar cada exógena.

    Continuas: x * (1 ± pct). Binarias (0/1): fijar en 0 y en 1.
    """
    base = ml.predict(h, X_df=X_future).groupby("unique_id")[ml.alias].sum()
    rows = []
    for col in ml.exog:
        vals = X_future[col].dropna().unique()
        binary = set(np.unique(vals)).issubset({0, 1})
        variants = (
            {"=0": 0, "=1": 1} if binary else {f"-{pct:.0%}": 1 - pct, f"+{pct:.0%}": 1 + pct}
        )
        for tag, v in variants.items():
            X = X_future.copy()
            X[col] = v if binary else X[col] * v
            new = ml.predict(h, X_df=X).groupby("unique_id")[ml.alias].sum()
            chg = (new / base.replace(0, np.nan) - 1) * 100
            rows.append(
                pd.DataFrame(
                    {
                        "unique_id": chg.index,
                        "driver": col,
                        "scenario": tag,
                        "change_%": chg.to_numpy(),
                    }
                )
            )
    out = pd.concat(rows, ignore_index=True)
    return out


def history_stability(
    df: pd.DataFrame,
    ml_factory,
    h: int,
    X_future: pd.DataFrame,
    noise: float = 0.05,
    n_runs: int = 5,
    drop_last: int = 0,
    seed: int = 0,
) -> pd.DataFrame:
    """CV (%) del pronóstico total por serie entre corridas con ruido multiplicativo en y.

    ml_factory: callable que devuelve un GlobalMLForecaster nuevo (misma config).
    """
    rng = np.random.default_rng(seed)
    totals = []
    for _ in range(n_runs):
        d = df.copy()
        d["y"] = np.maximum(d["y"] * (1 + rng.normal(0, noise, len(d))), 0)
        if drop_last:
            d = d[d.ds <= d.ds.max() - pd.Timedelta(days=drop_last)]
        m: GlobalMLForecaster = ml_factory().fit(d)
        totals.append(m.predict(h, X_df=X_future).groupby("unique_id")[m.alias].sum())
    t = pd.concat(totals, axis=1)
    return pd.DataFrame({"mean": t.mean(1), "cv_%": t.std(1) / t.mean(1) * 100}).sort_values(
        "cv_%", ascending=False
    )


def clone_factory(ml: GlobalMLForecaster):
    proto = copy.deepcopy(ml)
    return lambda: copy.deepcopy(proto)
