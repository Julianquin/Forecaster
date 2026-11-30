"""Find predictive signals in history.

Antes de agregar una variable (clima, tasa de cambio, tráfico web, competencia) al modelo,
verificar que tiene señal predictiva:

1. `lagged_correlation`: correlación entre y y la variable desplazada k periodos, tras
   diferenciar estacionalmente ambas (evita correlaciones espurias por tendencia común).
2. `backtest_gain`: prueba definitiva — WAPE de backtest con y sin la variable.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster
from forecaster.core.metrics import evaluate


def lagged_correlation(
    df: pd.DataFrame, candidates: list[str], max_lag: int = 14, season_diff: int = 7
) -> pd.DataFrame:
    """Correlación media (entre series) de Δ_s y_t con Δ_s x_{t-k}, k=0..max_lag.

    k=0 = efecto contemporáneo (requiere conocer x a futuro); k>0 = x anticipa a y.
    """
    rows = []
    for col in candidates:
        for k in range(max_lag + 1):
            cors = []
            for _, g in df.groupby("unique_id"):
                y = g["y"].diff(season_diff)
                x = g[col].astype(float).diff(season_diff).shift(k)
                ok = y.notna() & x.notna()
                if ok.sum() > 30 and x[ok].std() > 0 and y[ok].std() > 0:
                    cors.append(np.corrcoef(y[ok], x[ok])[0, 1])
            if cors:
                rows.append(
                    {
                        "signal": col,
                        "lag": k,
                        "corr_mean": np.mean(cors),
                        "corr_abs_mean": np.mean(np.abs(cors)),
                        "n_series": len(cors),
                    }
                )
    out = pd.DataFrame(rows)
    return out.sort_values("corr_abs_mean", ascending=False)


def backtest_gain(
    df: pd.DataFrame,
    base: GlobalMLForecaster,
    candidates: list[str],
    h: int = 28,
    n_windows: int = 2,
) -> pd.DataFrame:
    """WAPE del modelo base vs base+candidata (una a la vez). Negativo = la señal ayuda."""

    def run(exog):
        m = copy.deepcopy(base)
        m.exog = list(exog)
        cv = m.cross_validation(df, h=h, n_windows=n_windows, step_size=h)
        return evaluate(cv, metrics=("wape",))["wape"].mean()

    ref = run(base.exog)
    rows = [{"signal": "(base)", "wape": ref, "delta_wape": 0.0}]
    for c in candidates:
        if c in base.exog:
            w = run([e for e in base.exog if e != c])
            rows.append({"signal": f"-{c}", "wape": w, "delta_wape": ref - w})
        else:
            w = run(base.exog + [c])
            rows.append({"signal": f"+{c}", "wape": w, "delta_wape": w - ref})
    return pd.DataFrame(rows)
