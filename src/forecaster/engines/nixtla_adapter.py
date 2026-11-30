"""Adaptador OPCIONAL a statsforecast (Nixtla). Solo se importa si engine='nixtla'.

Usos: benchmark del núcleo propio contra la referencia, y acceso a modelos que el núcleo
aún no tiene (AutoARIMA, MSTL, AutoCES). Misma interfaz que forecaster.core.LocalEngine.
"""

from __future__ import annotations

import pandas as pd

from forecaster.core.intervals import order_columns


def _nixtla_models(names: list[str], season_length: int):
    from statsforecast import models as M

    factory = {
        "Naive": lambda: M.Naive(),
        "SeasonalNaive": lambda: M.SeasonalNaive(season_length=season_length),
        "HistoricAverage": lambda: M.HistoricAverage(),
        "WindowAverage": lambda: M.WindowAverage(window_size=28),
        "RandomWalkWithDrift": lambda: M.RandomWalkWithDrift(),
        "AutoETS": lambda: M.AutoETS(season_length=season_length),
        "Theta": lambda: M.Theta(season_length=season_length),
        "AutoTheta": lambda: M.AutoTheta(season_length=season_length),
        "AutoARIMA": lambda: M.AutoARIMA(season_length=season_length),
        "AutoCES": lambda: M.AutoCES(season_length=season_length),
        "MSTL": lambda: M.MSTL(season_length=[season_length]),
        "CrostonClassic": lambda: M.CrostonClassic(),
        "CrostonSBA": lambda: M.CrostonSBA(),
        "CrostonOptimized": lambda: M.CrostonOptimized(),
        "TSB": lambda: M.TSB(alpha_d=0.1, alpha_p=0.1),
        "ADIDA": lambda: M.ADIDA(),
        "IMAPA": lambda: M.IMAPA(),
    }
    missing = [n for n in names if n not in factory]
    if missing:
        raise KeyError(f"Sin equivalente Nixtla para {missing}")
    return [factory[n]() for n in names]


class NixtlaLocalEngine:
    def __init__(self, model_names, freq="D", season_length=7, n_jobs=-1, nonnegative=True):
        from statsforecast import StatsForecast

        self.sf = StatsForecast(
            models=_nixtla_models(model_names, season_length), freq=freq, n_jobs=n_jobs
        )
        self.nonnegative = nonnegative

    def _post(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.reset_index() if "unique_id" not in df.columns else df
        if self.nonnegative:
            cols = [c for c in df.columns if c not in {"unique_id", "ds", "cutoff", "y"}]
            df[cols] = df[cols].clip(lower=0)
        return order_columns(df)

    def forecast(self, df, h, level=None, fitted=False, intervals="conformal", conformal_windows=2):
        from statsforecast.utils import ConformalIntervals

        pi = (
            ConformalIntervals(h=h, n_windows=conformal_windows)
            if (level and intervals == "conformal")
            else None
        )
        fc = self.sf.forecast(
            df=df[["unique_id", "ds", "y"]],
            h=h,
            level=level,
            fitted=fitted,
            prediction_intervals=pi,
        )
        return self._post(fc)

    def forecast_fitted_values(self):
        return self._post(self.sf.forecast_fitted_values())

    def cross_validation(self, df, h, n_windows=1, step_size=None, level=None, min_train=None):
        cv = self.sf.cross_validation(
            df=df[["unique_id", "ds", "y"]],
            h=h,
            n_windows=n_windows,
            step_size=step_size or h,
            level=level,
        )
        return self._post(cv)
