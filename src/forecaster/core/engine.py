"""Orquestador de modelos locales (un modelo por serie), API compatible con StatsForecast.

    eng = LocalEngine(models=[AutoETS(7), CrostonSBA()], freq="D", n_jobs=-1)
    fc  = eng.forecast(df, h=28, level=[80, 95], fitted=True)
    cv  = eng.cross_validation(df, h=28, n_windows=3, step_size=28)
    ins = eng.forecast_fitted_values()

Salida: unique_id, ds, <alias>, <alias>-lo-<lv>, <alias>-hi-<lv>  (+ y, cutoff en CV).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from forecaster.core.intervals import apply_conformal, conformal_scores, residual_intervals
from forecaster.core.models.base import LocalModel
from forecaster.core.utils import future_dates


def _fit_predict_one(uid, ds, y, models, h, freq, levels, want_fitted, intervals):
    fut = future_dates(ds[-1], h, freq)
    fc = {"unique_id": np.repeat(uid, h), "ds": fut}
    ins = {"unique_id": np.repeat(uid, len(y)), "ds": ds, "y": y} if want_fitted else None
    for proto in models:
        m = proto.clone()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(y)
                point = np.asarray(m.predict(h), dtype=float)
        except Exception:  # serie degenerada: cae a la media
            point = np.full(h, float(np.mean(y)))
            m.fitted_ = np.full(len(y), np.nan)
        fc[m.alias] = point
        if levels and intervals == "residual":
            resid = y - m.fitted_ if m.fitted_ is not None else np.array([np.nan])
            for lv, (lo, hi) in residual_intervals(point, resid, levels).items():
                fc[f"{m.alias}-lo-{lv}"] = lo
                fc[f"{m.alias}-hi-{lv}"] = hi
        if want_fitted:
            fitted = m.fitted_ if m.fitted_ is not None else np.full(len(y), np.nan)
            ins[m.alias] = fitted
            if levels:
                resid = y - fitted
                for lv, (lo, hi) in residual_intervals(fitted, resid, levels).items():
                    # intervalo in-sample de 1 paso (sin crecimiento sqrt(h))
                    half = (hi - lo) / 2 / np.sqrt(np.arange(1, len(y) + 1))
                    ins[f"{m.alias}-lo-{lv}"] = fitted - half
                    ins[f"{m.alias}-hi-{lv}"] = fitted + half
    return pd.DataFrame(fc), (pd.DataFrame(ins) if want_fitted else None)


class LocalEngine:
    def __init__(
        self, models: list[LocalModel], freq="D", n_jobs: int = 1, nonnegative: bool = False
    ):
        aliases = [m.alias for m in models]
        if len(set(aliases)) != len(aliases):
            raise ValueError(f"Alias duplicados: {aliases}")
        self.models = models
        self.freq = freq
        self.n_jobs = n_jobs
        self.nonnegative = nonnegative
        self._fitted: pd.DataFrame | None = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _groups(df: pd.DataFrame):
        df = df.sort_values(["unique_id", "ds"])
        for uid, g in df.groupby("unique_id", sort=True):
            yield uid, g["ds"].to_numpy(), g["y"].to_numpy(dtype=float)

    def _run(self, df, h, levels, fitted, intervals):
        jobs = (
            delayed(_fit_predict_one)(
                uid, ds, y, self.models, h, self.freq, levels, fitted, intervals
            )
            for uid, ds, y in self._groups(df)
        )
        n_jobs = self.n_jobs if df["unique_id"].nunique() > 4 else 1
        results = Parallel(n_jobs=n_jobs)(jobs)
        fc = pd.concat([r[0] for r in results], ignore_index=True)
        ins = pd.concat([r[1] for r in results], ignore_index=True) if fitted else None
        return fc, ins

    def _postprocess(self, df):
        if self.nonnegative:
            cols = [c for c in df.columns if c not in {"unique_id", "ds", "cutoff", "y"}]
            df[cols] = df[cols].clip(lower=0)
        return df

    # ------------------------------------------------------------------ API
    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        level: list[int] | None = None,
        fitted: bool = False,
        intervals: str = "conformal",
        conformal_windows: int = 2,
    ) -> pd.DataFrame:
        levels = sorted(level) if level else None
        use_conformal = bool(levels) and intervals == "conformal"
        fc, ins = self._run(df, h, levels, fitted, "residual" if not use_conformal else None)
        if use_conformal:
            cv = self.cross_validation(df, h=h, n_windows=conformal_windows, step_size=h)
            fc = apply_conformal(fc, conformal_scores(cv, h, levels))
        self._fitted = ins
        return self._postprocess(fc)

    def forecast_fitted_values(self) -> pd.DataFrame:
        if self._fitted is None:
            raise RuntimeError("Llama forecast(..., fitted=True) primero")
        return self._fitted

    def cross_validation(
        self,
        df: pd.DataFrame,
        h: int,
        n_windows: int = 1,
        step_size: int | None = None,
        level: list[int] | None = None,
        min_train: int | None = None,
    ) -> pd.DataFrame:
        """Backtest por origen móvil. Los cortes se cuentan desde el final de cada serie."""
        step = step_size or h
        min_train = min_train or max(2 * h, 14)
        frames = []
        for w in range(n_windows):
            offset = h + (n_windows - 1 - w) * step
            parts_train, parts_test = [], []
            for _uid, g in df.sort_values(["unique_id", "ds"]).groupby("unique_id"):
                if len(g) - offset < min_train:
                    continue
                parts_train.append(g.iloc[: len(g) - offset])
                parts_test.append(g.iloc[len(g) - offset : len(g) - offset + h])
            if not parts_train:
                continue
            train = pd.concat(parts_train)
            test = pd.concat(parts_test)
            cutoffs = train.groupby("unique_id")["ds"].max().rename("cutoff")
            fc, _ = self._run(train, h, sorted(level) if level else None, False, "residual")
            # alinear por posición (sirve también para timestamps irregulares)
            fc["_k"] = fc.groupby("unique_id").cumcount()
            test = test[["unique_id", "ds", "y"]].copy()
            test["_k"] = test.groupby("unique_id").cumcount()
            merged = test.merge(fc.drop(columns="ds"), on=["unique_id", "_k"], how="left")
            merged = merged.merge(cutoffs, left_on="unique_id", right_index=True)
            frames.append(merged.drop(columns="_k"))
        if not frames:
            raise ValueError("Ninguna serie tiene historia suficiente para el backtest")
        out = pd.concat(frames, ignore_index=True)
        cols = ["unique_id", "ds", "cutoff", "y"]
        return self._postprocess(out[cols + [c for c in out.columns if c not in cols]])
