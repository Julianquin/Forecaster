"""Orquestador de modelos locales (un modelo por serie), API compatible con StatsForecast.

    eng = LocalEngine(models=[AutoETS(7), CrostonSBA()], freq="D", n_jobs=-1)
    fc  = eng.forecast(df, h=28, level=[80, 95], fitted=True)

Con exógenas (modelos con `supports_exog=True`, p.ej. AutoARIMAX, ETSX):
    eng = LocalEngine([AutoARIMAX(7), AutoETS(7)], exog=["promo", "festivo"])
    fc  = eng.forecast(df, h=28, X_df=futuro)   # futuro: unique_id, ds, promo, festivo
Los modelos sin soporte de exógenas las ignoran.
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


def _fit_predict_one(uid, ds, y, X, Xf, models, h, freq, levels, want_fitted, intervals):
    fut = future_dates(ds[-1], h, freq)
    fc = {"unique_id": np.repeat(uid, h), "ds": fut}
    ins = {"unique_id": np.repeat(uid, len(y)), "ds": ds, "y": y} if want_fitted else None
    for proto in models:
        m = proto.clone()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if X is not None and getattr(m, "supports_exog", False):
                    m.fit(y, X)
                    point = np.asarray(m.predict(h, Xf), dtype=float)
                else:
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
        self,
        models: list[LocalModel],
        freq="D",
        n_jobs: int = 1,
        nonnegative: bool = False,
        exog: list[str] | None = None,
    ):
        aliases = [m.alias for m in models]
        if len(set(aliases)) != len(aliases):
            raise ValueError(f"Alias duplicados: {aliases}")
        self.models = models
        self.freq = freq
        self.n_jobs = n_jobs
        self.nonnegative = nonnegative
        self.exog = list(exog or [])
        self._fitted: pd.DataFrame | None = None

    # ------------------------------------------------------------------ helpers
    def _groups(self, df: pd.DataFrame, X_df: pd.DataFrame | None, h: int):
        df = df.sort_values(["unique_id", "ds"])
        fut = {}
        if self.exog:
            missing = [c for c in self.exog if c not in df.columns]
            if missing:
                raise ValueError(f"Faltan exógenas en df: {missing}")
            if X_df is None:
                raise ValueError(f"Se requiere X_df con las exógenas futuras {self.exog}")
            for uid, g in X_df.sort_values(["unique_id", "ds"]).groupby("unique_id"):
                fut[uid] = g[self.exog].to_numpy(dtype=float)[:h]
        for uid, g in df.groupby("unique_id", sort=True):
            X = g[self.exog].to_numpy(dtype=float) if self.exog else None
            Xf = fut.get(uid) if self.exog else None
            if self.exog and (Xf is None or len(Xf) < h):
                raise ValueError(f"X_df incompleto para {uid}: se requieren {h} filas")
            yield uid, g["ds"].to_numpy(), g["y"].to_numpy(dtype=float), X, Xf

    def _run(self, df, h, levels, fitted, intervals, X_df=None):
        jobs = (
            delayed(_fit_predict_one)(
                uid, ds, y, X, Xf, self.models, h, self.freq, levels, fitted, intervals
            )
            for uid, ds, y, X, Xf in self._groups(df, X_df, h)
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
        X_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        levels = sorted(level) if level else None
        use_conformal = bool(levels) and intervals == "conformal"
        fc, ins = self._run(
            df, h, levels, fitted, "residual" if not use_conformal else None, X_df=X_df
        )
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
            X_te = test[["unique_id", "ds", *self.exog]] if self.exog else None
            fc, _ = self._run(
                train, h, sorted(level) if level else None, False, "residual", X_df=X_te
            )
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
