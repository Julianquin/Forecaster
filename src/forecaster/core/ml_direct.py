"""Modelo global con estrategia DIRECTA y los tres tipos de exógenas (estilo mlforecast
`max_horizon` / neuralforecast futr-hist-stat).

Un regresor por paso del horizonte k = 1..h. Con origen t y objetivo y_{t+k} usa:
- historia de y en el origen: lag{l} = y_{t+1-l}, medias móviles hasta t
- `hist_exog`: exógenas SOLO históricas (petróleo, clima observado, tráfico web...)
  en el origen y sus rezagos: {col}_lag{j} = col_{t-j}
- `exog` (futuras): exógenas conocidas a futuro EN t+k (precio, promo, festivos)
- calendario de t+k y `static` (tienda, ítem)

Frente a la recursiva: no acumula error ni necesita valores futuros de las históricas,
a costa de entrenar h modelos.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from forecaster.core.ml import GlobalMLForecaster
from forecaster.core.utils import future_dates


class DirectMLForecaster(GlobalMLForecaster):
    def __init__(
        self,
        model=None,
        h: int = 28,
        freq="D",
        lags=(1, 2, 7, 14, 28),
        rolling_windows=(7, 28),
        date_features=("dayofweek", "month", "day"),
        exog=None,
        hist_exog=None,
        hist_lags=(0, 7),
        static=None,
        scaling: str = "mean",
        nonnegative: bool = True,
        alias: str | None = None,
    ):
        super().__init__(
            model=model,
            freq=freq,
            lags=lags,
            rolling_windows=rolling_windows,
            date_features=date_features,
            exog=exog,
            static=static,
            scaling=scaling,
            nonnegative=nonnegative,
            alias=alias,
        )
        self.h = h
        self.hist_exog = list(hist_exog or [])
        self.hist_lags = sorted(hist_lags)
        self.alias = alias or f"Direct{type(self.model).__name__}"

    @property
    def origin_names(self) -> list[str]:
        return (
            [f"lag{lag}" for lag in self.lags]
            + [f"rolling_mean_{w}" for w in self.rolling_windows]
            + [f"{c}_lag{j}" for c in self.hist_exog for j in self.hist_lags]
        )

    @property
    def feature_names(self) -> list[str]:
        return self.origin_names + self.date_features + self.exog + self.static

    def _origin_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features disponibles en cada fila (origen t). df ordenado y con columna scale."""
        ys = df["y"] / df["scale"]
        g = ys.groupby(df["unique_id"])
        feats = {f"lag{lag}": g.shift(lag - 1) for lag in self.lags}
        for w in self.rolling_windows:
            feats[f"rolling_mean_{w}"] = g.transform(
                lambda s, w=w: s.rolling(w, min_periods=w).mean()
            )
        for c in self.hist_exog:
            gc = df[c].groupby(df["unique_id"])
            for j in self.hist_lags:
                feats[f"{c}_lag{j}"] = gc.shift(j)
        return pd.DataFrame(feats, index=df.index)

    def fit(self, df: pd.DataFrame) -> DirectMLForecaster:
        missing = [c for c in self.exog + self.static + self.hist_exog if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas: {missing}")
        self.static_categories_ = {c: sorted(df[c].astype(str).unique()) for c in self.static}
        df = df.copy()
        for c in self.static:
            df[c] = df[c].astype(str)
        self.scales_ = self._scale(df)
        df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        df = df.merge(self.scales_, left_on="unique_id", right_index=True)
        base = self._origin_features(df)
        ok_origin = (
            base[[f"lag{self.lags[-1]}", f"rolling_mean_{self.rolling_windows[-1]}"]]
            .notna()
            .all(axis=1)
        )
        gid = df["unique_id"]
        ys = df["y"] / df["scale"]
        self.models_ = []
        for k in range(1, self.h + 1):
            X = base.copy()
            ds_k = df["ds"].groupby(gid).shift(-k)
            target = ys.groupby(gid).shift(-k)
            valid = ok_origin & target.notna()
            X = X[valid]
            dates = pd.Series(ds_k[valid].to_numpy())
            for f, v in self._date_feats(dates).items():
                X[f] = v
            for c in self.exog:
                X[c] = df[c].groupby(gid).shift(-k)[valid].to_numpy()
            for c in self.static:
                X[c] = df.loc[valid, c].to_numpy()
            X = self._encode_static(X.reset_index(drop=True))
            self.models_.append(
                copy.deepcopy(self.model).fit(X[self.feature_names], target[valid].to_numpy())
            )
        self.model_ = self.models_[0]  # paso 1 (compatibilidad con explicabilidad)
        self.train_X_ = X
        self._fitted = df[["unique_id", "ds", "y"]].iloc[:0].assign(**{self.alias: []})
        last_idx = df.groupby("unique_id").tail(1).index
        self._origin = df.loc[last_idx].set_index("unique_id")
        self._origin_feats = base.loc[last_idx].set_index(self._origin.index)
        self._static_vals = self._origin[self.static] if self.static else None
        return self

    def predict(self, h: int | None = None, X_df: pd.DataFrame | None = None) -> pd.DataFrame:
        h = h or self.h
        if h > self.h:
            raise ValueError(f"Entrenado para h={self.h}; se pidió {h}")
        if self.exog and X_df is None:
            raise ValueError(f"Se requiere X_df con columnas futuras {self.exog}")
        ids = self.scales_.index.to_numpy()
        origin = self._origin_feats.reindex(ids)
        scale = self.scales_.reindex(ids).to_numpy()
        last_ds = self._origin.reindex(ids)["ds"]
        fut = {uid: future_dates(last_ds[uid], h, self.freq) for uid in ids}
        X_idx = X_df.set_index(["unique_id", "ds"]) if X_df is not None else None
        preds = np.empty((len(ids), h))
        frames = []
        for k in range(h):
            ds_k = pd.Series([fut[uid][k] for uid in ids])
            Xk = origin.reset_index(drop=True).copy()
            for f, v in self._date_feats(ds_k).items():
                Xk[f] = v
            if self.exog:
                rows = X_idx.reindex(pd.MultiIndex.from_arrays([ids, ds_k.to_numpy()]))
                if rows[self.exog].isna().any().any():
                    raise ValueError(f"X_df incompleto para el paso {k + 1}")
                for c in self.exog:
                    Xk[c] = rows[c].to_numpy()
            for c in self.static:
                Xk[c] = self._static_vals[c].reindex(ids).astype(str).to_numpy()
            Xk = self._encode_static(Xk)
            p = self.models_[k].predict(Xk[self.feature_names])
            preds[:, k] = np.maximum(p, 0) if self.nonnegative else p
            frames.append(Xk.assign(unique_id=ids, ds=ds_k.to_numpy(), step=k + 1))
        self.pred_features_ = pd.concat(frames, ignore_index=True)
        return pd.DataFrame(
            {
                "unique_id": np.repeat(ids, h),
                "ds": np.concatenate([np.asarray(fut[uid]) for uid in ids]),
                self.alias: (preds * scale[:, None]).ravel(),
            }
        )
