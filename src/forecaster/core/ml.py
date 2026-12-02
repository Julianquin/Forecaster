"""Modelo global de ML: un solo regresor entrenado sobre todas las series (API tipo MLForecast).

Ventajas frente a modelos locales: aprende patrones compartidos (efecto precio, promo,
quincena) y usa variables exógenas. Es la base de what-if, promociones y explicabilidad.

    ml = GlobalMLForecaster(lags=[1, 7, 14, 28], rolling_windows=[7, 28],
                            exog=["price_index", "promo", "festivo"], static=["item"])
    fc = ml.forecast(df, h=28, X_df=futuro, level=[80, 95])
    ml.pred_features_  # matriz de features usada en cada paso (para SHAP)

Predicción recursiva: el pronóstico del paso k alimenta los rezagos del paso k+1.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from forecaster.core.intervals import apply_conformal, conformal_scores
from forecaster.core.utils import future_dates

DATE_FEATURES = {
    "dayofweek": lambda d: d.dayofweek,
    "month": lambda d: d.month,
    "day": lambda d: d.day,
    "dayofyear": lambda d: d.dayofyear,
    "weekofyear": lambda d: (
        d.isocalendar().week.to_numpy().astype(int) if hasattr(d, "isocalendar") else d.week
    ),
    "hour": lambda d: d.hour,
}


def default_regressor():
    import lightgbm as lgb

    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbosity=-1)


class GlobalMLForecaster:
    def __init__(
        self,
        model=None,
        freq="D",
        lags=(1, 7, 14, 28),
        rolling_windows=(7, 28),
        date_features=("dayofweek", "month", "day"),
        exog=None,
        static=None,
        scaling: str = "mean",
        nonnegative: bool = True,
        alias: str | None = None,
        monotone: dict | None = None,
        rolling_stds=(),
        days_since_sale: bool = False,
    ):
        """`monotone`: restricciones de negocio por feature, p.ej. {"price_index": -1}
        (más precio nunca sube la demanda). Solo para regresores LightGBM/XGBoost.
        `rolling_stds`: ventanas de desviación estándar móvil (volatilidad reciente).
        `days_since_sale`: periodos desde la última venta > 0 (quiebres, intermitencia),
        topado en `memory`. Ambas usan solo ventas hasta t-1 (sin fuga)."""
        self.rolling_stds = sorted(rolling_stds)
        self.days_since_sale = days_since_sale
        self.monotone = dict(monotone or {})
        self.model = model if model is not None else default_regressor()
        self.freq = freq
        self.lags = sorted(lags)
        self.rolling_windows = sorted(rolling_windows)
        self.date_features = list(date_features) if not isinstance(freq, int) else []
        self.exog = list(exog or [])
        self.static = list(static or [])
        self.scaling = scaling
        self.nonnegative = nonnegative
        self.alias = alias or type(self.model).__name__
        self.memory = max(self.lags + self.rolling_windows + list(self.rolling_stds))

    # ------------------------------------------------------------------ features
    @property
    def feature_names(self) -> list[str]:
        return (
            [f"lag{lag}" for lag in self.lags]
            + [f"rolling_mean_{w}" for w in self.rolling_windows]
            + [f"rolling_std_{w}" for w in self.rolling_stds]
            + (["days_since_sale"] if self.days_since_sale else [])
            + self.date_features
            + self.exog
            + self.static
        )

    def _scale(self, df):
        if self.scaling == "mean":
            s = df.groupby("unique_id")["y"].mean().replace(0, 1.0)
        else:
            s = pd.Series(1.0, index=df["unique_id"].unique())
        return s.rename("scale")

    def _date_feats(self, ds: pd.Series) -> dict:
        d = pd.DatetimeIndex(ds)
        return {f: np.asarray(DATE_FEATURES[f](d)) for f in self.date_features}

    def _encode_static(self, df: pd.DataFrame) -> pd.DataFrame:
        for c in self.static:
            df[c] = pd.Categorical(df[c], categories=self.static_categories_[c])
        return df

    def _train_matrix(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        df = df.merge(self.scales_, left_on="unique_id", right_index=True)
        ys = df["y"] / df["scale"]
        g = ys.groupby(df["unique_id"])
        feats = {}
        for lag in self.lags:
            feats[f"lag{lag}"] = g.shift(lag)
        lag1 = g.shift(1)
        for w in self.rolling_windows:
            feats[f"rolling_mean_{w}"] = lag1.groupby(df["unique_id"]).transform(
                lambda s, w=w: s.rolling(w, min_periods=w).mean()
            )
        for w in self.rolling_stds:
            feats[f"rolling_std_{w}"] = lag1.groupby(df["unique_id"]).transform(
                lambda s, w=w: s.rolling(w, min_periods=w).std()
            )
        if self.days_since_sale:
            pos = df.groupby("unique_id").cumcount().astype(float)
            last = (pos - 1).where(lag1 > 0).groupby(df["unique_id"]).ffill()  # día de la venta
            feats["days_since_sale"] = (
                (pos - 1 - last).fillna(self.memory).clip(upper=self.memory).to_numpy()
            )
        feats.update(self._date_feats(df["ds"]))
        X = pd.DataFrame(feats)
        for c in self.exog + self.static:
            X[c] = df[c].to_numpy()
        X = self._encode_static(X)
        mask = (
            X[[f"lag{self.lags[-1]}"] + [f"rolling_mean_{self.rolling_windows[-1]}"]]
            .notna()
            .all(axis=1)
        )
        return (
            X[mask].reset_index(drop=True),
            ys[mask].to_numpy(),
            df.loc[mask, ["unique_id", "ds", "y", "scale"]].reset_index(drop=True),
        )

    # ------------------------------------------------------------------ fit / predict
    def fit(self, df: pd.DataFrame) -> GlobalMLForecaster:
        missing = [c for c in self.exog + self.static if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas exógenas/estáticas: {missing}")
        self.static_categories_ = {c: sorted(df[c].astype(str).unique()) for c in self.static}
        df = df.copy()
        for c in self.static:
            df[c] = df[c].astype(str)
        self.scales_ = self._scale(df)
        X, y, meta = self._train_matrix(df)
        model = copy.deepcopy(self.model)
        if self.monotone:
            cons = [int(self.monotone.get(f, 0)) for f in self.feature_names]
            if type(model).__module__.startswith("xgboost"):
                cons = "(" + ",".join(map(str, cons)) + ")"
            model.set_params(monotone_constraints=cons)
        self.model_ = model.fit(X, y)
        self.train_X_ = X
        fitted = self.model_.predict(X) * meta["scale"].to_numpy()
        self._fitted = meta.assign(**{self.alias: fitted}).drop(columns="scale")
        # estado para la predicción recursiva
        df = df.sort_values(["unique_id", "ds"])
        self._last = df.groupby("unique_id").tail(self.memory)
        self._static_vals = df.groupby("unique_id")[self.static].last() if self.static else None
        return self

    def predict(self, h: int, X_df: pd.DataFrame | None = None) -> pd.DataFrame:
        if self.exog and X_df is None:
            raise ValueError(f"Se requiere X_df con columnas futuras {self.exog}")
        ids = self.scales_.index.to_numpy()
        last = self._last
        scale = self.scales_.reindex(ids).to_numpy()
        hist = np.full((len(ids), self.memory), np.nan)
        last_ds = {}
        for i, (uid, g) in enumerate(last.groupby("unique_id", sort=True)):
            vals = g["y"].to_numpy() / scale[i]
            hist[i, -len(vals) :] = vals
            last_ds[uid] = g["ds"].iloc[-1]
        fut = {uid: future_dates(last_ds[uid], h, self.freq) for uid in ids}
        if X_df is not None:
            X_idx = X_df.copy()
            for c in self.static:
                if c in X_idx.columns:
                    X_idx[c] = X_idx[c].astype(str)
            X_idx = X_idx.set_index(["unique_id", "ds"])
        preds = np.empty((len(ids), h))
        feat_frames = []
        for k in range(h):
            ds_k = pd.Series([fut[uid][k] for uid in ids])
            feats = {f"lag{lag}": hist[:, -lag] for lag in self.lags}
            for w in self.rolling_windows:
                feats[f"rolling_mean_{w}"] = np.nanmean(hist[:, -w:], axis=1)
            for w in self.rolling_stds:
                feats[f"rolling_std_{w}"] = np.nanstd(hist[:, -w:], axis=1, ddof=1)
            if self.days_since_sale:
                pos_sale = hist[:, ::-1] > 0
                feats["days_since_sale"] = np.where(
                    pos_sale.any(axis=1), pos_sale.argmax(axis=1), self.memory
                ).astype(float)
            feats.update(self._date_feats(ds_k))
            Xk = pd.DataFrame(feats)
            if self.exog:
                rows = X_idx.reindex(pd.MultiIndex.from_arrays([ids, ds_k.to_numpy()]))
                if rows[self.exog].isna().any().any():
                    raise ValueError(f"X_df incompleto para el paso {k + 1}")
                for c in self.exog:
                    Xk[c] = rows[c].to_numpy()
            for c in self.static:
                Xk[c] = self._static_vals.reindex(ids)[c].astype(str).to_numpy()
            Xk = self._encode_static(Xk)
            p = self.model_.predict(Xk[self.feature_names])
            if self.nonnegative:
                p = np.maximum(p, 0)
            preds[:, k] = p
            hist = np.column_stack([hist[:, 1:], p])
            feat_frames.append(Xk.assign(unique_id=ids, ds=ds_k.to_numpy()))
        self.pred_features_ = pd.concat(feat_frames, ignore_index=True)
        out = pd.DataFrame(
            {
                "unique_id": np.repeat(ids, h),
                "ds": np.concatenate([np.asarray(fut[uid]) for uid in ids]),
                self.alias: (preds * scale[:, None]).ravel(),
            }
        )
        return out

    def forecast_fitted_values(self) -> pd.DataFrame:
        return self._fitted

    # ------------------------------------------------------------------ evaluación
    def cross_validation(
        self, df: pd.DataFrame, h: int, n_windows: int = 1, step_size: int | None = None
    ) -> pd.DataFrame:
        """Backtest con cortes comunes en fechas (todas las series comparten calendario)."""
        step = step_size or h
        uds = np.sort(df["ds"].unique())
        frames = []
        for w in range(n_windows):
            offset = h + (n_windows - 1 - w) * step
            cutoff = uds[-offset - 1]
            end = uds[-offset - 1 + h]
            train = df[df["ds"] <= cutoff]
            test = df[(df["ds"] > cutoff) & (df["ds"] <= end)]
            m = copy.deepcopy(self).fit(train)
            Xf = test[["unique_id", "ds"] + self.exog] if self.exog else None
            fc = m.predict(h, X_df=Xf)
            merged = test[["unique_id", "ds", "y"]].merge(fc, on=["unique_id", "ds"], how="left")
            merged.insert(2, "cutoff", cutoff)
            frames.append(merged)
        return pd.concat(frames, ignore_index=True)

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        X_df: pd.DataFrame | None = None,
        level: list[int] | None = None,
        conformal_windows: int = 2,
    ) -> pd.DataFrame:
        self.fit(df)
        fc = self.predict(h, X_df=X_df)
        if level:
            pred_feats = self.pred_features_  # cross_validation no debe pisarlos
            cv = self.cross_validation(df, h, n_windows=conformal_windows, step_size=h)
            fc = apply_conformal(fc, conformal_scores(cv, h, sorted(level)))
            self.pred_features_ = pred_feats
            if self.nonnegative:
                lo_cols = [c for c in fc.columns if "-lo-" in c]
                fc[lo_cols] = fc[lo_cols].clip(lower=0)
        return fc
