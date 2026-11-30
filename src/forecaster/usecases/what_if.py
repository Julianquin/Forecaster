"""Caso de uso: What-If Forecasting — Price Effects in Retail.

Entrena el modelo global con price_index como exógena y re-pronostica bajo escenarios de
precio ("¿qué pasa con la demanda de café si subo 10%?"). La elasticidad implícita es
    ε ≈ Δlog(demanda) / Δlog(precio)
y se valida contra la verdad conocida en los datos sintéticos.

Advertencia (documentar al cliente): el modelo aprende correlaciones históricas. Si el
precio nunca se movió en el rango del escenario, la respuesta es extrapolación.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster
from forecaster.data.features import add_price_index, add_store_promo_share, retail_exog


class WhatIfSimulator:
    def __init__(self, h: int = 28, static=("item", "store"), model=None):
        self.h = h
        self.static = list(static)
        self.model = model

    def fit(self, df: pd.DataFrame) -> WhatIfSimulator:
        df, self.price_ref_ = add_price_index(df)
        df = add_store_promo_share(df)
        self.exog_ = retail_exog(df)
        self.ml_ = GlobalMLForecaster(
            model=self.model,
            exog=self.exog_,
            static=[c for c in self.static if c in df.columns],
            alias="forecast",
        ).fit(df)
        return self

    def _prepare_future(self, X_future: pd.DataFrame) -> pd.DataFrame:
        X, _ = add_price_index(X_future, self.price_ref_)
        if "store" in X.columns:
            X = add_store_promo_share(X)
        return X

    def predict(self, X_future: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare_future(X_future)
        return self.ml_.predict(self.h, X_df=X[["unique_id", "ds"] + self.exog_])

    def scenarios(
        self,
        X_future: pd.DataFrame,
        price_changes=(-0.2, -0.1, 0.0, 0.1, 0.2),
        ids: list[str] | None = None,
    ) -> pd.DataFrame:
        """Cambia el precio futuro de `ids` (o todas) en cada % y re-pronostica.

        Devuelve una fila por (unique_id, escenario) con demanda total e ingreso.
        """
        rows = []
        for chg in price_changes:
            X = X_future.copy()
            mask = X["unique_id"].isin(ids) if ids else slice(None)
            X.loc[mask, "price"] = X.loc[mask, "price"] * (1 + chg)
            fc = self.predict(X).merge(X[["unique_id", "ds", "price"]], on=["unique_id", "ds"])
            fc["revenue"] = fc["forecast"] * fc["price"]
            agg = fc.groupby("unique_id").agg(units=("forecast", "sum"), revenue=("revenue", "sum"))
            rows.append(agg.assign(price_change=chg).reset_index())
        out = pd.concat(rows, ignore_index=True)
        if ids:
            out = out[out["unique_id"].isin(ids)]
        return out

    @staticmethod
    def implied_elasticity(scen: pd.DataFrame, by: str = "unique_id") -> pd.Series:
        """Pendiente de log(unidades) vs log(1+cambio de precio) por serie."""

        def slope(g):
            x = np.log1p(g["price_change"].to_numpy())
            y = np.log(np.maximum(g["units"].to_numpy(), 1e-6))
            return np.polyfit(x, y, 1)[0]

        return scen.groupby(by).apply(slope, include_groups=False).rename("elasticity")
