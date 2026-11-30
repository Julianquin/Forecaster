"""Advanced explanations.

- partial_dependence: curva respuesta (p.ej. demanda vs price_index) => curva de elasticidad.
- grouped_shap: SHAP agregado por grupos de features (calendario, precio/promo, historia),
  lenguaje que entiende negocio: "40% del pronóstico viene de la tendencia reciente,
  25% de la quincena, 15% de la promo".
- shap_by_segment: importancia por región/categoría para detectar comportamientos distintos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster

FEATURE_GROUPS = {
    "historia": lambda f: f.startswith("lag") or f.startswith("rolling"),
    "calendario": lambda f: (
        f
        in {
            "dayofweek",
            "month",
            "day",
            "dayofyear",
            "weekofyear",
            "hour",
            "festivo",
            "puente",
            "quincena",
            "prima",
        }
    ),
    "precio_promo": lambda f: f in {"price_index", "promo", "store_promo_share", "price"},
    "identidad": lambda f: f in {"item", "store", "region"},
}


def feature_group(f: str) -> str:
    for g, fn in FEATURE_GROUPS.items():
        if fn(f):
            return g
    return "otras"


def grouped_shap(shap_long: pd.DataFrame) -> pd.DataFrame:
    d = shap_long[shap_long.feature != "__base__"].copy()
    d["group"] = d["feature"].map(feature_group)
    g = (
        d.groupby(["unique_id", "group"])["shap"]
        .apply(lambda s: s.abs().sum())
        .unstack(fill_value=0)
    )
    return (g.div(g.sum(axis=1), axis=0) * 100).round(1)


def partial_dependence(
    ml: GlobalMLForecaster, feature: str, grid=None, sample: int = 5_000, seed: int = 0
) -> pd.DataFrame:
    """Respuesta media del modelo (escala de serie) al fijar `feature` en cada valor de grid."""
    X = ml.train_X_
    if len(X) > sample:
        X = X.sample(sample, random_state=seed)
    if grid is None:
        grid = np.quantile(X[feature].astype(float), np.linspace(0.02, 0.98, 15))
    rows = []
    for v in grid:
        Xv = X.copy()
        Xv[feature] = v
        rows.append(
            {feature: v, "response": float(np.mean(ml.model_.predict(Xv[ml.feature_names])))}
        )
    out = pd.DataFrame(rows)
    if feature == "price_index":
        x, y = np.log(out[feature]), np.log(np.maximum(out["response"], 1e-9))
        out.attrs["elasticity"] = float(np.polyfit(x, y, 1)[0])
    return out


def shap_by_segment(shap_long: pd.DataFrame, segment_of: dict) -> pd.DataFrame:
    d = shap_long[shap_long.feature != "__base__"].copy()
    d["segment"] = d["unique_id"].map(segment_of)
    return d.groupby(["segment", "feature"])["shap"].apply(lambda s: s.abs().mean()).unstack(0)
