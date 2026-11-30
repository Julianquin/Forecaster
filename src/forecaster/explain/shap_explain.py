"""Explain a forecast with SHAP.

Para modelos de árboles (LightGBM) los valores SHAP exactos (TreeSHAP) se obtienen con
`predict(X, pred_contrib=True)`, sin depender del paquete `shap`. Si el regresor no es
LightGBM y `shap` está instalado (extra [explain]), se usa shap.Explainer.

Las contribuciones están en la escala del modelo (y / escala de la serie); se multiplican
por la escala para expresarlas en unidades de venta, y suman exactamente al pronóstico.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster


def _contribs(ml: GlobalMLForecaster, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    model = ml.model_
    X = X[ml.feature_names]
    if hasattr(model, "booster_"):  # LightGBM sklearn API
        c = model.predict(X, pred_contrib=True)
        return c[:, :-1], c[:, -1]
    try:
        import shap
    except ImportError as e:  # pragma: no cover
        raise ImportError("Instala el extra [explain] para modelos no-LightGBM") from e
    ex = shap.Explainer(model.predict, X)
    sv = ex(X)
    return sv.values, sv.base_values


def explain_forecast(ml: GlobalMLForecaster) -> pd.DataFrame:
    """SHAP por (unique_id, ds, feature) del ÚLTIMO pronóstico hecho con `ml.predict`.

    Columnas: unique_id, ds, feature, value (valor de la feature), shap (unidades de venta).
    Incluye una fila feature='__base__' con el valor esperado.
    """
    if not hasattr(ml, "pred_features_"):
        raise RuntimeError("Primero llama ml.predict(...) / ml.forecast(...)")
    X = ml.pred_features_
    sv, base = _contribs(ml, X)
    scale = X["unique_id"].map(ml.scales_).to_numpy()
    long = pd.DataFrame(sv * scale[:, None], columns=ml.feature_names)
    long["__base__"] = np.broadcast_to(base, len(X)) * scale
    long["unique_id"], long["ds"] = X["unique_id"].to_numpy(), X["ds"].to_numpy()
    out = long.melt(id_vars=["unique_id", "ds"], var_name="feature", value_name="shap")
    vals = (
        X[ml.feature_names]
        .astype(object)
        .assign(unique_id=X["unique_id"].to_numpy(), ds=X["ds"].to_numpy())
    )
    vals = vals.melt(id_vars=["unique_id", "ds"], var_name="feature", value_name="value")
    return out.merge(vals, on=["unique_id", "ds", "feature"], how="left")


def waterfall(shap_long: pd.DataFrame, unique_id: str, ds=None, top: int = 8) -> pd.DataFrame:
    """Tabla tipo waterfall para un pronóstico (o la suma del horizonte si ds=None)."""
    d = shap_long[shap_long.unique_id == unique_id]
    if ds is not None:
        d = d[d.ds == pd.Timestamp(ds)]
    agg = d.groupby("feature")["shap"].sum()
    base = agg.pop("__base__")
    top_f = agg.abs().sort_values(ascending=False).index[:top]
    rest = agg.drop(top_f).sum()
    tab = agg[top_f].sort_values(key=np.abs, ascending=False).rename("shap").to_frame()
    if abs(rest) > 0:
        tab.loc["otras"] = rest
    tab.loc["__base__"] = base
    tab.loc["= pronóstico"] = base + agg.sum()
    return tab


def global_importance(ml: GlobalMLForecaster, sample: int = 20_000, seed: int = 0) -> pd.Series:
    """Importancia global = media |SHAP| sobre (una muestra de) la matriz de entrenamiento."""
    X = ml.train_X_
    if len(X) > sample:
        X = X.sample(sample, random_state=seed)
    sv, _ = _contribs(ml, X)
    return (
        pd.Series(np.abs(sv).mean(axis=0), index=ml.feature_names)
        .sort_values(ascending=False)
        .rename("mean_abs_shap")
    )
