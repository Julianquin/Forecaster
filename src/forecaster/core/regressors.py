"""Catálogo de regresores para los modelos globales (familia B), estilo mlforecast.

    make_regressor("lgbm_tweedie", device="auto")

Los opcionales (xgboost, catboost) se importan solo si se piden. GPU: xgboost y catboost
la usan si device resuelve a 'cuda'; LightGBM de pip y scikit-learn son solo CPU.
"""

from __future__ import annotations

from forecaster.core.device import gbm_device_params, resolve_device


def _lgbm(**kw):
    import lightgbm as lgb

    base = dict(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        verbosity=-1,
    )
    return lgb.LGBMRegressor(**(base | kw))


def _xgb(device, **kw):
    import xgboost as xgb

    base = dict(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        enable_categorical=True,
        tree_method="hist",
    )
    return xgb.XGBRegressor(**(base | gbm_device_params("xgboost", device) | kw))


def _cat(device, **kw):
    from catboost import CatBoostRegressor

    base = dict(iterations=600, learning_rate=0.05, depth=8, verbose=0)
    return CatBoostRegressor(**(base | gbm_device_params("catboost", device) | kw))


def _sk(name, **kw):
    from sklearn import ensemble, linear_model, neighbors, neural_network
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    est = {
        "hist_gb": lambda: ensemble.HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, categorical_features="from_dtype", **kw
        ),
        "random_forest": lambda: ensemble.RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, **kw
        ),
        "extra_trees": lambda: ensemble.ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, **kw
        ),
        "ridge": lambda: linear_model.Ridge(alpha=kw.pop("alpha", 1.0), **kw),
        "lasso": lambda: linear_model.Lasso(alpha=kw.pop("alpha", 1e-3), max_iter=5000, **kw),
        "elasticnet": lambda: linear_model.ElasticNet(
            alpha=kw.pop("alpha", 1e-3), l1_ratio=0.5, max_iter=5000, **kw
        ),
        "knn": lambda: neighbors.KNeighborsRegressor(
            n_neighbors=kw.pop("n_neighbors", 20), weights="distance", **kw
        ),
        "mlp": lambda: neural_network.MLPRegressor(
            hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, **kw
        ),
        "poisson_glm": lambda: linear_model.PoissonRegressor(alpha=1e-3, max_iter=500, **kw),
        "tweedie_glm": lambda: linear_model.TweedieRegressor(
            power=1.3, link="log", alpha=1e-3, max_iter=500, **kw
        ),
    }[name]()
    if name == "hist_gb":  # maneja categorías y NaN de forma nativa
        return est
    # el resto de sklearn no acepta categorías ni NaN: one-hot + imputación (+ escalado)
    pre = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_include="category")),
        (
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            make_column_selector(dtype_exclude="category"),
        ),
    )
    return make_pipeline(pre, est)


REGRESSORS = {
    # nombre: (constructor, descripción, ¿GPU?)
    "lgbm": (lambda d, **k: _lgbm(**k), "LightGBM, pérdida L2", False),
    "lgbm_tweedie": (
        lambda d, **k: _lgbm(objective="tweedie", tweedie_variance_power=1.1, **k),
        "LightGBM Tweedie: demanda intermitente / con ceros",
        False,
    ),
    "lgbm_poisson": (lambda d, **k: _lgbm(objective="poisson", **k), "LightGBM Poisson", False),
    "lgbm_q50": (
        lambda d, **k: _lgbm(objective="quantile", alpha=0.5, **k),
        "LightGBM mediana (robusto a picos)",
        False,
    ),
    "xgboost": (lambda d, **k: _xgb(d, **k), "XGBoost (extra [boost])", True),
    "xgboost_tweedie": (
        lambda d, **k: _xgb(d, objective="reg:tweedie", tweedie_variance_power=1.1, **k),
        "XGBoost Tweedie: demanda con ceros (GPU con device=cuda)",
        True,
    ),
    "catboost": (lambda d, **k: _cat(d, **k), "CatBoost (extra [boost])", True),
    "hist_gb": (lambda d, **k: _sk("hist_gb", **k), "HistGradientBoosting (sklearn)", False),
    "random_forest": (lambda d, **k: _sk("random_forest", **k), "Random Forest", False),
    "extra_trees": (lambda d, **k: _sk("extra_trees", **k), "Extra Trees", False),
    "ridge": (lambda d, **k: _sk("ridge", **k), "Ridge", False),
    "lasso": (lambda d, **k: _sk("lasso", **k), "Lasso", False),
    "elasticnet": (lambda d, **k: _sk("elasticnet", **k), "ElasticNet", False),
    "knn": (lambda d, **k: _sk("knn", **k), "K vecinos", False),
    "mlp": (lambda d, **k: _sk("mlp", **k), "Perceptrón multicapa (sklearn)", False),
    "poisson_glm": (lambda d, **k: _sk("poisson_glm", **k), "GLM Poisson", False),
    "tweedie_glm": (lambda d, **k: _sk("tweedie_glm", **k), "GLM Tweedie", False),
}


def make_regressor(name: str, device: str = "auto", **params):
    if name not in REGRESSORS:
        raise KeyError(f"Regresor '{name}' no existe. Disponibles: {sorted(REGRESSORS)}")
    return REGRESSORS[name][0](resolve_device(device), **params)
