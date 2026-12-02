"""Caso de uso: Forecasting Demand — el pipeline "auto" que se vende al cliente.

1. Valida datos y clasifica series (smooth / erratic / intermittent / lumpy).
2. Backtest de modelos locales adecuados a cada clase + modelo global ML con exógenas.
3. Elige el mejor modelo POR SERIE según la métrica de negocio (WAPE por defecto).
4. Pronostica con intervalos conformales y devuelve el ganador por serie.
"""

from __future__ import annotations

import pandas as pd

from forecaster.core import GlobalMLForecaster
from forecaster.core.metrics import best_model_per_series, evaluate, leaderboard
from forecaster.data.features import add_price_index, add_store_promo_share, retail_exog
from forecaster.engines import get_local_engine
from forecaster.usecases.intermittent import INTERMITTENT_MODELS, classify_demand

CONTINUOUS_MODELS = ["AutoETS", "Theta", "SeasonalNaive", "WindowAverage"]


def prepare_retail(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    ref = None
    if "price" in df.columns:
        df, ref = add_price_index(df)
    if "promo" in df.columns and "store" in df.columns:
        df = add_store_promo_share(df)
    return df, ref


def run_demand_pipeline(
    df: pd.DataFrame,
    h: int = 28,
    level=(80, 95),
    n_windows: int = 2,
    X_future: pd.DataFrame | None = None,
    use_ml: bool = True,
    static=("item", "store"),
    metric: str = "wape",
    engine: str = "native",
    ml_lags=(1, 7, 14, 28),
    ml_model=None,
    freq="D",
    season_length: int = 7,
    exog: list[str] | None = None,
    date_features=("dayofweek", "month", "day"),
    rolling_windows=(7, 28),
    ml_monotone: dict | None = None,
    selection: str = "global",
) -> dict:
    """df: histórico largo (unique_id, ds, y [+ exógenas]). X_future: exógenas futuras (h pasos).

    Si X_future es None el modelo ML se entrena solo con calendario+rezagos.
    `ml_lags`: incluir 364 captura el mismo periodo del año anterior (temporadas como la
    escolar). `ml_model`: regresor del catálogo, p.ej. make_regressor("lgbm_tweedie").
    `freq`/`season_length`/`date_features`/`rolling_windows` adaptan a datos semanales
    (p.ej. "W-FRI", 52, ("weekofyear", "month"), (4, 13)). `exog` fija las exógenas del
    modelo global (por defecto se detectan las de retail).
    `selection`: "global" (por defecto) usa el modelo global en todas las series y solo cae a un
    modelo local si el global no tiene pronóstico; "best" elige el mejor modelo por serie en
    backtest. EXP-007: "best" se sobreajusta al ruido del backtest y deja ~12% de pronósticos
    planos; "global" tiene menor error (15.6 vs 15.9 WAPE) y mejor cobertura (78.9 vs 75.8%).
    """
    df, price_ref = prepare_retail(df)
    classes = classify_demand(df)
    inter_ids = set(classes.loc[classes.demand_class.isin(["intermittent", "lumpy"]), "unique_id"])
    base = df[["unique_id", "ds", "y"]]

    cvs, fcs = [], []
    groups = [
        (sorted(set(df.unique_id) - inter_ids), CONTINUOUS_MODELS),
        (sorted(inter_ids), INTERMITTENT_MODELS[:4] + ["SeasonalNaive"]),
    ]
    for ids, models in groups:
        if not ids:
            continue
        eng = get_local_engine(models, freq=freq, season_length=season_length, engine=engine)
        part = base[base.unique_id.isin(ids)]
        cvs.append(eng.cross_validation(part, h=h, n_windows=n_windows, step_size=h))
        fcs.append(eng.forecast(part, h=h, level=list(level)))
    cv = pd.concat(cvs, ignore_index=True)
    fc = pd.concat(fcs, ignore_index=True)

    if use_ml:
        if exog is None:
            exog = (
                retail_exog(df)
                if X_future is not None
                else [c for c in ("festivo", "puente", "quincena", "prima") if c in df.columns]
            )
        st = [c for c in static if c in df.columns]
        ml = GlobalMLForecaster(
            model=ml_model,
            freq=freq,
            lags=ml_lags,
            rolling_windows=rolling_windows,
            date_features=date_features,
            exog=exog,
            static=st,
            alias="LightGBM",
            monotone=ml_monotone,
        )
        if X_future is not None:
            X_future = X_future.copy()
            if price_ref is not None and "price" in X_future:
                X_future, _ = add_price_index(X_future, price_ref)
            if "store_promo_share" in exog and "store_promo_share" not in X_future:
                X_future = add_store_promo_share(X_future)
        else:
            from forecaster.data.calendar import future_calendar

            X_future = future_calendar(df.groupby("unique_id")["ds"].max().reset_index(), h)
        cv_ml = ml.cross_validation(df, h=h, n_windows=n_windows, step_size=h)
        cv = cv.merge(cv_ml[["unique_id", "ds", "LightGBM"]], on=["unique_id", "ds"], how="left")
        fc_ml = ml.forecast(df, h=h, X_df=X_future[["unique_id", "ds"] + exog], level=list(level))
        fc = fc.merge(fc_ml, on=["unique_id", "ds"], how="left")

    ev = evaluate(cv, train_df=base)
    ev = ev.dropna(subset=[metric])
    best = best_model_per_series(ev, metric)
    if selection == "global" and use_ml:
        ok = fc.groupby("unique_id")["LightGBM"].apply(lambda s: s.notna().all())
        best = best.copy()
        for uid in ok[ok].index:
            best[uid] = "LightGBM"
    elif selection not in ("global", "best"):
        raise ValueError(f"selection debe ser 'global' o 'best', no {selection!r}")
    final = []
    for uid, g in fc.groupby("unique_id"):
        m = best.get(uid)
        if m is None:  # sin métrica (p.ej. cero ventas en el backtest): respaldo por clase
            prefs = ["CrostonSBA", "TSB"] if uid in inter_ids else ["AutoETS", "WindowAverage"]
            m = next(c for c in [*prefs, "SeasonalNaive"] if c in g.columns)
            best[uid] = m
        cols = {m: "forecast"} | {
            c: c.replace(m, "forecast") for c in g.columns if c.startswith(f"{m}-")
        }
        final.append(g[["unique_id", "ds", *cols]].rename(columns=cols).assign(model=m))
    final = pd.concat(final, ignore_index=True)
    return {
        "classes": classes,
        "cv": cv,
        "evaluation": ev,
        "leaderboard": leaderboard(ev, metric),
        "best_model": best,
        "all_forecasts": fc,
        "forecast": final,
    }
