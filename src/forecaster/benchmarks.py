"""Benchmarks reproducibles sobre datasets públicos. Resultados -> reports/benchmarks/.

M4: evaluación estándar con sMAPE y MASE (escala = naive estacional in-sample con la
estacionalidad oficial de cada frecuencia), sobre el conjunto de test oficial.
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from forecaster.config import resolve_path
from forecaster.core.metrics import mase, smape
from forecaster.engines import get_local_engine, nixtla_available


def _save(df: pd.DataFrame, name: str) -> str:
    out = resolve_path("reports/benchmarks")
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}_{datetime.now():%Y-%m-%d_%H%M}.csv"
    df.to_csv(p)
    return str(p)


def m4_scores(
    fc: pd.DataFrame, test: pd.DataFrame, train: pd.DataFrame, models: list[str], m: int
) -> pd.DataFrame:
    merged = test.merge(fc, on=["unique_id", "ds"], how="left")
    rows = []
    for uid, g in merged.groupby("unique_id"):
        ytr = train.loc[train.unique_id == uid, "y"].to_numpy()
        for mdl in models:
            rows.append(
                {
                    "unique_id": uid,
                    "model": mdl,
                    "smape": smape(g.y.to_numpy(), g[mdl].to_numpy()),
                    "mase": mase(g.y.to_numpy(), g[mdl].to_numpy(), ytr, max(m, 1)),
                }
            )
    return pd.DataFrame(rows)


def run_m4(
    group: str = "Hourly",
    n_series: int | None = None,
    models=("Naive", "SeasonalNaive", "Theta", "AutoETS"),
    engines=None,
    seed: int = 0,
) -> pd.DataFrame:
    from forecaster.data.loaders import load_m4

    train, test, h, m = load_m4(group, n_series=n_series, seed=seed)
    engines = engines or (["native", "nixtla"] if nixtla_available() else ["native"])
    tables = []
    for eng_name in engines:
        eng = get_local_engine(
            list(models), freq=1, season_length=m, engine=eng_name, nonnegative=False
        )
        t = time.time()
        fc = eng.forecast(train, h=h)
        secs = time.time() - t
        sc = m4_scores(fc, test, train, list(models), m)
        agg = sc.groupby("model")[["smape", "mase"]].mean()
        tables.append(agg.assign(engine=eng_name, seconds=round(secs, 1)).reset_index())
    res = pd.concat(tables, ignore_index=True)
    res["group"], res["n_series"] = group, train.unique_id.nunique()
    _save(res, f"m4_{group.lower()}")
    return res


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    piv = res.pivot_table(index="model", columns="engine", values=["smape", "mase"])
    return piv.round(3).sort_values(("smape", piv["smape"].columns[0]))


# ============================================================================ M5
def _rmsse(y, f, y_train):
    """RMSSE (métrica oficial M5): escala = MSE del naive de 1 paso desde la primera venta."""
    nz = np.flatnonzero(y_train)
    ytr = y_train[nz[0] :] if len(nz) else y_train
    scale = np.mean(np.diff(ytr) ** 2) if len(ytr) > 1 else np.nan
    return float(np.sqrt(np.mean((y - f) ** 2) / scale)) if scale else np.nan


def run_m5(
    stores=("CA_1",),
    start: str = "2014-01-01",
    h: int = 28,
    local_models=("SeasonalNaive", "WindowAverage", "CrostonSBA", "TSB", "AutoETS"),
    use_ml: bool = True,
) -> dict:
    """Holdout oficial de M5 (últimos 28 días: 2016-04-25 -> 2016-05-22).

    Métricas: WAPE agregado (sum|e| / sum y sobre todas las series, robusto con ceros),
    RMSSE medio por serie y sesgo. Modelo global con price_index, SNAP, eventos y calendario.
    """
    from forecaster.core import GlobalMLForecaster
    from forecaster.data.features import add_price_index
    from forecaster.data.loaders import load_m5
    from forecaster.usecases.intermittent import classify_demand

    df = load_m5(stores=list(stores), start=start)
    cutoff = df.ds.max() - pd.Timedelta(days=h)
    train, test = df[df.ds <= cutoff], df[df.ds > cutoff]
    # series sin historia suficiente o que nacen en el test no se evalúan
    ok = train.groupby("unique_id").size()
    ok = ok[ok >= 4 * h].index
    train, test = train[train.unique_id.isin(ok)], test[test.unique_id.isin(ok)]
    classes = classify_demand(train)

    times, fcs = {}, []
    t = time.time()
    eng = get_local_engine(list(local_models))
    fcs.append(eng.forecast(train[["unique_id", "ds", "y"]], h=h))
    times["local"] = round(time.time() - t, 1)
    if use_ml:
        t = time.time()
        tr, ref = add_price_index(train)
        te, _ = add_price_index(test, ref)
        exog = ["price_index", "snap", "event"]
        ml = GlobalMLForecaster(
            lags=(1, 7, 14, 28),
            rolling_windows=(7, 28),
            date_features=("dayofweek", "month", "day"),
            exog=exog,
            static=["dept"],
            alias="LightGBM",
        )
        ml.fit(tr)
        fcs.append(ml.predict(h, X_df=te[["unique_id", "ds"] + exog]))
        times["LightGBM"] = round(time.time() - t, 1)
    fc = fcs[0]
    for extra in fcs[1:]:
        fc = fc.merge(extra, on=["unique_id", "ds"])
    models = [c for c in fc.columns if c not in ("unique_id", "ds")]
    m = test[["unique_id", "ds", "y"]].merge(fc, on=["unique_id", "ds"])
    rows = []
    for mdl in models:
        e = m[mdl] - m["y"]
        rows.append(
            {
                "model": mdl,
                "wape_global": e.abs().sum() / m.y.sum() * 100,
                "bias_%": e.sum() / m.y.sum() * 100,
            }
        )
    board = pd.DataFrame(rows).set_index("model")
    ytr = {u: g.y.to_numpy() for u, g in train.groupby("unique_id")}
    rm = []
    for uid, g in m.groupby("unique_id"):
        for mdl in models:
            rm.append((mdl, _rmsse(g.y.to_numpy(), g[mdl].to_numpy(), ytr[uid])))
    board["rmsse_mean"] = pd.DataFrame(rm, columns=["model", "r"]).groupby("model").r.mean()
    board = board.sort_values("wape_global").round(3)
    _save(board.assign(stores=",".join(stores), n_series=len(ok)), "m5")
    return {
        "board": board,
        "classes": classes.demand_class.value_counts(),
        "times": times,
        "n_series": len(ok),
        "forecast": fc,
        "test": test,
    }
