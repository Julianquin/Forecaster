"""Genera los datos del prototipo del portal del cliente (app/prototype/demo_data.json)
a partir de VENTAS REALES: Corporación Favorita (Ecuador, Kaggle 2017), tienda × familia.

Escenario de la demo: "hoy" es el domingo 2017-07-30; el cliente planea las dos semanas
siguientes (31-jul → 15-ago: fin de mes, festivo nacional del 11-ago, quincena del 15).
Las ventas reales de esas dos semanas existen y se incluyen para mostrar "cómo le fue al
pronóstico" (modo demo). Favorita no publica precios ni inventario: el simulador es de
promociones y el inventario del pedido sugerido es simulado (en un cliente viene del ERP).

Uso: .venv/bin/python scripts/build_client_demo.py   (requiere data/interim/favorita)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster
from forecaster.core.regressors import make_regressor
from forecaster.data.calendar import calendar_frame
from forecaster.data.features import add_store_promo_share
from forecaster.data.loaders import load_favorita
from forecaster.explain.advanced import grouped_shap
from forecaster.explain.shap_explain import explain_forecast, waterfall
from forecaster.usecases.anomalies import AnomalyConfig, retail_alerts
from forecaster.usecases.demand import run_demand_pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "prototype" / "demo_data.json"
TODAY, H, HIST_DAYS = pd.Timestamp("2017-07-30"), 16, 84

STORES = {
    "44": "Quito · Norte",
    "3": "Quito · Centro",
    "51": "Guayaquil · Norte",
    "24": "Guayaquil · Sur",
    "50": "Ambato",
    "39": "Cuenca",
}
STORE_CITY = {
    "44": "Quito",
    "3": "Quito",
    "51": "Guayaquil",
    "24": "Guayaquil",
    "50": "Ambato",
    "39": "Cuenca",
}
FAMILIES = {
    "GROCERY I": "Abarrotes",
    "BEVERAGES": "Bebidas",
    "PRODUCE": "Frutas y verduras",
    "CLEANING": "Limpieza",
    "DAIRY": "Lácteos",
    "BREAD/BAKERY": "Panadería",
    "POULTRY": "Pollo",
    "MEATS": "Carnes",
    "PERSONAL CARE": "Cuidado personal",
    "LIQUOR,WINE,BEER": "Licores",
    "SCHOOL AND OFFICE SUPPLIES": "Útiles escolares",
    "HOME APPLIANCES": "Electrodomésticos",
}
LEAD_TIME = {"Quito": 2, "Guayaquil": 3, "Ambato": 3, "Cuenca": 4}
DRIVER_NAMES = {
    "promo": "Promociones de la familia",
    "store_promo_share": "Promociones en la tienda",
    "festivo": "Festivo nacional",
    "quincena": "Quincena / fin de mes",
    "dayofweek": "Día de la semana",
    "month": "Temporada (mes)",
    "day": "Día del mes",
    "rolling_mean_7": "Ventas última semana",
    "rolling_mean_28": "Ventas último mes",
    "lag1": "Venta de ayer",
    "lag7": "Venta hace 1 semana",
    "lag14": "Venta hace 2 semanas",
    "lag28": "Venta hace 4 semanas",
    "lag364": "Mismo día del año pasado",
    "item": "Tipo de familia",
    "store": "Tienda",
    "otras": "Otros factores",
}
EXOG = ["promo", "store_promo_share", "festivo", "quincena"]
ML_LAGS = (1, 7, 14, 28, 364)  # 364 = mismo día del año anterior (temporada escolar)


def r(x, n=1):
    return [round(float(v), n) for v in x]


def load() -> pd.DataFrame:
    df = load_favorita(stores=list(STORES), families=list(FAMILIES), start="2015-06-01")
    df = df[df.ds <= TODAY + pd.Timedelta(days=H)].rename(
        columns={"promo_share": "promo", "family": "item"}
    )
    cal = calendar_frame(df.ds, holidays_flag=False, prima=False)  # quincena; festivo = Ecuador
    df = df.merge(cal, on="ds", how="left")
    df = add_store_promo_share(df)
    return df[["unique_id", "ds", "y", "store", "item", *EXOG]]


def main():
    rng = np.random.default_rng(7)
    df = load()
    hist, fut_full = df[df.ds <= TODAY], df[df.ds > TODAY]
    fut = fut_full.drop(columns="y")

    print("pipeline de demanda (selección por serie + LightGBM con exógenas)…")
    res = run_demand_pipeline(
        hist,
        h=H,
        X_future=fut,
        n_windows=3,
        ml_lags=ML_LAGS,
        ml_model=make_regressor("lgbm_tweedie"),
    )
    fc, ev, best = res["forecast"], res["evaluation"], res["best_model"]
    classes = res["classes"].set_index("unique_id")["demand_class"]

    print("validación honesta: la quincena pasada (mismo procedimiento, sin ver esos días)…")
    prev_cut = TODAY - pd.Timedelta(days=H)
    ph, pf = hist[hist.ds <= prev_cut], hist[hist.ds > prev_cut]
    pres = run_demand_pipeline(
        ph,
        h=H,
        X_future=pf.drop(columns="y"),
        n_windows=3,
        ml_lags=ML_LAGS,
        ml_model=make_regressor("lgbm_tweedie"),
    )
    pm = pf[["unique_id", "ds", "y"]].merge(pres["forecast"], on=["unique_id", "ds"])
    base28 = ph[ph.ds > prev_cut - pd.Timedelta(days=28)].groupby("unique_id").y.mean()
    pm["base"] = pm.unique_id.map(base28)
    last_period = {
        "start": str((prev_cut + pd.Timedelta(days=1)).date()),
        "end": str(TODAY.date()),
        "wape": round(float((pm.forecast - pm.y).abs().sum() / pm.y.sum() * 100), 1),
        "wape_base": round(float((pm.base - pm.y).abs().sum() / pm.y.sum() * 100), 1),
        "bias": round(float((pm.forecast.sum() / pm.y.sum() - 1) * 100), 1),
        "coverage80": round(
            float(((pm.y >= pm["forecast-lo-80"]) & (pm.y <= pm["forecast-hi-80"])).mean() * 100), 1
        ),
    }
    print("   quincena pasada:", last_period)

    print("explicación + simulador de promociones…")
    ml = GlobalMLForecaster(
        model=make_regressor("lgbm_tweedie"),
        lags=ML_LAGS,
        exog=EXOG,
        static=["item", "store"],
        alias="f",
    ).fit(hist)
    base = ml.predict(H, X_df=fut[["unique_id", "ds", *EXOG]])
    shap_long = explain_forecast(ml)
    groups = grouped_shap(shap_long)
    levels = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    curves = {}
    for lv in levels:
        X = fut[["unique_id", "ds", "store", *EXOG]].copy()
        X["promo"] = lv  # misma intensidad para cada familia (se lee por serie)
        X = add_store_promo_share(X.drop(columns="store_promo_share"))
        p = ml.predict(H, X_df=X[["unique_id", "ds", *EXOG]]).groupby("unique_id")["f"].sum()
        curves[lv] = p
    base_tot = base.groupby("unique_id")["f"].sum()

    print("alertas…")
    recent = hist[hist.ds > TODAY - pd.Timedelta(days=180)].copy()
    m_promo = recent.groupby("unique_id")["promo"].transform("mean")
    recent["promo_alta"] = ((recent.promo > 1.5 * m_promo) & (recent.promo > 0.05)).astype(int)
    alerts = retail_alerts(
        recent,
        AnomalyConfig(level=99.9, min_history=60),
        since=TODAY - pd.Timedelta(days=45),
        explain_cols=("festivo", "quincena", "promo_alta"),
        min_expected_zero=20,
    )

    series = []
    for uid, g in fc.groupby("unique_id"):
        store, fam = uid.split("/", 1)
        h_ = hist[hist.unique_id == uid].tail(HIST_DAYS)
        actual = fut_full[fut_full.unique_id == uid].sort_values("ds").y.to_numpy()
        e = ev[ev.unique_id == uid].set_index("model")
        m = best[uid]
        wf = waterfall(shap_long, uid, top=5)
        drivers = [
            {"name": DRIVER_NAMES.get(k, k), "units": round(float(v), 1)}
            for k, v in wf["shap"].items()
            if k not in ("__base__", "= pronóstico")
        ]
        f_cover = g["forecast"].iloc[: LEAD_TIME[STORE_CITY[store]] + 7].sum()
        promo_now = float(fut[fut.unique_id == uid].promo.mean())
        series.append(
            {
                "id": uid,
                "store": store,
                "item": fam,
                "city": STORE_CITY[store],
                "hist_y": r(h_.y, 0),
                "actual": r(actual, 0),
                "fc": r(g["forecast"]),
                "lo80": r(g["forecast-lo-80"]),
                "hi80": r(g["forecast-hi-80"]),
                "lo95": r(g["forecast-lo-95"]),
                "hi95": r(g["forecast-hi-95"]),
                "model": m,
                "wape": round(float(e.loc[m, "wape"]), 1) if m in e.index else None,
                "wape_base": round(float(e.loc["WindowAverage", "wape"]), 1)
                if "WindowAverage" in e.index
                else None,
                "bias": round(float(e.loc[m, "bias"]), 1) if m in e.index else None,
                "klass": classes.get(uid, "smooth"),
                "groups": {k: float(v) for k, v in groups.loc[uid].items()},
                "drivers": drivers,
                "promo_plan": round(promo_now, 3),
                "promo_curve": [
                    {"promo": lv, "units": round(float(curves[lv][uid]), 1)} for lv in levels
                ],
                "promo_base_units": round(float(base_tot[uid]), 1),
                "stock": int(max(0, round(f_cover * rng.uniform(0.25, 1.3)))),
                "lead": LEAD_TIME[STORE_CITY[store]],
            }
        )

    cal = df[df.ds > TODAY].drop_duplicates("ds").sort_values("ds")
    out = {
        "client": "Cadena de supermercados · datos reales (Favorita, Ecuador)",
        "source": "Corporación Favorita Grocery Sales Forecasting (Kaggle, 2017). Ventas reales "
        "por tienda y familia; inventario simulado.",
        "today": str(TODAY.date()),
        "h": H,
        "unit": "unidades",
        "hist_dates": [str(d.date()) for d in sorted(hist.ds.unique())[-HIST_DAYS:]],
        "fc_dates": [str(d.date()) for d in pd.date_range(TODAY + pd.Timedelta(days=1), periods=H)],
        "calendar": [
            {"ds": str(c.ds.date()), "festivo": int(c.festivo), "quincena": int(c.quincena)}
            for c in cal.itertuples()
        ],
        "items": FAMILIES,
        "stores": STORES,
        "last_period": last_period,
        "series": series,
        "alerts": [
            {
                "id": a.unique_id,
                "ds": str(pd.Timestamp(a.ds).date()),
                "y": float(a.y),
                "expected": round(float(a.expected), 1),
                "kind": a.kind,
                "reason": a.reason,
            }
            for a in alerts.itertuples()
        ],
        "health": {
            "n_series": int(hist.unique_id.nunique()),
            "n_rows": int(len(hist)),
            "start": str(hist.ds.min().date()),
            "end": str(hist.ds.max().date()),
            "zero_days": int((hist.y == 0).sum()),
            "intermittent": int((classes != "smooth").sum()),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(
        f"✓ {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB, {len(series)} series, "
        f"{len(out['alerts'])} alertas)"
    )


if __name__ == "__main__":
    main()
