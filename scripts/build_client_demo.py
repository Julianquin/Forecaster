"""Genera los datos del prototipo del portal del cliente, uno por fuente de ventas REALES:

    .venv/bin/python scripts/build_client_demo.py            # todas las fuentes
    .venv/bin/python scripts/build_client_demo.py m5         # una sola

| Fuente | Granularidad | "Hoy" | Horizonte | Simulador |
|---|---|---|---|---|
| favorita | 6 tiendas × 12 familias, diario (Ecuador) | 2017-07-30 | 16 días | promociones |
| m5 | 10 tiendas × 7 departamentos, diario (EE.UU.) | 2016-04-24 | 28 días | precio |
| walmart | 6 tiendas × 12 deptos, semanal en USD (EE.UU.) | 2012-08-31 | 8 semanas | descuentos |

En las tres, las ventas reales del horizonte existen y se usan solo para el modo demo
("ver lo que realmente pasó"); la validación honesta usa el periodo anterior a "hoy".
El inventario es simulado (en un cliente real viene de su ERP).
Salida: app/prototype/demo_data_<fuente>.json + app/prototype/sources.json
"""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster
from forecaster.core.regressors import make_regressor
from forecaster.data.calendar import calendar_frame
from forecaster.data.features import add_store_promo_share
from forecaster.explain.advanced import grouped_shap
from forecaster.explain.shap_explain import explain_forecast, waterfall
from forecaster.usecases.anomalies import AnomalyConfig, retail_alerts
from forecaster.usecases.demand import run_demand_pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "app" / "prototype"
HIST_POINTS = 84

COMMON_DRIVERS = {
    "dayofweek": "Día de la semana", "month": "Temporada (mes)", "day": "Día del mes",
    "weekofyear": "Semana del año", "rolling_mean_7": "Ventas última semana",
    "rolling_mean_28": "Ventas último mes", "rolling_mean_4": "Ventas último mes",
    "rolling_mean_13": "Ventas último trimestre", "lag1": "Último periodo",
    "lag2": "Hace 2 periodos", "lag4": "Hace 4 periodos", "lag7": "Hace 1 semana",
    "lag14": "Hace 2 semanas", "lag28": "Hace 4 semanas", "lag52": "Mismo periodo del año pasado",
    "lag364": "Mismo día del año pasado", "item": "Tipo de familia", "store": "Tienda",
    "otras": "Otros factores",
}


@dataclass
class Spec:
    key: str
    label: str
    client: str
    source: str
    today: pd.Timestamp
    h: int
    freq: str
    season: int
    period: str  # "día" | "semana"
    periods: str  # "días" | "semanas"
    unit: str  # "unidades" | "USD"
    stores: dict
    items: dict
    lead: dict  # tienda -> periodos hasta el despacho
    cover: list  # opciones de cobertura (periodos)
    exog: list
    lags: tuple
    rolling: tuple
    date_features: tuple
    drivers: dict
    sim: dict  # col, label, levels, fmt, title, question, note
    sim_apply: Callable[[pd.DataFrame, float], pd.DataFrame]
    sim_plan: Callable[[pd.DataFrame], float]
    alert_explain: tuple
    alert_zero: float
    base_window: int  # "método actual": promedio de las últimas N observaciones
    markers: Callable[[pd.DataFrame], list] = field(default=lambda d: [])
    case_note: str = ""
    monotone: dict = field(default_factory=dict)  # p.ej. {"price_index": -1}


# ============================================================================ fuentes
def favorita() -> tuple[pd.DataFrame, Spec]:
    from forecaster.data.loaders import load_favorita

    stores = {"44": "Quito · Norte", "3": "Quito · Centro", "51": "Guayaquil · Norte",
              "24": "Guayaquil · Sur", "50": "Ambato", "39": "Cuenca"}
    city = {"44": "Quito", "3": "Quito", "51": "Guayaquil", "24": "Guayaquil", "50": "Ambato",
            "39": "Cuenca"}
    items = {"GROCERY I": "Abarrotes", "BEVERAGES": "Bebidas", "PRODUCE": "Frutas y verduras",
             "CLEANING": "Limpieza", "DAIRY": "Lácteos", "BREAD/BAKERY": "Panadería",
             "POULTRY": "Pollo", "MEATS": "Carnes", "PERSONAL CARE": "Cuidado personal",
             "LIQUOR,WINE,BEER": "Licores", "SCHOOL AND OFFICE SUPPLIES": "Útiles escolares",
             "HOME APPLIANCES": "Electrodomésticos"}
    today, h = pd.Timestamp("2017-07-30"), 16
    df = load_favorita(stores=list(stores), families=list(items), start="2015-06-01")
    df = df[df.ds <= today + pd.Timedelta(days=h)].rename(
        columns={"promo_share": "promo", "family": "item"})
    df = df.merge(calendar_frame(df.ds, holidays_flag=False, prima=False), on="ds", how="left")
    df = add_store_promo_share(df)
    m = df[df.ds <= today].groupby("unique_id")["promo"].mean()
    df["promo_alta"] = ((df.promo > 1.5 * df.unique_id.map(m)) & (df.promo > 0.05)).astype(int)

    def apply(X, lv):
        X = X.copy()
        X["promo"] = lv
        return add_store_promo_share(X.drop(columns="store_promo_share"))

    def markers(fut):
        days = fut.drop_duplicates("ds").sort_values("ds").reset_index(drop=True)
        out = []
        for i, r_ in days.iterrows():
            if r_.festivo:
                out.append({"i": int(i), "t": "Festivo"})
            elif r_.ds.day == 15 or r_.ds.is_month_end:
                out.append({"i": int(i), "t": "Quincena"})
        return out

    spec = Spec(
        key="favorita", label="Favorita · supermercados Ecuador (diario)",
        client="Cadena de supermercados · Ecuador",
        source="Corporación Favorita Grocery Sales Forecasting (Kaggle, 2017): ventas reales por "
               "tienda y familia. Inventario simulado.",
        today=today, h=h, freq="D", season=7, period="día", periods="días", unit="unidades",
        stores=stores, items=items,
        lead={s: {"Quito": 2, "Guayaquil": 3, "Ambato": 3, "Cuenca": 4}[city[s]] for s in stores},
        cover=[7, 14], exog=["promo", "store_promo_share", "festivo", "quincena"],
        lags=(1, 7, 14, 28, 364), rolling=(7, 28), date_features=("dayofweek", "month", "day"),
        drivers={"promo": "Promociones de la familia",
                 "store_promo_share": "Promociones en la tienda",
                 "festivo": "Festivo nacional", "quincena": "Quincena / fin de mes"},
        sim={"col": "promo", "label": "Productos de la familia en promoción",
             "levels": [0.0, 0.05, 0.10, 0.20, 0.30, 0.50], "fmt": "pct",
             "title": "Simulador de promociones",
             "question": "¿Cuánto vendo si pongo en promoción una parte de los productos de la "
                         "familia?",
             "note": "Efecto estimado con el modelo global entrenado en 2 años de ventas y "
                     "promociones de la cadena."},
        sim_apply=apply, sim_plan=lambda g: float(g.promo.mean()),
        alert_explain=("festivo", "quincena", "promo_alta"), alert_zero=20, base_window=28,
        markers=markers,
        case_note="Útiles escolares en Quito Norte tuvo el 98% de la familia en promoción por "
                  "inicio de clases: una campaña sin precedente en la historia, que ningún modelo "
                  "podía anticipar sin conocerla.",
    )
    return df, spec


def m5() -> tuple[pd.DataFrame, Spec]:
    import duckdb

    from forecaster.data.loaders import INTERIM

    path = str(INTERIM / "m5" / "m5_long.parquet").replace("'", "''")
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    # Nivel PRODUCTO: el precio promedio de un departamento casi no varía y el modelo no
    # aprende elasticidad (ver EXP-006). 3 tiendas (una por estado) × 24 productos top.
    stores_sel = ("CA_1", "TX_1", "WI_1")
    top = con.execute(f"""
      SELECT item FROM '{path}' WHERE store IN {stores_sel} AND ds >= DATE '2015-01-01'
      GROUP BY item ORDER BY SUM(y) DESC LIMIT 24""").df()["item"].tolist()
    df = con.execute(f"""
      SELECT store, item, dept, ds, y, event, event_type, snap,
             price / median(price) OVER (PARTITION BY store, item) AS price_index
      FROM '{path}'
      WHERE store IN {stores_sel} AND item IN ({",".join(f"'{i}'" for i in top)})
        AND ds >= DATE '2014-01-01'
      ORDER BY store, item, ds""").df()
    df["ds"] = pd.to_datetime(df["ds"])
    df["unique_id"] = df["store"] + "/" + df["item"]
    df["price_index"] = (df.groupby("unique_id")["price_index"]
                         .transform(lambda s: s.ffill().bfill()).fillna(1.0))
    today, h = pd.Timestamp("2016-04-24"), 28
    st_names = {"CA": "California", "TX": "Texas", "WI": "Wisconsin"}
    stores = {s: f"{st_names[s[:2]]} {s[-1]}" for s in stores_sel}
    dept_es = {"FOODS_1": "Alimentos 1", "FOODS_2": "Alimentos 2", "FOODS_3": "Alimentos 3",
               "HOBBIES_1": "Pasatiempos 1", "HOBBIES_2": "Pasatiempos 2",
               "HOUSEHOLD_1": "Hogar 1", "HOUSEHOLD_2": "Hogar 2"}
    items = {i: f"Producto {i.rsplit('_', 1)[1]} · {dept_es[i.rsplit('_', 1)[0]]}" for i in top}
    ev_es = {"Sporting": "Evento deportivo", "Cultural": "Fecha cultural",
             "National": "Festivo nacional", "Religious": "Fecha religiosa"}

    def apply(X, lv):
        X = X.copy()
        X["price_index"] = X["price_index"] * (1 + lv)
        return X

    def markers(fut):
        days = fut.drop_duplicates("ds").sort_values("ds").reset_index(drop=True)
        return [{"i": int(i), "t": ev_es.get(r_.event_type, "Evento")}
                for i, r_ in days.iterrows() if r_.event]

    spec = Spec(
        key="m5", label="M5 · Walmart EE.UU. por producto, con precios (diario)",
        client="Cadena de hipermercados · EE.UU.",
        source="M5 Forecasting (Kaggle, 2020): ventas reales de Walmart por tienda y "
               "producto, con precios. Productos anonimizados en la fuente. Inventario simulado.",
        today=today, h=h, freq="D", season=7, period="día", periods="días", unit="unidades",
        stores=stores, items=items, lead={s: 2 if s.startswith("CA") else 3 for s in stores},
        cover=[7, 14], exog=["price_index", "snap", "event"], lags=(1, 7, 14, 28, 364),
        rolling=(7, 28), date_features=("dayofweek", "month", "day"),
        drivers={"price_index": "Precio", "snap": "Subsidio SNAP", "event": "Evento / festivo"},
        sim={"col": "price_index", "label": "Cambio de precio del producto",
             "levels": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3], "fmt": "chg",
             "title": "Simulador de precios",
             "question": "¿Cuánto vendo si subo o bajo el precio del producto?",
             "note": "Elasticidad aprendida con 2 años de precios reales, con la regla de negocio "
                     "de que subir el precio nunca aumenta la demanda. Cambios mayores al 15% casi "
                     "no aparecen en la historia: son extrapolación."},
        sim_apply=apply, sim_plan=lambda g: 0.0,
        alert_explain=("event", "snap"), alert_zero=20, base_window=28, markers=markers,
        monotone={"price_index": -1},
    )
    cols = ["unique_id", "ds", "y", "store", "item", "price_index", "snap", "event", "event_type"]
    return df[cols], spec


def walmart() -> tuple[pd.DataFrame, Spec]:
    from forecaster.data.loaders import load_walmart

    w = load_walmart()
    tot = w.groupby(["store", "store_type"]).y.sum().reset_index()
    sel = (tot.sort_values("y", ascending=False).groupby("store_type").head(2)
           .sort_values(["store_type", "y"], ascending=[True, False]))
    stores = {r_.store: f"Tienda {r_.store} (tipo {r_.store_type})" for r_ in sel.itertuples()}
    w = w[w.store.isin(stores)]
    cnt = w.groupby("dept").store.nunique()
    depts = (w[w.dept.isin(cnt[cnt == len(stores)].index)].groupby("dept").y.sum()
             .sort_values(ascending=False).head(12).index)
    items = {d: f"Departamento {d}" for d in sorted(depts, key=int)}
    w = w[w.dept.isin(items)].rename(columns={"dept": "item"})
    store_ex = (w.groupby(["store", "ds"])[["holiday", "markdown_total", "Temperature",
                                             "Fuel_Price"]].max().reset_index())
    idx = pd.date_range(w.ds.min(), w.ds.max(), freq="W-FRI")
    grid = []
    for uid in w.unique_id.unique():  # grilla semanal completa: semana faltante = 0 ventas
        store, item = uid.split("/")
        g = w[w.unique_id == uid].set_index("ds")[["y"]].reindex(idx).fillna(0).clip(lower=0)
        grid.append(g.rename_axis("ds").reset_index().assign(unique_id=uid, store=store,
                                                              item=item))
    w = pd.concat(grid, ignore_index=True).merge(store_ex, on=["store", "ds"], how="left")
    w = w.sort_values(["unique_id", "ds"])
    for c in ["holiday", "markdown_total", "Temperature", "Fuel_Price"]:
        w[c] = w.groupby("unique_id")[c].transform(lambda s: s.ffill().bfill())
    w["markdown_k"] = w["markdown_total"].fillna(0) / 1000
    w["holiday"] = w["holiday"].fillna(0).astype(int)
    today, h = pd.Timestamp("2012-08-31"), 8
    hol_name = {9: "Labor Day", 11: "Thanksgiving", 12: "Navidad", 2: "Super Bowl"}

    def apply(X, lv):
        X = X.copy()
        X["markdown_k"] = lv
        return X

    def markers(fut):
        days = fut.drop_duplicates("ds").sort_values("ds").reset_index(drop=True)
        return [{"i": int(i), "t": hol_name.get(r_.ds.month, "Festivo")}
                for i, r_ in days.iterrows() if r_.holiday]

    spec = Spec(
        key="walmart", label="Walmart 2014 · tiendas EE.UU. (semanal, USD)",
        client="Cadena de tiendas por departamento · EE.UU.",
        source="Walmart Recruiting Store Sales Forecasting (Kaggle, 2014): ventas semanales "
               "reales en USD por tienda y departamento, con descuentos (markdowns). "
               "Inventario simulado.",
        today=today, h=h, freq="W-FRI", season=52, period="semana", periods="semanas",
        unit="USD", stores=stores, items=items, lead={s: 1 for s in stores}, cover=[1, 2],
        exog=["holiday", "markdown_k", "Temperature", "Fuel_Price"], lags=(1, 2, 4, 52),
        rolling=(4, 13), date_features=("weekofyear", "month"),
        drivers={"holiday": "Semana festiva", "markdown_k": "Descuentos (markdowns)",
                 "Temperature": "Temperatura", "Fuel_Price": "Precio del combustible"},
        sim={"col": "markdown_k", "label": "Descuentos semanales de la tienda (miles de USD)",
             "levels": [0.0, 5.0, 10.0, 20.0, 40.0, 60.0], "fmt": "usdk",
             "title": "Simulador de descuentos",
             "question": "¿Cuánto vendo si invierto más en descuentos (markdowns) en la tienda?",
             "note": "Los descuentos solo se registran desde nov-2011: el efecto se estima con "
                     "cerca de 1 año de historia y es menos confiable."},
        sim_apply=apply, sim_plan=lambda g: float(g.markdown_k.mean()),
        alert_explain=("holiday",), alert_zero=500, base_window=4, markers=markers,
    )
    cols = ["unique_id", "ds", "y", "store", "item", "holiday", "markdown_k", "Temperature",
            "Fuel_Price"]
    return w[cols], spec


SOURCES = {"favorita": favorita, "m5": m5, "walmart": walmart}


# ============================================================================ común
def r(x, n=1):
    return [round(float(v), n) for v in x]


def wape(f, y):
    return float((f - y).abs().sum() / y.sum() * 100) if y.sum() else None


def pipeline(sp: Spec, hist, fut, n_windows=3):
    return run_demand_pipeline(
        hist, h=sp.h, X_future=fut, n_windows=n_windows, ml_lags=sp.lags,
        ml_model=make_regressor("lgbm_tweedie"), freq=sp.freq, season_length=sp.season,
        exog=sp.exog, date_features=sp.date_features, rolling_windows=sp.rolling,
        ml_monotone=sp.monotone)


def build(key: str) -> dict:
    df, sp = SOURCES[key]()
    rng = np.random.default_rng(7)
    step = pd.tseries.frequencies.to_offset(sp.freq)
    df = df[df.ds <= sp.today + sp.h * step]
    hist, fut_full = df[df.ds <= sp.today], df[df.ds > sp.today]
    fut = fut_full.drop(columns="y")
    print(f"[{key}] {hist.unique_id.nunique()} series · pipeline…", flush=True)
    res = pipeline(sp, hist, fut)
    fc, best = res["forecast"], res["best_model"]
    classes = res["classes"].set_index("unique_id")["demand_class"]

    print(f"[{key}] validación honesta del periodo anterior…", flush=True)
    prev_cut = sp.today - sp.h * step
    ph, pf = hist[hist.ds <= prev_cut], hist[hist.ds > prev_cut]
    pm = pf[["unique_id", "ds", "y"]].merge(
        pipeline(sp, ph, pf.drop(columns="y"))["forecast"], on=["unique_id", "ds"])
    base = ph.groupby("unique_id").y.apply(lambda s: s.tail(sp.base_window).mean())
    pm["base"] = pm.unique_id.map(base)
    last = {"start": str((prev_cut + step).date()), "end": str(sp.today.date()),
            "wape": round(wape(pm.forecast, pm.y), 1), "wape_base": round(wape(pm.base, pm.y), 1),
            "bias": round(float((pm.forecast.sum() / pm.y.sum() - 1) * 100), 1),
            "coverage80": round(float(((pm.y >= pm["forecast-lo-80"])
                                       & (pm.y <= pm["forecast-hi-80"])).mean() * 100), 1)}
    per = {u: (wape(g.forecast, g.y), wape(g.base, g.y)) for u, g in pm.groupby("unique_id")}
    print(f"[{key}] periodo anterior: {last}", flush=True)

    print(f"[{key}] explicación + simulador…", flush=True)
    ml = GlobalMLForecaster(model=make_regressor("lgbm_tweedie"), freq=sp.freq, lags=sp.lags,
                            rolling_windows=sp.rolling, date_features=sp.date_features,
                            exog=sp.exog, static=["item", "store"], alias="f",
                            monotone=sp.monotone).fit(hist)
    Xf = fut.copy()
    base_fc = ml.predict(sp.h, X_df=Xf[["unique_id", "ds", *sp.exog]])
    shap_long = explain_forecast(ml)
    groups = grouped_shap(shap_long)
    curves = {lv: ml.predict(sp.h, X_df=sp.sim_apply(Xf, lv)[["unique_id", "ds", *sp.exog]])
              .groupby("unique_id")["f"].sum() for lv in sp.sim["levels"]}
    base_tot = base_fc.groupby("unique_id")["f"].sum()
    names = COMMON_DRIVERS | sp.drivers

    print(f"[{key}] alertas…", flush=True)
    span = pd.Timedelta(days=180 if sp.freq == "D" else 7 * 104)
    recent = hist[hist.ds > sp.today - span]
    alerts = retail_alerts(
        recent, AnomalyConfig(level=99.9, min_history=min(60, recent.ds.nunique() // 2)),
        since=sp.today - pd.Timedelta(days=42), explain_cols=sp.alert_explain,
        min_expected_zero=sp.alert_zero, season_length=sp.season)

    series = []
    for uid, g in fc.groupby("unique_id"):
        store, item = uid.split("/", 1)
        if store not in sp.stores or item not in sp.items:
            continue
        h_ = hist[hist.unique_id == uid].tail(HIST_POINTS)
        wf = waterfall(shap_long, uid, top=5)
        drivers = [{"name": names.get(k, k), "units": round(float(v), 1)}
                   for k, v in wf["shap"].items() if k not in ("__base__", "= pronóstico")]
        lead = sp.lead[store]
        f_cover = g["forecast"].iloc[: lead + sp.cover[0]].sum()
        pw, pb = per.get(uid, (None, None))
        series.append({
            "id": uid, "store": store, "item": item,
            "hist_y": r(h_.y, 0),
            "actual": r(fut_full[fut_full.unique_id == uid].sort_values("ds").y, 0),
            "fc": r(g["forecast"]), "lo80": r(g["forecast-lo-80"]), "hi80": r(g["forecast-hi-80"]),
            "lo95": r(g["forecast-lo-95"]), "hi95": r(g["forecast-hi-95"]),
            "model": best[uid], "klass": classes.get(uid, "smooth"),
            "wape": None if pw is None else round(pw, 1),
            "wape_base": None if pb is None else round(pb, 1),
            "groups": {k: float(v) for k, v in groups.loc[uid].items()},
            "drivers": drivers,
            "sim_plan": round(sp.sim_plan(fut[fut.unique_id == uid]), 3),
            "sim_curve": [{"x": lv, "units": round(float(curves[lv][uid]), 1)}
                          for lv in sp.sim["levels"]],
            "sim_base_units": round(float(base_tot[uid]), 1),
            "stock": int(max(0, round(f_cover * rng.uniform(0.25, 1.3)))),
            "lead": lead,
        })

    out = {
        "key": key, "label": sp.label, "client": sp.client, "source": sp.source,
        "today": str(sp.today.date()), "h": sp.h, "freq": sp.freq, "unit": sp.unit,
        "period": sp.period, "periods": sp.periods, "cover": sp.cover,
        "hist_dates": [str(pd.Timestamp(d).date())
                       for d in sorted(hist.ds.unique())[-HIST_POINTS:]],
        "fc_dates": [str(pd.Timestamp(d).date()) for d in sorted(fut.ds.unique())],
        "markers": sp.markers(fut), "items": sp.items, "stores": sp.stores,
        "sim": sp.sim, "case_note": sp.case_note, "last_period": last, "series": series,
        "alerts": [{"id": a.unique_id, "ds": str(pd.Timestamp(a.ds).date()), "y": float(a.y),
                    "expected": round(float(a.expected), 1), "kind": a.kind, "reason": a.reason}
                   for a in alerts.itertuples()
                   if a.unique_id.split("/", 1)[0] in sp.stores
                   and a.unique_id.split("/", 1)[1] in sp.items],
        "health": {"n_series": int(hist.unique_id.nunique()), "n_rows": int(len(hist)),
                   "start": str(hist.ds.min().date()), "end": str(hist.ds.max().date()),
                   "zero_days": int((hist.y == 0).sum()),
                   "intermittent": int((classes != "smooth").sum())},
    }
    p = OUTDIR / f"demo_data_{key}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"✓ {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.0f} KB, {len(series)} series, "
          f"{len(out['alerts'])} alertas)", flush=True)
    return {"key": key, "label": sp.label, "file": p.name}


def main():
    keys = sys.argv[1:] or list(SOURCES)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    idx_path = OUTDIR / "sources.json"
    idx = {s["key"]: s for s in json.loads(idx_path.read_text())} if idx_path.exists() else {}
    for k in keys:
        idx[k] = build(k)
    idx_path.write_text(json.dumps([idx[k] for k in SOURCES if k in idx], ensure_ascii=False))


if __name__ == "__main__":
    main()
