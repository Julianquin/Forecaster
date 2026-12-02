"""EXP-007 · Estrategia de modelo y bandas: ¿cómo evitar pronósticos planos sin perder precisión?

Compara, en las 3 fuentes del portal y en 2 periodos fuera de muestra (el anterior a "hoy" y el
horizonte real), estas estrategias:

    S1 best_local_or_ml  mejor modelo por serie en backtest (estrategia actual del portal)
    S2 lgbm              LightGBM global (Tweedie) para todas las series
    S3 xgb               XGBoost global (Tweedie) para todas las series
    S4 lgbm+xgb          promedio de los dos globales
    S5 lgbm+bestlocal    promedio LightGBM + mejor modelo local de la serie
    S6 lgbm+xgb+ets      promedio LightGBM + XGBoost + AutoETS
    S7 best_global_ens   mejor por serie entre {S2, S3, S4, S6} (sin modelos locales planos)

Bandas: conformales a partir de los errores de backtest de CADA estrategia (3 ventanas).
Métricas sobre ventas reales: WAPE, sesgo, cobertura 80/95, ancho relativo de la banda 80%
y % de series con pronóstico plano (coef. de variación < 2%).

Uso: .venv/bin/python scripts/exp_model_strategy.py [favorita m5 walmart]
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_client_demo import SOURCES, pipeline  # noqa: E402

from forecaster.config import resolve_path  # noqa: E402
from forecaster.core import GlobalMLForecaster  # noqa: E402
from forecaster.core.intervals import apply_conformal, conformal_scores  # noqa: E402
from forecaster.core.regressors import make_regressor  # noqa: E402

warnings.filterwarnings("ignore")
ML = {"LightGBM", "XGBoost"}


def add_strategies(frame: pd.DataFrame, choice: dict) -> pd.DataFrame:
    """Agrega columnas S1..S7 a un frame (cv o forecast) con columnas por modelo."""
    f = frame.copy()
    locals_ = [c for c in f.columns if c not in ML | {"unique_id", "ds", "cutoff", "y"}
               and "-lo-" not in c and "-hi-" not in c]
    pick = lambda col_by_uid: f.apply(lambda r: r[col_by_uid[r.unique_id]], axis=1)  # noqa: E731
    f["S1"] = pick(choice["S1"])
    f["S2"], f["S3"] = f["LightGBM"], f["XGBoost"]
    f["S4"] = (f["LightGBM"] + f["XGBoost"]) / 2
    f["_bestlocal"] = pick(choice["local"])
    f["S5"] = (f["LightGBM"] + f["_bestlocal"]) / 2
    f["S6"] = (f["LightGBM"] + f["XGBoost"] + f["AutoETS"].fillna(f["LightGBM"])) / 3
    f["S7"] = f.apply(lambda r: r[choice["S7"][r.unique_id]], axis=1)
    return f.drop(columns=[c for c in locals_ if c != "AutoETS"] + ["_bestlocal"],
                  errors="ignore")


def choose(cv: pd.DataFrame) -> dict:
    def wape(g, c):
        return (g[c] - g.y).abs().sum() / max(g.y.sum(), 1e-9)

    models = [c for c in cv.columns if c not in {"unique_id", "ds", "cutoff", "y"}]
    locals_ = [m for m in models if m not in ML]
    s1, loc, s7 = {}, {}, {}
    tmp = cv.copy()
    tmp["S4"] = (tmp.LightGBM + tmp.XGBoost) / 2
    tmp["S6"] = (tmp.LightGBM + tmp.XGBoost + tmp["AutoETS"].fillna(tmp.LightGBM)) / 3
    for uid, g in tmp.groupby("unique_id"):
        sc = {m: wape(g, m) for m in models if g[m].notna().all()}
        s1[uid] = min(sc, key=sc.get)
        lsc = {m: sc[m] for m in locals_ if m in sc}
        loc[uid] = min(lsc, key=lsc.get) if lsc else "LightGBM"
        gsc = {"LightGBM": sc["LightGBM"], "XGBoost": sc["XGBoost"], "S4": wape(g, "S4"),
               "S6": wape(g, "S6")}
        s7[uid] = min(gsc, key=gsc.get)
    return {"S1": s1, "local": loc, "S7": s7}


def run(key: str, period: str) -> pd.DataFrame:
    df, sp = SOURCES[key]()
    step = pd.tseries.frequencies.to_offset(sp.freq)
    df = df[df.ds <= sp.today + sp.h * step]
    cut = sp.today if period == "horizonte" else sp.today - sp.h * step
    data = df if period == "horizonte" else df[df.ds <= sp.today]
    hist, fut = data[data.ds <= cut], data[data.ds > cut]
    t = time.time()
    res = pipeline(sp, hist, fut.drop(columns="y"))
    cv = res["cv"]
    fc = res["all_forecasts"][["unique_id", "ds", *[c for c in res["all_forecasts"].columns
                                                     if c not in {"unique_id", "ds"}
                                                     and "-lo-" not in c and "-hi-" not in c]]]
    xg = GlobalMLForecaster(model=make_regressor("xgboost_tweedie"), freq=sp.freq, lags=sp.lags,
                            rolling_windows=sp.rolling, date_features=sp.date_features,
                            exog=sp.exog, static=["item", "store"], alias="XGBoost",
                            monotone=sp.monotone)
    cvx = xg.cross_validation(hist, sp.h, n_windows=3, step_size=sp.h)
    fx = xg.fit(hist).predict(sp.h, X_df=fut[["unique_id", "ds", *sp.exog]])
    cv = cv.merge(cvx[["unique_id", "ds", "XGBoost"]], on=["unique_id", "ds"], how="left")
    fc = fc.merge(fx, on=["unique_id", "ds"], how="left")
    ch = choose(cv)
    cvS, fcS = add_strategies(cv, ch), add_strategies(fc, ch)
    smooth = 7 if sp.freq == "D" else 3
    rows = []
    actual = fut[["unique_id", "ds", "y"]]
    for s in ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]:
        sc = conformal_scores(cvS[["unique_id", "ds", "cutoff", "y", s]], sp.h, [80, 95],
                              smooth=smooth)
        f = apply_conformal(fcS[["unique_id", "ds", s]], sc)
        lo_cols = [c for c in f.columns if "-lo-" in c]
        f[lo_cols] = f[lo_cols].clip(lower=0)
        m = actual.merge(f, on=["unique_id", "ds"])
        e = m[s] - m.y
        cvar = m.groupby("unique_id")[s].agg(lambda x: x.std() / max(x.mean(), 1e-9))
        rows.append({
            "fuente": key, "periodo": period, "estrategia": s,
            "wape": e.abs().sum() / m.y.sum() * 100, "sesgo": e.sum() / m.y.sum() * 100,
            "cob80": ((m.y >= m[f"{s}-lo-80"]) & (m.y <= m[f"{s}-hi-80"])).mean() * 100,
            "cob95": ((m.y >= m[f"{s}-lo-95"]) & (m.y <= m[f"{s}-hi-95"])).mean() * 100,
            "ancho80": ((m[f"{s}-hi-80"] - m[f"{s}-lo-80"]).sum() / m[s].sum()) * 100,
            "planos": (cvar < 0.02).mean() * 100,
        })
    print(f"[{key} · {period}] {time.time() - t:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    keys = sys.argv[1:] or list(SOURCES)
    out = pd.concat([run(k, p) for k in keys for p in ("anterior", "horizonte")],
                    ignore_index=True)
    path = resolve_path("reports/benchmarks") / "exp007_estrategias.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    pd.set_option("display.width", 160)
    print(out.round(1).to_string(index=False))
    print("\nPromedio de las 6 corridas (3 fuentes × 2 periodos):")
    print(out.groupby("estrategia")[["wape", "sesgo", "cob80", "cob95", "ancho80", "planos"]]
          .mean().round(1).to_string())


if __name__ == "__main__":
    main()
