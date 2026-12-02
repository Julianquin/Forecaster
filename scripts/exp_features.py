"""EXP-008 · Nuevas features del modelo global: volatilidad, días desde la última venta y
momentum de precio. Mismo protocolo que EXP-007 (3 fuentes × 2 periodos fuera de muestra).

Uso: .venv/bin/python scripts/exp_features.py [favorita m5 walmart]
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_client_demo import SOURCES  # noqa: E402

from forecaster.config import resolve_path  # noqa: E402
from forecaster.core import GlobalMLForecaster  # noqa: E402
from forecaster.core.regressors import make_regressor  # noqa: E402
from forecaster.data.features import add_price_momentum  # noqa: E402

warnings.filterwarnings("ignore")


def variants(sp):
    w = sp.rolling  # mismas ventanas que las medias móviles
    v = {
        "base": {},
        "+volatilidad": {"rolling_stds": w},
        "+dias_sin_venta": {"days_since_sale": True},
        "+ambas": {"rolling_stds": w, "days_since_sale": True},
    }
    if "price_index" in sp.exog:
        v["+momentum_precio"] = {"extra_exog": ["price_index_chg7"]}
        v["+todas"] = {"rolling_stds": w, "days_since_sale": True,
                       "extra_exog": ["price_index_chg7"]}
    return v


def run(key: str, period: str) -> list[dict]:
    df, sp = SOURCES[key]()
    step = pd.tseries.frequencies.to_offset(sp.freq)
    df = df[df.ds <= sp.today + sp.h * step]
    if "price_index" in sp.exog:
        df = add_price_momentum(df, "price_index", lags=(7,))
    cut = sp.today if period == "horizonte" else sp.today - sp.h * step
    data = df if period == "horizonte" else df[df.ds <= sp.today]
    hist, fut = data[data.ds <= cut], data[data.ds > cut]
    rows = []
    for name, cfg in variants(sp).items():
        t = time.time()
        exog = sp.exog + cfg.get("extra_exog", [])
        ml = GlobalMLForecaster(
            model=make_regressor("lgbm_tweedie"), freq=sp.freq, lags=sp.lags,
            rolling_windows=sp.rolling, date_features=sp.date_features, exog=exog,
            static=["item", "store"], alias="f", monotone=sp.monotone,
            rolling_stds=cfg.get("rolling_stds", ()),
            days_since_sale=cfg.get("days_since_sale", False)).fit(hist)
        m = fut[["unique_id", "ds", "y"]].merge(
            ml.predict(sp.h, X_df=fut[["unique_id", "ds", *exog]]), on=["unique_id", "ds"])
        e = m.f - m.y
        rows.append({"fuente": key, "periodo": period, "variante": name,
                     "wape": e.abs().sum() / m.y.sum() * 100,
                     "sesgo": e.sum() / m.y.sum() * 100, "seg": time.time() - t})
    print(f"[{key} · {period}] listo", flush=True)
    return rows


def main():
    keys = sys.argv[1:] or list(SOURCES)
    out = pd.DataFrame([r for k in keys for p in ("anterior", "horizonte") for r in run(k, p)])
    path = resolve_path("reports/benchmarks") / "exp008_features.csv"
    out.to_csv(path, index=False)
    pd.set_option("display.width", 160)
    piv = out.pivot_table(index="variante", columns=["fuente", "periodo"], values="wape")
    print(piv.round(2).to_string())
    base = out[out.variante == "base"].set_index(["fuente", "periodo"]).wape
    out["delta"] = out.apply(lambda r: r.wape - base[(r.fuente, r.periodo)], axis=1)
    print("\nCambio de WAPE vs base (pp, negativo = mejora), promedio y nº de corridas que mejora:")
    print(out.groupby("variante").delta.agg(["mean", lambda s: int((s < 0).sum()), "count"])
          .round(2).rename(columns={"<lambda_0>": "mejora_en"}).to_string())


if __name__ == "__main__":
    main()
