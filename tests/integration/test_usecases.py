"""Integración: cada caso de uso corre de punta a punta sobre datos sintéticos."""

import numpy as np
import pandas as pd
import pytest

from forecaster.core import GlobalMLForecaster
from forecaster.data.synthetic import make_irregular_dataset

H = 14


@pytest.fixture(scope="module")
def split(retail):
    cut = retail.ds.max() - pd.Timedelta(days=H)
    return retail[retail.ds <= cut], retail[retail.ds > cut]


def test_demand_pipeline(split):
    from forecaster.usecases.demand import run_demand_pipeline

    hist, fut = split
    res = run_demand_pipeline(hist, h=H, n_windows=1, X_future=fut.drop(columns="y"))
    fc = res["forecast"]
    assert len(fc) == hist.unique_id.nunique() * H
    assert fc["forecast"].notna().all() and (fc["forecast"] >= 0).all()
    assert fc["forecast-lo-80"].notna().all()


def test_global_ml_with_exog(split):
    hist, fut = split
    ex = ["promo", "quincena"]
    ml = GlobalMLForecaster(exog=ex, static=["item"]).fit(hist)
    fc = ml.predict(H, X_df=fut[["unique_id", "ds"] + ex])
    assert len(fc) == hist.unique_id.nunique() * H and (fc.iloc[:, 2] >= 0).all()


def test_what_if_price_up_lowers_demand(split):
    from forecaster.usecases.what_if import WhatIfSimulator

    hist, fut = split
    sim = WhatIfSimulator(h=H).fit(hist)
    sc = sim.scenarios(fut.drop(columns="y"), price_changes=(-0.2, 0.2))
    tot = sc.groupby("price_change")["units"].sum()
    assert tot[0.2] < tot[-0.2]


def test_shap_sums_to_forecast(split):
    from forecaster.explain.shap_explain import explain_forecast
    from forecaster.usecases.what_if import WhatIfSimulator

    hist, fut = split
    sim = WhatIfSimulator(h=H).fit(hist)
    fc = sim.predict(fut.drop(columns="y"))
    sl = explain_forecast(sim.ml_)
    recon = sl.groupby(["unique_id", "ds"])["shap"].sum().reset_index()
    m = fc.merge(recon, on=["unique_id", "ds"])
    # aditividad SHAP (antes del recorte a >= 0)
    pos = m["forecast"] > 0
    np.testing.assert_allclose(m.loc[pos, "shap"], m.loc[pos, "forecast"], rtol=1e-4, atol=1e-4)


def test_anomalies_local_and_online(retail):
    from forecaster.usecases.anomalies import AnomalyConfig, detect_local, run_online

    s = retail[retail.unique_id == retail.unique_id.iloc[0]]
    res = detect_local(s, AnomalyConfig(level=99.9))
    assert {"expected", "lo", "hi", "anomaly"}.issubset(res.columns)
    on = run_online(s.iloc[:260], AnomalyConfig(level=99.9), warmup=200)
    assert len(on) == 60 and on["expected"].notna().all()


def test_irregular_integer_strategy():
    from forecaster.usecases.irregular import forecast_irregular

    res = forecast_irregular(make_irregular_dataset(n_series=2), h=5)
    assert len(res["forecast"]) == 10


def test_bounded_respects_limits(seasonal_series):
    from forecaster.usecases.bounded import forecast_bounded

    df = seasonal_series.assign(y=seasonal_series.y.clip(80, 120) - 20)  # en [60, 100]
    fc = forecast_bounded(df, h=H, lower=0, upper=100)
    vals = fc.drop(columns=["unique_id", "ds"]).to_numpy()
    assert (vals >= 0).all() and (vals <= 100).all()


def test_retail_alerts_filter_explained_and_flag_zero(retail):
    from forecaster.usecases.anomalies import AnomalyConfig, retail_alerts

    s = retail[retail.unique_id == "andina/medellin/arroz_1kg"].copy()
    s.loc[s.index[-10], "y"] = 0.0  # quiebre simulado en un producto de alta rotación
    s.loc[s.index[-20], "y"] *= 6  # pico en día con quincena => debe filtrarse
    s.loc[s.index[-20], "quincena"] = 1
    al = retail_alerts(s, AnomalyConfig(level=99.9), min_expected_zero=5)
    assert s.ds.iloc[-10] in set(al.loc[al.kind == "cero", "ds"])
    assert s.ds.iloc[-20] not in set(al.ds)


def test_demand_pipeline_fallback_when_no_metric(split):
    from forecaster.usecases.demand import run_demand_pipeline

    hist, fut = split
    uid = hist.unique_id.iloc[0]
    hist = hist.copy()
    hist.loc[(hist.unique_id == uid) & (hist.ds > hist.ds.max() - pd.Timedelta(days=60)), "y"] = 0
    res = run_demand_pipeline(hist, h=H, n_windows=1, X_future=fut.drop(columns="y"))
    assert res["forecast"].loc[res["forecast"].unique_id == uid, "model"].notna().all()
