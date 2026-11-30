import numpy as np
import pandas as pd

from forecaster.core import LocalEngine
from forecaster.core.metrics import evaluate, leaderboard, wape
from forecaster.core.models import AutoETS, SeasonalNaive
from forecaster.core.reconciliation import aggregate, coherence_error, reconcile
from forecaster.core.transforms import Log1p, ScaledLogit
from forecaster.data.calendar import calendar_frame


def test_engine_output_format(seasonal_series):
    eng = LocalEngine([AutoETS(7), SeasonalNaive(7)])
    fc = eng.forecast(seasonal_series, h=14, level=[80, 95])
    assert list(fc.columns[:2]) == ["unique_id", "ds"]
    for m in ("AutoETS", "SeasonalNaive"):
        assert (fc[f"{m}-lo-95"] <= fc[f"{m}-lo-80"]).all()
        assert (fc[f"{m}-lo-80"] <= fc[m]).all() and (fc[m] <= fc[f"{m}-hi-80"]).all()
    assert fc.ds.min() == seasonal_series.ds.max() + pd.Timedelta(days=1)


def test_cross_validation_windows(seasonal_series):
    cv = LocalEngine([SeasonalNaive(7)]).cross_validation(seasonal_series, h=7, n_windows=3)
    assert cv.cutoff.nunique() == 3 and len(cv) == 21
    assert (cv.ds > cv.cutoff).all()


def test_metrics_ignore_models_not_applied():
    cv = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=3),
            "cutoff": pd.Timestamp("2024-12-31"),
            "y": [1.0, 2, 3],
            "Good": [1.0, 2, 3.5],
            "NotApplied": np.nan,
        }
    )
    ev = evaluate(cv)
    assert set(ev.model) == {"Good"}  # NaN no debe "ganar" con error 0
    assert leaderboard(ev).index[0] == "Good"
    assert wape(np.array([10.0, 10]), np.array([12.0, 8])) == 20.0


def test_reconciliation_is_coherent(retail):
    spec = [["region"], ["region", "store"], ["region", "store", "item"]]
    Y, S, tags = aggregate(retail, spec)
    assert S.shape[1] - 1 == retail.unique_id.nunique()  # +1 por columna unique_id
    assert "total" in tags
    eng = LocalEngine([SeasonalNaive(7)])
    fc = eng.forecast(Y, h=7, fitted=True)
    rec = reconcile(
        fc[["unique_id", "ds", "SeasonalNaive"]],
        S,
        tags,
        ["BottomUp", "MinTrace_ols", "MinTrace_wls_struct", "MinTrace_mint_shrink"],
        Y_df=eng.forecast_fitted_values(),
    )
    for c in [c for c in rec.columns if "/" in c]:
        assert coherence_error(rec, S, c) < 1e-6


def test_bounded_transforms_roundtrip():
    y = np.array([0.0, 5, 50, 99.9])
    tf = ScaledLogit(0, 100)
    z = tf.inverse(tf.forward(y))
    assert np.all((z > 0) & (z < 100))
    np.testing.assert_allclose(z[1:3], y[1:3], rtol=1e-6)
    np.testing.assert_allclose(Log1p().inverse(Log1p().forward(y)), y)


def test_colombian_calendar():
    cal = calendar_frame(pd.date_range("2026-01-01", "2026-12-31")).set_index("ds")
    assert cal.loc["2026-01-01", "festivo"] == 1  # año nuevo
    assert cal.loc["2026-07-20", "festivo"] == 1  # independencia
    assert cal.loc["2026-01-15", "quincena"] == 1
    assert cal.loc["2026-12-20", "prima"] == 1
    assert cal.loc["2026-07-13", "festivo"] == 1  # Chiquinquirá (nuevo, trasladado)
    assert cal.festivo.sum() == 19
