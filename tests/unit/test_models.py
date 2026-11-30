import numpy as np
import pytest

from forecaster.core.models import REGISTRY, AutoETS, CrostonSBA, SeasonalNaive, Theta, build_model


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_model_fits_and_predicts(name):
    rng = np.random.default_rng(1)
    y = rng.poisson(5, 120).astype(float)
    m = build_model(name).fit(y)
    fc = m.predict(14)
    assert fc.shape == (14,) and np.isfinite(fc).all()
    assert m.fitted_ is not None and len(m.fitted_) == len(y)


def test_seasonal_naive_repeats_last_season():
    y = np.tile(np.arange(7, dtype=float), 10)
    np.testing.assert_allclose(SeasonalNaive(7).fit(y).predict(7), np.arange(7))


def test_autoets_captures_weekly_seasonality(seasonal_series):
    y = seasonal_series.y.to_numpy()
    m = AutoETS(7).fit(y)
    assert m.selected_.season == "A"
    truth = 100 + 20 * np.sin(2 * np.pi * np.arange(400, 414) / 7)
    assert np.mean(np.abs(m.predict(14) - truth)) < 4


def test_theta_detects_seasonality(seasonal_series):
    assert Theta(7).fit(seasonal_series.y.to_numpy())._seasonal


def test_croston_sba_on_intermittent():
    y = np.zeros(100)
    y[4::5] = 10.0  # demanda de 10 cada 5 periodos => tasa 2/periodo
    fc = CrostonSBA().fit(y).predict(3)
    assert 1.5 < fc[0] <= 2.0  # SBA corrige a la baja


def test_all_zero_series_does_not_crash():
    for name in ("CrostonOptimized", "TSB", "ADIDA", "IMAPA"):
        assert (build_model(name).fit(np.zeros(50)).predict(5) == 0).all()
