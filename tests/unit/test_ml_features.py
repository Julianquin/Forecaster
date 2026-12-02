"""Las features del modelo global deben calcularse igual en entrenamiento y en predicción."""

import numpy as np
import pandas as pd

from forecaster.core import GlobalMLForecaster
from forecaster.data.features import add_price_momentum

Y = np.array([3, 0, 0, 5, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0, 4] + [0] * 15 + [7, 0, 0], float)


def _df(y=Y):
    return pd.DataFrame({"unique_id": "a", "ds": pd.date_range("2025-01-01", periods=len(y)),
                         "y": y})


def test_days_since_sale_train_matches_predict():
    m = GlobalMLForecaster(lags=(1, 7), rolling_windows=(7,), days_since_sale=True,
                           scaling="none").fit(_df())
    tail = m.train_X_.days_since_sale.tail(2).tolist()
    assert tail == [0.0, 1.0]  # venta ayer -> 0; hace 2 días -> 1
    m.predict(1)
    assert m.pred_features_.days_since_sale.iloc[0] == 2.0  # sigue la secuencia
    assert m.train_X_.days_since_sale.max() <= m.memory


def test_rolling_std_train_matches_predict():
    m = GlobalMLForecaster(lags=(1, 7), rolling_windows=(7,), rolling_stds=(7,),
                           scaling="none").fit(_df())
    expected_train = pd.Series(Y).shift(1).rolling(7).std().iloc[-1]
    assert np.isclose(m.train_X_.rolling_std_7.iloc[-1], expected_train)
    m.predict(1)
    assert np.isclose(m.pred_features_.rolling_std_7.iloc[0], pd.Series(Y[-7:]).std())


def test_price_momentum():
    df = _df(np.ones(10)).assign(price_index=[1.0] * 7 + [0.8, 0.8, 0.8])
    out = add_price_momentum(df, lags=(7,))
    assert out.price_index_chg7.iloc[:7].eq(0).all()
    assert np.isclose(out.price_index_chg7.iloc[7], -0.2)
