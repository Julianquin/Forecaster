import numpy as np
import pandas as pd
import pytest

from forecaster.data.synthetic import make_retail_dataset


@pytest.fixture(scope="session")
def retail():
    df = make_retail_dataset(start="2025-01-01", end="2026-06-30")
    return df[df.store.isin(["medellin", "cali"])].reset_index(drop=True)


@pytest.fixture
def seasonal_series():
    rng = np.random.default_rng(0)
    t = np.arange(400)
    y = 100 + 20 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 2, len(t))
    return pd.DataFrame({"unique_id": "s1", "ds": pd.date_range("2025-01-01", periods=400), "y": y})
