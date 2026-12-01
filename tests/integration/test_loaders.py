"""Cargadores de datasets públicos. Se saltan si data/raw/DATA FORECAST no existe (CI)."""

import pytest

from forecaster.data.loaders import INTERIM, RAW
from forecaster.data.validation import validate_long_df

pytestmark = pytest.mark.skipif(not RAW.exists(), reason="datasets públicos no disponibles")


def test_walmart_canonical():
    from forecaster.data.loaders import load_walmart

    df = load_walmart()
    assert {"unique_id", "ds", "y", "markdown_total", "holiday"}.issubset(df.columns)
    assert validate_long_df(df, freq=None).ok
    assert df.unique_id.nunique() == 3331


@pytest.mark.skipif(not (INTERIM / "m5" / "m5_long.parquet").exists(), reason="M5 sin ingerir")
def test_m5_subset_trims_pre_launch():
    from forecaster.data.loaders import load_m5

    df = load_m5(stores=["CA_1"], depts=["HOBBIES_2"], start="2016-01-01")
    assert df.store.eq("CA_1").all() and df.price.notna().all()
    assert validate_long_df(df).ok


@pytest.mark.skipif(not (INTERIM / "m4" / "Hourly_train.parquet").exists(), reason="M4 sin ingerir")
def test_m4_test_follows_train():
    from forecaster.data.loaders import load_m4

    tr, te, h, m = load_m4("Hourly", n_series=5)
    assert (h, m) == (48, 24)
    last = tr.groupby("unique_id").ds.max()
    first = te.groupby("unique_id").ds.min()
    assert (first == last + 1).all()
