"""Features de calendario específicas de Colombia.

Diferenciador del producto: el consumo en retail colombiano está muy marcado por
- festivos (18-19 al año, muchos trasladados a lunes por la Ley Emiliani -> puentes),
- quincenas (pago de nómina el 15 y el último día del mes),
- primas de servicios (junio y diciembre).
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def colombian_holidays(years: list[int]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(holidays.country_holidays("CO", years=years).keys()))


def calendar_frame(
    dates: pd.Series | pd.DatetimeIndex,
    holidays_flag: bool = True,
    quincena: bool = True,
    quincena_window: int = 2,
    prima: bool = True,
) -> pd.DataFrame:
    ds = pd.DatetimeIndex(pd.Series(dates).drop_duplicates().sort_values())
    out = pd.DataFrame({"ds": ds})
    if holidays_flag:
        hol = colombian_holidays(sorted(set(ds.year)))
        out["festivo"] = ds.isin(hol).astype(int)
        # Puente: sábado/domingo previos a un lunes festivo
        out["puente"] = (
            ds.isin(hol - pd.DateOffset(days=1)) | ds.isin(hol - pd.DateOffset(days=2))
        ).astype(int) * (ds.dayofweek >= 5).astype(int)
    if quincena:
        dim = ds.days_in_month
        dist_15 = np.abs(ds.day - 15)
        dist_end = np.minimum(dim - ds.day, ds.day)  # fin de mes / inicio del siguiente
        out["quincena"] = ((dist_15 <= quincena_window) | (dist_end <= quincena_window)).astype(int)
    if prima:
        out["prima"] = ((ds.month == 6) & (ds.day >= 15) | (ds.month == 12)).astype(int)
    return out


def add_calendar_features(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Une las features de calendario a un df largo por la columna ds."""
    cal = calendar_frame(df["ds"], **kwargs)
    return df.merge(cal, on="ds", how="left")


def future_calendar(last_ds_by_id: pd.DataFrame, h: int, freq: str = "D", **kwargs) -> pd.DataFrame:
    """Construye el X_df futuro (unique_id, ds, features de calendario) para h pasos."""
    rows = []
    for uid, last in last_ds_by_id[["unique_id", "ds"]].itertuples(index=False):
        fut = pd.date_range(last, periods=h + 1, freq=freq)[1:]
        rows.append(pd.DataFrame({"unique_id": uid, "ds": fut}))
    fut = pd.concat(rows, ignore_index=True)
    return add_calendar_features(fut, **kwargs)
