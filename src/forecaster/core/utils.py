"""Utilidades compartidas del núcleo."""

from __future__ import annotations

import numpy as np
import pandas as pd


def future_dates(last, h: int, freq) -> pd.Index:
    """Fechas futuras. `freq` entero => índice numérico (timestamps irregulares re-indexados)."""
    if isinstance(freq, (int, np.integer)):
        return pd.Index(last + np.arange(1, h + 1) * freq)
    return pd.date_range(last, periods=h + 1, freq=freq)[1:]


def interval_cols(alias: str, levels: list[int] | None) -> list[str]:
    cols = []
    for lv in sorted(levels or []):
        cols += [f"{alias}-lo-{lv}", f"{alias}-hi-{lv}"]
    return cols


def model_columns(df: pd.DataFrame) -> list[str]:
    """Columnas de pronóstico puntual (excluye id, ds, y, cutoff e intervalos)."""
    skip = {"unique_id", "ds", "y", "cutoff"}
    return [c for c in df.columns if c not in skip and "-lo-" not in c and "-hi-" not in c]
