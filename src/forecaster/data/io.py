"""Lectura/escritura de datasets y mapeo al formato largo de Nixtla (unique_id, ds, y)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def to_nixtla_format(
    df: pd.DataFrame,
    id_cols: list[str] | str,
    time_col: str,
    target_col: str,
    sep: str = "/",
) -> pd.DataFrame:
    """Convierte un dataset arbitrario del cliente al esquema canónico.

    `id_cols` puede ser varias columnas (p.ej. ["tienda", "sku"]); se concatenan con `sep`
    en `unique_id` y se conservan como columnas para jerarquías.
    """
    id_cols = [id_cols] if isinstance(id_cols, str) else list(id_cols)
    out = df.copy()
    out["unique_id"] = out[id_cols].astype(str).agg(sep.join, axis=1)
    out = out.rename(columns={time_col: "ds", target_col: "y"})
    out["ds"] = pd.to_datetime(out["ds"])
    first = ["unique_id", "ds", "y"]
    return out[first + [c for c in out.columns if c not in first]].sort_values(["unique_id", "ds"])


def load_dataset(path: str | Path, **read_kwargs) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, **read_kwargs)
    elif path.suffix in {".csv", ".txt"}:
        df = pd.read_csv(path, **read_kwargs)
    elif path.suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, **read_kwargs)
    else:
        raise ValueError(f"Formato no soportado: {path.suffix}")
    if "ds" in df.columns:
        df["ds"] = pd.to_datetime(df["ds"])
    return df


def save_dataset(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path
