"""Validación de calidad del formato largo antes de entrenar."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [f"OK={self.ok}"]
        lines += [f"ERROR: {e}" for e in self.errors]
        lines += [f"WARN: {w}" for w in self.warnings]
        lines += [f"{k}: {v}" for k, v in self.stats.items()]
        return "\n".join(lines)


def validate_long_df(df: pd.DataFrame, freq: str | None = "D") -> ValidationReport:
    errors, warnings = [], []
    for c in ("unique_id", "ds", "y"):
        if c not in df.columns:
            errors.append(f"falta columna '{c}'")
    if errors:
        return ValidationReport(False, errors)

    if not pd.api.types.is_datetime64_any_dtype(df["ds"]) and not pd.api.types.is_integer_dtype(
        df["ds"]
    ):
        errors.append("'ds' debe ser datetime o entero")
    dups = df.duplicated(["unique_id", "ds"]).sum()
    if dups:
        errors.append(f"{dups} filas duplicadas (unique_id, ds)")
    n_null = int(df["y"].isna().sum())
    if n_null:
        warnings.append(f"{n_null} valores nulos en y")
    if (df["y"] < 0).any():
        warnings.append("hay valores negativos en y (¿devoluciones?)")

    lengths = df.groupby("unique_id").size()
    zero_share = (df["y"] == 0).groupby(df["unique_id"]).mean()
    stats = {
        "n_series": int(df["unique_id"].nunique()),
        "n_rows": len(df),
        "len_min": int(lengths.min()),
        "len_median": int(lengths.median()),
        "ds_min": str(df["ds"].min()),
        "ds_max": str(df["ds"].max()),
        "series_intermitentes(>50% ceros)": int((zero_share > 0.5).sum()),
    }

    if freq and pd.api.types.is_datetime64_any_dtype(df["ds"]):
        irregular = 0
        for _, g in df.groupby("unique_id")["ds"]:
            full = pd.date_range(g.min(), g.max(), freq=freq)
            if len(full) != len(g):
                irregular += 1
        if irregular:
            warnings.append(
                f"{irregular} series con huecos/timestamps irregulares para freq={freq} "
                "(ver forecaster.usecases.irregular)"
            )
        stats["series_irregulares"] = irregular

    return ValidationReport(not errors, errors, warnings, stats)
