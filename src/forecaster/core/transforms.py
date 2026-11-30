"""Transformaciones de la variable objetivo para pronósticos acotados.

Ejemplos retail: unidades >= 0, tasa de quiebre o % de ocupación de góndola en [0, 100],
conversión de tráfico en [0, 1]. Se transforma, se pronostica en el espacio libre y se
invierte: como las transformaciones son monótonas, los intervalos también quedan acotados.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class TargetTransform:
    def forward(self, y: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def inverse(self, z: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def apply(self, df: pd.DataFrame, col: str = "y") -> pd.DataFrame:
        out = df.copy()
        out[col] = self.forward(out[col].to_numpy(dtype=float))
        return out

    def invert(self, df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
        out = df.copy()
        cols = cols or [c for c in out.columns if c not in {"unique_id", "ds", "cutoff"}]
        for c in cols:
            out[c] = self.inverse(out[c].to_numpy(dtype=float))
        return out


class Log1p(TargetTransform):
    """Garantiza pronósticos >= 0."""

    def forward(self, y):
        return np.log1p(np.maximum(y, 0))

    def inverse(self, z):
        return np.expm1(z)


class ScaledLogit(TargetTransform):
    """Garantiza pronósticos en (lower, upper). `eps` evita infinitos en los bordes."""

    def __init__(self, lower: float, upper: float, eps: float = 1e-3):
        if upper <= lower:
            raise ValueError("upper debe ser > lower")
        self.lower, self.upper, self.eps = lower, upper, eps

    def forward(self, y):
        span = self.upper - self.lower
        p = np.clip((y - self.lower) / span, self.eps, 1 - self.eps)
        return np.log(p / (1 - p))

    def inverse(self, z):
        return self.lower + (self.upper - self.lower) / (1 + np.exp(-z))


class BoxCox(TargetTransform):
    def __init__(self, lmbda: float = 0.5):
        self.lmbda = lmbda

    def forward(self, y):
        y = np.maximum(y, 0) + 1e-6
        return np.log(y) if self.lmbda == 0 else (y**self.lmbda - 1) / self.lmbda

    def inverse(self, z):
        if self.lmbda == 0:
            return np.exp(z)
        return np.maximum(z * self.lmbda + 1, 0) ** (1 / self.lmbda)
