"""Demanda intermitente: muchos ceros (electrodomésticos, repuestos, SKUs de cola larga).

- Croston (1972): SES separado sobre tamaños de demanda (z) e intervalos entre demandas (p).
- SBA (Syntetos-Boylan): corrige el sesgo de Croston multiplicando por (1 - α/2).
- TSB (Teunter-Syntetos-Babai): SES sobre probabilidad de demanda; reacciona a obsolescencia.
- ADIDA: agrega temporalmente para quitar ceros, pronostica con SES y desagrega.
- IMAPA: promedia ADIDA sobre varios niveles de agregación.
"""

from __future__ import annotations

import numpy as np

from forecaster.core.models.base import LocalModel
from forecaster.core.models.smoothing import ses_fit


def _demand_and_intervals(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nz = np.flatnonzero(y)
    if len(nz) == 0:
        return np.array([]), np.array([])
    z = y[nz]
    p = np.diff(np.r_[-1, nz]).astype(float)
    return z, p


def _ses_last(x: np.ndarray, alpha: float | None) -> tuple[float, float]:
    if len(x) == 0:
        return 0.0, alpha or 0.1
    if len(x) == 1:
        return float(x[0]), alpha or 0.1
    a, level, _ = ses_fit(x, alpha)
    return level, a


def _croston_fitted(y: np.ndarray, alpha_z: float, alpha_p: float, factor: float) -> np.ndarray:
    fitted = np.full(len(y), np.nan)
    z_hat = p_hat = None
    q = 1
    for t, v in enumerate(y):
        if z_hat is not None:
            fitted[t] = factor * z_hat / p_hat
        if v > 0:
            if z_hat is None:
                z_hat, p_hat = v, float(q)
            else:
                z_hat += alpha_z * (v - z_hat)
                p_hat += alpha_p * (q - p_hat)
            q = 1
        else:
            q += 1
    return fitted


class _CrostonBase(LocalModel):
    alpha: float | None = 0.1
    sba: bool = False

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        z, p = _demand_and_intervals(y)
        if len(z) == 0:
            self._fc = 0.0
            self.fitted_ = np.zeros(len(y))
            return self
        z_hat, az = _ses_last(z, self.alpha)
        p_hat, ap = _ses_last(p, self.alpha)
        factor = 1 - az / 2 if self.sba else 1.0
        self._fc = factor * z_hat / p_hat
        self.fitted_ = _croston_fitted(y, az, ap, factor)
        return self

    def predict(self, h):
        return np.full(h, self._fc)


class CrostonClassic(_CrostonBase):
    alpha = 0.1


class CrostonSBA(_CrostonBase):
    alpha = 0.1
    sba = True


class CrostonOptimized(_CrostonBase):
    alpha = None  # alpha óptimo por separado para z y p


class TSB(LocalModel):
    def __init__(self, alpha_d: float = 0.1, alpha_p: float = 0.1, alias=None):
        super().__init__(alias)
        self.alpha_d, self.alpha_p = alpha_d, alpha_p

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        nz = y[y > 0]
        z = nz[0] if len(nz) else 0.0
        prob = (y > 0).mean()
        fitted = np.empty(len(y))
        for t, v in enumerate(y):
            fitted[t] = prob * z
            d = float(v > 0)
            prob += self.alpha_p * (d - prob)
            if v > 0:
                z += self.alpha_d * (v - z)
        self._fc = prob * z
        self.fitted_ = fitted
        return self

    def predict(self, h):
        return np.full(h, self._fc)


def _adida_forecast(y: np.ndarray, k: int) -> float:
    k = max(int(k), 1)
    n_buckets = len(y) // k
    if n_buckets < 2:
        return float(y.mean())
    trimmed = y[len(y) - n_buckets * k :]
    agg = trimmed.reshape(n_buckets, k).sum(axis=1)
    level, _ = _ses_last(agg, None)
    return level / k


def _mean_interval(y: np.ndarray) -> int:
    _, p = _demand_and_intervals(y)
    return int(round(p.mean())) if len(p) else 1


class ADIDA(LocalModel):
    def fit(self, y):
        y = np.asarray(y, dtype=float)
        self._fc = _adida_forecast(y, _mean_interval(y)) if y.any() else 0.0
        self.fitted_ = np.full(len(y), np.nan)
        return self

    def predict(self, h):
        return np.full(h, self._fc)


class IMAPA(LocalModel):
    def fit(self, y):
        y = np.asarray(y, dtype=float)
        if not y.any():
            self._fc = 0.0
        else:
            kmax = max(_mean_interval(y), 1)
            self._fc = float(np.mean([_adida_forecast(y, k) for k in range(1, kmax + 1)]))
        self.fitted_ = np.full(len(y), np.nan)
        return self

    def predict(self, h):
        return np.full(h, self._fc)
