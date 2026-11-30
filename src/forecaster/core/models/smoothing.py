"""Suavizamiento exponencial propio: SES, ETS aditivo (Holt / Holt-Winters amortiguado) y AutoETS.

Formulación de espacio de estados con error aditivo (Hyndman et al., *Forecasting with
Exponential Smoothing*, 2008):
    ŷ_t   = l_{t-1} + φ b_{t-1} + s_{t-m}
    e_t   = y_t - ŷ_t
    l_t   = l_{t-1} + φ b_{t-1} + α e_t
    b_t   = φ b_{t-1} + β e_t
    s_t   = s_{t-m} + γ e_t
Los parámetros se estiman minimizando SSE (L-BFGS-B) y AutoETS elige por AICc.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from forecaster.core._jit import njit
from forecaster.core.models.base import LocalModel

# ----------------------------------------------------------------------------- kernels


@njit(cache=True)
def _ses_kernel(y, alpha, l0):
    n = y.shape[0]
    fitted = np.empty(n)
    level = l0
    for t in range(n):
        fitted[t] = level
        level = level + alpha * (y[t] - level)
    return fitted, level


def ses_fit(y: np.ndarray, alpha: float | None = None) -> tuple[float, float, np.ndarray]:
    """SES con alpha óptimo (si alpha=None). Devuelve (alpha, nivel final, fitted)."""
    y = np.asarray(y, dtype=float)
    l0 = y[0]
    if alpha is None:
        if len(y) < 3:
            alpha = 0.3
        else:

            def sse(a):
                f, _ = _ses_kernel(y, a, l0)
                return float(np.sum((y[1:] - f[1:]) ** 2))

            alpha = float(minimize_scalar(sse, bounds=(0.01, 0.99), method="bounded").x)
    fitted, level = _ses_kernel(y, alpha, l0)
    fitted[0] = np.nan
    return alpha, level, fitted


@njit(cache=True)
def _ets_kernel(y, m, alpha, beta, gamma, phi, has_trend, has_season, l0, b0, s0):
    n = y.shape[0]
    fitted = np.empty(n)
    level = l0
    slope = b0
    season = s0.copy()
    for t in range(n):
        si = season[t % m] if has_season else 0.0
        bt = phi * slope if has_trend else 0.0
        yhat = level + bt + si
        fitted[t] = yhat
        e = y[t] - yhat
        level = level + bt + alpha * e
        if has_trend:
            slope = bt + beta * e
        if has_season:
            season[t % m] = si + gamma * e
    return fitted, level, slope, season


class ETS(LocalModel):
    """ETS de error aditivo. trend: None | 'A' | 'Ad'; season: None | 'A'."""

    def __init__(
        self,
        season_length: int = 7,
        trend: str | None = None,
        season: str | None = None,
        max_history: int | None = 730,
        alias=None,
    ):
        super().__init__(alias or f"ETS({'A'},{trend or 'N'},{season or 'N'})")
        self.season_length = season_length
        self.trend = trend
        self.season = season
        self.max_history = max_history

    def _init_states(self, y):
        m = self.season_length if self.season else 1
        has_season = self.season is not None and len(y) >= 2 * m
        if has_season:
            # Promedio de hasta 8 ciclos iniciales: con una sola semana el ruido domina
            k = min(len(y) // m, 8)
            block = y[: k * m].reshape(k, m)
            cycle_means = block.mean(axis=1)
            l0 = cycle_means[0]
            s0 = (block - cycle_means[:, None]).mean(axis=0)
            b0 = (cycle_means[-1] - cycle_means[0]) / ((k - 1) * m) if self.trend and k > 1 else 0.0
        else:
            l0 = y[0]
            s0 = np.zeros(max(m, 1))
            b0 = (y[min(len(y) - 1, 9)] - y[0]) / max(min(len(y) - 1, 9), 1) if self.trend else 0.0
        return l0, b0, s0, has_season

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        full_len = len(y)
        if self.max_history and len(y) > self.max_history:
            y = y[-self.max_history :]
        m = max(self.season_length, 1)
        l0, b0, s0, has_season = self._init_states(y)
        has_trend = self.trend is not None
        damped = self.trend == "Ad"

        def unpack(p):
            alpha = p[0]
            beta = p[1] * alpha if has_trend else 0.0  # beta <= alpha
            gamma = p[2] * (1 - alpha) if has_season else 0.0  # gamma <= 1-alpha
            phi = p[3] if damped else 1.0
            return alpha, beta, gamma, phi

        def sse(p):
            a, b, g, ph = unpack(p)
            f, *_ = _ets_kernel(y, m, a, b, g, ph, has_trend, has_season, l0, b0, s0)
            r = y - f
            return float(np.dot(r, r))

        x0 = np.array([0.3, 0.1, 0.1, 0.95])
        bounds = [(1e-3, 0.999), (1e-3, 0.999), (1e-3, 0.999), (0.8, 0.98)]
        res = minimize(sse, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
        self._params = unpack(res.x)
        a, b, g, ph = self._params
        fitted, self._l, self._b, self._s = _ets_kernel(
            y, m, a, b, g, ph, has_trend, has_season, l0, b0, s0
        )
        self._n = len(y)
        self._m = m
        self._has_trend, self._has_season, self._phi = has_trend, has_season, ph
        n_par = 1 + has_trend + has_season + damped + 1 + has_trend + (m - 1 if has_season else 0)
        sse_v = max(res.fun, 1e-12)
        n = len(y)
        self.aicc_ = (
            n * np.log(sse_v / n) + 2 * n_par + (2 * n_par * (n_par + 1) / max(n - n_par - 1, 1))
        )
        self.fitted_ = np.r_[np.full(full_len - n, np.nan), fitted]
        return self

    def predict(self, h):
        k = np.arange(1, h + 1)
        if self._has_trend:
            if self._phi < 1:
                cum_phi = np.cumsum(self._phi**k)
            else:
                cum_phi = k.astype(float)
            fc = self._l + cum_phi * self._b
        else:
            fc = np.full(h, self._l)
        if self._has_season:
            idx = (self._n + k - 1) % self._m
            fc = fc + self._s[idx]
        return fc


class SimpleExponentialSmoothing(LocalModel):
    def __init__(self, alpha: float | None = None, alias=None):
        super().__init__(alias or ("SESOpt" if alpha is None else "SES"))
        self.alpha = alpha

    def fit(self, y):
        self.alpha_, self._level, self.fitted_ = ses_fit(y, self.alpha)
        return self

    def predict(self, h):
        return np.full(h, self._level)


class AutoETS(LocalModel):
    """Ajusta varias configuraciones ETS aditivas y se queda con la de menor AICc."""

    CONFIGS = [(None, None), ("A", None), ("Ad", None), (None, "A"), ("A", "A"), ("Ad", "A")]

    def __init__(self, season_length: int = 7, max_history: int | None = 730, alias=None):
        super().__init__(alias or "AutoETS")
        self.season_length = season_length
        self.max_history = max_history

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        best = None
        for trend, season in self.CONFIGS:
            if season and len(y) < 2 * self.season_length + 2:
                continue
            m = ETS(self.season_length, trend, season, self.max_history).fit(y)
            if best is None or m.aicc_ < best.aicc_:
                best = m
        self.selected_ = best
        self.fitted_ = best.fitted_
        return self

    def predict(self, h):
        return self.selected_.predict(h)


# ----------------------------------------------------------------------------- Theta


def _seasonality_test(y: np.ndarray, m: int) -> bool:
    """Test ACF al lag m (90%), como en el método Theta clásico (M3)."""
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    yc = y - y.mean()
    denom = np.dot(yc, yc)
    if denom == 0:
        return False
    acf = np.array([np.dot(yc[:-k], yc[k:]) / denom for k in range(1, m + 1)])
    limit = 1.645 * np.sqrt((1 + 2 * np.sum(acf[:-1] ** 2)) / n)
    return abs(acf[-1]) > limit


def _classical_seasonal_index(y: np.ndarray, m: int) -> np.ndarray:
    """Índices estacionales multiplicativos por descomposición clásica."""
    kernel = np.ones(m) / m if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5] / m
    trend = np.convolve(y, kernel, mode="same")
    half = len(kernel) // 2
    trend[:half] = np.nan
    trend[-half:] = np.nan
    ratio = y / trend
    idx = np.array([np.nanmean(ratio[i::m]) for i in range(m)])
    return idx / np.mean(idx)


class Theta(LocalModel):
    """Método Theta estándar (Assimakopoulos & Nikolopoulos, 2000; Hyndman & Billah, 2003)."""

    def __init__(self, season_length: int = 7, alias=None):
        super().__init__(alias or "Theta")
        self.season_length = season_length

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        m = self.season_length
        self._seasonal = (y > 0).all() and _seasonality_test(y, m)
        if self._seasonal:
            self._sidx = _classical_seasonal_index(y, m)
            ys = y / np.tile(self._sidx, len(y) // m + 1)[: len(y)]
        else:
            ys = y
        n = len(ys)
        t = np.arange(n)
        self._b0 = np.polyfit(t, ys, 1)[0] if n > 1 else 0.0
        self._alpha, self._level, fitted = ses_fit(ys)
        self._n = n
        drift = 0.5 * self._b0
        fitted = fitted + drift
        if self._seasonal:
            fitted = fitted * np.tile(self._sidx, n // m + 1)[:n]
        self.fitted_ = fitted
        return self

    def predict(self, h):
        a, n = self._alpha, self._n
        k = np.arange(1, h + 1)
        fc = self._level + 0.5 * self._b0 * (k - 1 + 1 / a - (1 - a) ** n / a)
        if self._seasonal:
            m = self.season_length
            fc = fc * self._sidx[(n + k - 1) % m]
        return fc
