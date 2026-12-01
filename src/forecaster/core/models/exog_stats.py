"""Modelos estadísticos locales CON exógenas (familia A del catálogo).

Todos reciben exógenas conocidas a futuro (precio, promo, festivos, quincena...):
    m.fit(y, X); m.predict(h, X_future)
Si se llaman sin X funcionan como su versión univariada.

| Modelo | Idea | Equivalente Nixtla |
|---|---|---|
| ARIMAX / AutoARIMAX | regresión con errores (S)ARIMA; selección paso a paso por AICc | statsforecast ARIMA / AutoARIMA con X_df |
| ETSX | regresión + AutoETS sobre los residuos | — (statsforecast ETS no admite exógenas) |
| MSTLX | estacionalidades múltiples + ARIMAX/ETSX sobre la parte desestacionalizada | MSTL(trend_forecaster=AutoARIMA) |
| CalendarRegression | tendencia por tramos + Fourier + exógenas, ridge | — (estilo Prophet) |
| CountGLM | GLM Poisson/Tweedie con tendencia, Fourier y exógenas | — (para conteos/intermitentes) |

Referencias: Hyndman & Khandakar (2008) auto.arima; Box-Jenkins; Bandara et al. (2021) MSTL.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from forecaster.core.models.base import LocalModel
from forecaster.core.models.smoothing import AutoETS

# ============================================================================ utilidades


def _as2d(X, n):
    if X is None:
        return np.zeros((n, 0))
    X = np.asarray(X, dtype=float)
    return X.reshape(n, -1) if X.ndim == 1 else X


def _difference(x: np.ndarray, lags: list[int]) -> np.ndarray:
    for lag in lags:
        x = x[lag:] - x[:-lag]
    return x


def _integrate(y_hist: np.ndarray, w_future: np.ndarray, lags: list[int]) -> np.ndarray:
    """Invierte la diferenciación compuesta `lags` (aplicada en orden) para el futuro."""
    if not lags:
        return w_future
    levels = [y_hist]
    for lag in lags:
        levels.append(levels[-1][lag:] - levels[-1][:-lag])
    fut = w_future
    for k in range(len(lags) - 1, -1, -1):
        lag, hist = lags[k], levels[k]
        ext = np.concatenate([hist, np.zeros(len(fut))])
        n = len(hist)
        for t in range(len(fut)):
            ext[n + t] = fut[t] + ext[n + t - lag]
        fut = ext[n:]
    return fut


def kpss_stat(x: np.ndarray) -> float:
    """Estadístico KPSS (estacionariedad en nivel). > 0.463 => rechaza estacionariedad (5%)."""
    n = len(x)
    e = x - x.mean()
    s = np.cumsum(e)
    lags = int(4 * (n / 100) ** 0.25)
    lrv = np.dot(e, e) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        lrv += 2 * w * np.dot(e[k:], e[:-k]) / n
    return float(np.dot(s, s) / (n**2 * lrv)) if lrv > 0 else 0.0


def seasonal_strength(y: np.ndarray, m: int) -> float:
    """Fuerza estacional (Wang, Smith & Hyndman 2006) con descomposición clásica aditiva."""
    n = len(y)
    if m <= 1 or n < 3 * m:
        return 0.0
    kernel = np.ones(m) / m if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5] / m
    trend = np.convolve(y, kernel, mode="same")
    half = len(kernel) // 2
    trend[:half], trend[-half:] = np.nan, np.nan
    det = y - trend
    seas = np.array([np.nanmean(det[i::m]) for i in range(m)])
    seas -= seas.mean()
    S = np.tile(seas, n // m + 1)[:n]
    R = det - S
    ok = np.isfinite(R)
    v = np.var(R[ok] + S[ok])
    return float(max(0.0, 1 - np.var(R[ok]) / v)) if v > 0 else 0.0


def ndiffs(x: np.ndarray, max_d: int = 2) -> int:
    d = 0
    while d < max_d and len(x) > 10 and kpss_stat(x) > 0.463:
        x = np.diff(x)
        d += 1
    return d


def _ols(Z: np.ndarray, w: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    A = Z.T @ Z + ridge * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T @ w)


# ============================================================================ ARIMAX


def _arma_css(u, a, b):
    """Residuos ARMA condicionales: e = theta(B)^-1 phi(B) u, con condiciones iniciales 0.

    u_t = sum a_i u_{t-i} + e_t + sum b_j e_{t-j}  =>  filtro lineal (lfilter, en C).
    """
    return lfilter(np.r_[1.0, -a], np.r_[1.0, b], u)


def _expand(ns: np.ndarray, s: np.ndarray, m: int, sign: float) -> np.ndarray:
    """Polinomio multiplicativo (1 + sign*ns(B))(1 + sign*s(B^m)) -> coeficientes por rezago."""
    p1 = np.r_[1.0, sign * ns]
    p2 = np.zeros(len(s) * m + 1)
    p2[0] = 1.0
    for j, v in enumerate(s):
        p2[(j + 1) * m] = sign * v
    prod = np.convolve(p1, p2)[1:]
    return sign * prod  # AR: a_k ; MA: b_k


def _stationary(coefs: np.ndarray) -> bool:
    if len(coefs) == 0 or not np.any(coefs):
        return True
    roots = np.roots(np.r_[1.0, -coefs][::-1])
    return bool(np.all(np.abs(roots) > 1.001))


class ARIMAX(LocalModel):
    """Regresión con errores SARIMA(p,d,q)(P,D,Q)m estimada por suma condicional de cuadrados.

    y_t = c + X_t β + u_t,  donde u_t ~ SARIMA. La diferenciación se aplica a y y a X.
    """

    supports_exog = True

    def __init__(
        self,
        order=(1, 0, 0),
        seasonal_order=(0, 0, 0),
        season_length: int = 1,
        include_constant: bool | None = None,
        max_history: int | None = 1095,
        alias=None,
    ):
        p, d, q = order
        P, D, Q = seasonal_order
        super().__init__(alias or f"ARIMAX({p},{d},{q})({P},{D},{Q})")
        self.order, self.seasonal_order = order, seasonal_order
        self.season_length = season_length
        self.include_constant = include_constant
        self.max_history = max_history

    def _lags(self):
        d, D, m = self.order[1], self.seasonal_order[1], self.season_length
        return [1] * d + ([m] * D if m > 1 else [])

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        full_n = len(y)
        X = _as2d(X, full_n)
        if self.max_history and full_n > self.max_history:
            y, X = y[-self.max_history :], X[-self.max_history :]
        p, d, q = self.order
        P, D, Q = self.seasonal_order
        m = self.season_length if self.season_length > 1 else 1
        if m == 1:
            P = Q = D = 0
        lags = self._lags()
        w = _difference(y, lags)
        Z = _difference(X, lags) if X.shape[1] else X[len(y) - len(w) :]
        const = (d + D <= 1) if self.include_constant is None else self.include_constant
        k = X.shape[1]
        design = (
            np.column_stack([np.ones(len(w))] * const + [Z])
            if (const or k)
            else np.zeros((len(w), 0))
        )
        if len(w) < max(p + P * m, q + Q * m) + 5 + design.shape[1]:
            raise ValueError("serie demasiado corta para este orden")
        beta0 = _ols(design, w) if design.shape[1] else np.zeros(0)
        nb = design.shape[1]
        n_arma = p + P + q + Q

        def unpack(theta):
            beta = theta[:nb]
            i = nb
            phi, Phi = theta[i : i + p], theta[i + p : i + p + P]
            i += p + P
            th, Th = theta[i : i + q], theta[i + q : i + q + Q]
            a = _expand(phi, Phi, m, -1.0) if (p or P) else np.zeros(0)
            b = _expand(th, Th, m, 1.0) if (q or Q) else np.zeros(0)
            return beta, a, b

        start = max(len(_expand(np.zeros(p), np.zeros(P), m, -1.0)) if (p or P) else 0, 0)

        def sse(theta):
            beta, a, b = unpack(theta)
            if not _stationary(a) or not _stationary(-b):
                return 1e30
            u = w - (design @ beta if nb else 0.0)
            e = _arma_css(u, a, b)
            return float(np.dot(e[start:], e[start:]))

        x0 = np.r_[beta0, np.full(n_arma, 0.1)]
        bounds = [(None, None)] * nb + [(-0.98, 0.98)] * n_arma
        if n_arma or nb:
            res = minimize(sse, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
            theta = res.x if np.isfinite(res.fun) and res.fun < 1e29 else x0
        else:
            theta = x0
        beta, a, b = unpack(theta)
        u = w - (design @ beta if nb else 0.0)
        e = _arma_css(u, a, b)
        n_eff = len(w) - start
        s = max(float(np.dot(e[start:], e[start:])), 1e-12)
        npar = nb + n_arma + 1
        self.aicc_ = (
            n_eff * np.log(s / n_eff) + 2 * npar + 2 * npar * (npar + 1) / max(n_eff - npar - 1, 1)
        )
        self.sigma2_ = s / n_eff
        self._beta, self._a, self._b, self._u, self._e = beta, a, b, u, e
        self._const, self._y, self._X, self._lags_used = const, y, X, lags
        fitted_tail = y[len(y) - len(e) :] - e
        fitted_tail[:start] = np.nan
        self.fitted_ = np.r_[np.full(full_n - len(e), np.nan), fitted_tail]
        return self

    def predict(self, h, X_future=None):
        k = self._X.shape[1]
        Xf = _as2d(X_future, h) if k else np.zeros((h, 0))
        if k and Xf.shape[1] != k:
            raise ValueError(f"X_future debe tener {k} columnas")
        lags = self._lags_used
        if k:
            Zf = _difference(np.vstack([self._X, Xf]), lags)[-h:]
        else:
            Zf = np.zeros((h, 0))
        design_f = (
            np.column_stack([np.ones(h)] * self._const + [Zf])
            if (self._const or k)
            else np.zeros((h, 0))
        )
        reg = design_f @ self._beta if len(self._beta) else np.zeros(h)
        a, b = self._a, self._b
        u = list(self._u)
        e = list(self._e)
        uf = np.empty(h)
        for t in range(h):
            val = sum(a[i] * u[-i - 1] for i in range(len(a)) if len(u) > i)
            val += sum(b[j] * e[-j - 1] for j in range(len(b)) if len(e) > j)
            uf[t] = val
            u.append(val)
            e.append(0.0)
        return _integrate(self._y, reg + uf, lags)


class AutoARIMAX(LocalModel):
    """Selección automática de órdenes (Hyndman-Khandakar) con exógenas.

    d por KPSS sobre los residuos de la regresión; D por fuerza estacional (> 0.64);
    búsqueda paso a paso en (p, q, P, Q) minimizando AICc.
    """

    supports_exog = True

    def __init__(
        self,
        season_length: int = 1,
        max_p: int = 3,
        max_q: int = 3,
        max_P: int = 1,
        max_Q: int = 1,
        max_steps: int = 20,
        max_history: int | None = 1095,
        alias=None,
    ):
        super().__init__(alias or ("AutoARIMAX"))
        self.season_length = season_length
        self.max_p, self.max_q, self.max_P, self.max_Q = max_p, max_q, max_P, max_Q
        self.max_steps = max_steps
        self.max_history = max_history

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        n = len(y)
        X = _as2d(X, n)
        yh = y[-self.max_history :] if self.max_history else y
        Xh = X[-len(yh) :]
        m = self.season_length
        resid = (
            yh
            - (
                np.column_stack([np.ones(len(yh)), Xh])
                @ _ols(np.column_stack([np.ones(len(yh)), Xh]), yh)
            )
            if Xh.shape[1]
            else yh
        )
        D = 1 if (m > 1 and seasonal_strength(resid, m) > 0.64) else 0
        base = _difference(resid, [m] * D) if D else resid
        d = ndiffs(base, 2 - D if D else 2)
        seasonal = m > 1
        cache = {}

        def score(p, q, P, Q):
            key = (p, q, P, Q)
            if key not in cache:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        mod = ARIMAX((p, d, q), (P, D, Q), m, max_history=self.max_history).fit(
                            y, X if X.shape[1] else None
                        )
                    cache[key] = (mod.aicc_, mod)
                except (ValueError, np.linalg.LinAlgError):
                    cache[key] = (np.inf, None)
            return cache[key][0]

        start = (
            [(2, 2, 1, 1), (0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1)]
            if seasonal
            else [(2, 2, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)]
        )
        for c in start:
            score(*c)
        best = min(cache, key=lambda k: cache[k][0])
        for _ in range(self.max_steps):
            p, q, P, Q = best
            neigh = [
                (p + i, q + j, P + k, Q + dq)
                for i, j, k, dq in [
                    (1, 0, 0, 0),
                    (-1, 0, 0, 0),
                    (0, 1, 0, 0),
                    (0, -1, 0, 0),
                    (1, 1, 0, 0),
                    (-1, -1, 0, 0),
                    (0, 0, 1, 0),
                    (0, 0, -1, 0),
                    (0, 0, 0, 1),
                    (0, 0, 0, -1),
                ]
            ]
            neigh = [
                c
                for c in neigh
                if 0 <= c[0] <= self.max_p
                and 0 <= c[1] <= self.max_q
                and 0 <= c[2] <= (self.max_P if seasonal else 0)
                and 0 <= c[3] <= (self.max_Q if seasonal else 0)
            ]
            for c in neigh:
                score(*c)
            new_best = min(cache, key=lambda k: cache[k][0])
            if new_best == best:
                break
            best = new_best
        self.model_ = cache[best][1]
        if self.model_ is None:  # nada ajustó: caminata aleatoria con regresores
            self.model_ = ARIMAX((0, 1, 0), (0, 0, 0), 1, include_constant=False).fit(
                y, X if X.shape[1] else None
            )
        self.selected_ = self.model_.alias
        self.fitted_ = self.model_.fitted_
        return self

    def predict(self, h, X_future=None):
        return self.model_.predict(h, X_future)


# ============================================================================ ETSX


class ETSX(LocalModel):
    """Regresión lineal sobre exógenas + AutoETS sobre los residuos."""

    supports_exog = True

    def __init__(self, season_length: int = 7, ridge: float = 1e-3, alias=None):
        super().__init__(alias or "ETSX")
        self.season_length, self.ridge = season_length, ridge

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        X = _as2d(X, len(y))
        if X.shape[1]:
            self._mu, self._sd = X.mean(0), X.std(0) + 1e-9
            Zs = (X - self._mu) / self._sd
            # sin intercepto: el nivel lo absorbe ETS
            self._beta = _ols(Zs - Zs.mean(0), y - y.mean(), self.ridge)
            reg = (Zs - Zs.mean(0)) @ self._beta
            self._zmean = Zs.mean(0)
        else:
            reg = np.zeros(len(y))
            self._beta = None
        self._ets = AutoETS(self.season_length).fit(y - reg)
        self.fitted_ = self._ets.fitted_ + reg
        return self

    def predict(self, h, X_future=None):
        base = self._ets.predict(h)
        if self._beta is None:
            return base
        Zf = (_as2d(X_future, h) - self._mu) / self._sd - self._zmean
        return base + Zf @ self._beta


# ============================================================================ MSTLX


def _multi_seasonal_decompose(y: np.ndarray, periods: list[int], iterations: int = 2):
    """Descomposición aditiva con varias estacionalidades (medias móviles, iterativa)."""
    n = len(y)
    seasons = {m: np.zeros(n) for m in periods}
    for _ in range(iterations):
        for m in sorted(periods):
            if n < 2 * m:
                continue
            others = sum(seasons[o] for o in periods if o != m)
            x = y - others
            kernel = np.ones(m) / m if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5] / m
            trend = np.convolve(x, kernel, mode="same")
            half = len(kernel) // 2
            trend[:half], trend[-half:] = trend[half], trend[-half - 1]
            det = x - trend
            idx = np.arange(n) % m
            prof = np.array([det[idx == i].mean() for i in range(m)])
            seasons[m] = (prof - prof.mean())[idx]
    return seasons


class MSTLX(LocalModel):
    """Estacionalidades múltiples (p.ej. [24, 168] en horario) + modelo con exógenas
    (AutoARIMAX por defecto, o ETSX) sobre la serie desestacionalizada."""

    supports_exog = True

    def __init__(self, season_length=(7,), trend_model: str = "AutoARIMAX", alias=None):
        super().__init__(alias or "MSTLX")
        self.periods = [season_length] if isinstance(season_length, int) else list(season_length)
        self.trend_model = trend_model

    def fit(self, y, X=None):
        y = np.asarray(y, dtype=float)
        self._seasons = _multi_seasonal_decompose(y, self.periods)
        self._n = len(y)
        total = sum(self._seasons.values())
        tm = AutoARIMAX(season_length=1) if self.trend_model == "AutoARIMAX" else ETSX(1)
        self._trend = tm.fit(y - total, X)
        self.fitted_ = self._trend.fitted_ + total
        return self

    def predict(self, h, X_future=None):
        fc = self._trend.predict(h, X_future)
        for m, s in self._seasons.items():
            last = s[-m:]
            start = self._n % m
            idx = (np.arange(self._n, self._n + h) - (self._n - m)) % m
            fc = fc + last[idx] if start is not None else fc
        return fc


# ============================================================================ CalendarRegression


def _fourier(t: np.ndarray, period: float, K: int) -> np.ndarray:
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / period), np.cos(2 * np.pi * k * t / period)]
    return np.column_stack(cols) if cols else np.zeros((len(t), 0))


class CalendarRegression(LocalModel):
    """Tendencia lineal por tramos + términos de Fourier + exógenas, ajuste ridge.

    Pensado para el calendario colombiano: pase festivo/puente/quincena/prima/promo como
    exógenas; las estacionalidades semanal y anual van como Fourier. `log=True` modela
    log1p(y) (ventas siempre >= 0, efectos multiplicativos).
    """

    supports_exog = True

    def __init__(
        self,
        seasonalities=((7, 3), (365.25, 6)),
        n_changepoints: int = 15,
        changepoint_range: float = 0.8,
        alpha: float = 1.0,
        log: bool = False,
        alias=None,
    ):
        super().__init__(alias or "CalendarRegression")
        self.seasonalities = seasonalities
        self.n_changepoints, self.changepoint_range = n_changepoints, changepoint_range
        self.alpha, self.log = alpha, log

    def _design(self, t, X):
        cps = self._cps
        trend = [t[:, None] / self._tscale]
        if len(cps):
            trend.append(np.maximum(0, t[:, None] - cps[None, :]) / self._tscale)
        seas = [_fourier(t, p, K) for p, K in self.seasonalities if self._n >= 2 * p]
        return np.column_stack(trend + seas + ([X] if X.shape[1] else []))

    def fit(self, y, X=None):
        from sklearn.linear_model import Ridge

        y = np.asarray(y, dtype=float)
        self._n = n = len(y)
        X = _as2d(X, n)
        t = np.arange(n, dtype=float)
        self._tscale = max(n, 1)
        k = min(self.n_changepoints, max(n // 30, 0))
        self._cps = np.linspace(0, self.changepoint_range * n, k + 2)[1:-1] if k else np.array([])
        z = np.log1p(np.maximum(y, 0)) if self.log else y
        D = self._design(t, X)
        self._mu, self._sd = D.mean(0), D.std(0) + 1e-9
        self._reg = Ridge(alpha=self.alpha).fit((D - self._mu) / self._sd, z)
        fit = self._reg.predict((D - self._mu) / self._sd)
        self.fitted_ = np.expm1(fit) if self.log else fit
        return self

    def predict(self, h, X_future=None):
        t = np.arange(self._n, self._n + h, dtype=float)
        Xf = _as2d(X_future, h) if X_future is not None else np.zeros((h, 0))
        D = self._design(t, Xf)
        z = self._reg.predict((D - self._mu) / self._sd)
        return np.expm1(z) if self.log else z


# ============================================================================ CountGLM


class CountGLM(LocalModel):
    """GLM Poisson / Tweedie (enlace log) con tendencia, Fourier y exógenas.

    Para conteos e intermitentes con promociones: efecto multiplicativo, pronóstico >= 0.
    power=1 -> Poisson; 1<power<2 -> Tweedie (muchos ceros + montos variables).
    """

    supports_exog = True

    def __init__(
        self,
        power: float = 1.0,
        season_length: int = 7,
        K: int = 3,
        alpha: float = 1e-3,
        window: int | None = 365,
        alias=None,
    ):
        super().__init__(alias or ("PoissonGLM" if power == 1 else "TweedieGLM"))
        self.power, self.season_length, self.K = power, season_length, K
        self.alpha, self.window = alpha, window

    def _design(self, t, X):
        cols = [(t - self._t0)[:, None] / self._tscale]
        if self.season_length > 1:
            cols.append(_fourier(t, self.season_length, min(self.K, self.season_length // 2)))
        if X.shape[1]:
            cols.append((X - self._xmu) / self._xsd)
        return np.column_stack(cols)

    def fit(self, y, X=None):
        from sklearn.linear_model import PoissonRegressor, TweedieRegressor

        y = np.maximum(np.asarray(y, dtype=float), 0)
        n = len(y)
        X = _as2d(X, n)
        start = max(0, n - self.window) if self.window else 0
        t = np.arange(n, dtype=float)
        self._t0, self._tscale, self._n = t[start], max(n - start, 1), n
        self._xmu = X[start:].mean(0) if X.shape[1] else None
        self._xsd = X[start:].std(0) + 1e-9 if X.shape[1] else None
        D = self._design(t, X)
        if self.power == 1:
            self._glm = PoissonRegressor(alpha=self.alpha, max_iter=300)
        else:
            self._glm = TweedieRegressor(
                power=self.power, alpha=self.alpha, link="log", max_iter=300
            )
        if y[start:].sum() == 0:
            self._zero = True
            self.fitted_ = np.zeros(n)
            return self
        self._zero = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._glm.fit(D[start:], y[start:])
        self.fitted_ = np.r_[np.full(start, np.nan), self._glm.predict(D[start:])]
        return self

    def predict(self, h, X_future=None):
        if self._zero:
            return np.zeros(h)
        t = np.arange(self._n, self._n + h, dtype=float)
        Xf = _as2d(X_future, h) if self._xmu is not None else np.zeros((h, 0))
        return self._glm.predict(self._design(t, Xf))
