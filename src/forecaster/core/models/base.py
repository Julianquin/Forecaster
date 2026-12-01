"""Interfaz de modelos locales (uno por serie).

Contrato:
    model = Modelo(...).clone()
    model.fit(y)            # y: np.ndarray 1D float, sin NaN
    model.fitted_           # np.ndarray (len(y),) pronóstico 1-paso in-sample (NaN si no aplica)
    model.predict(h)        # np.ndarray (h,)

Modelos con exógenas (`supports_exog = True`):
    model.fit(y, X)         # X: np.ndarray (len(y), k) exógenas conocidas a futuro
    model.predict(h, X_future)  # X_future: (h, k)
"""

from __future__ import annotations

import copy

import numpy as np


class LocalModel:
    supports_exog: bool = False

    def __init__(self, alias: str | None = None):
        self.alias = alias or type(self).__name__
        self.fitted_: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> LocalModel:  # pragma: no cover - interfaz
        raise NotImplementedError

    def predict(self, h: int) -> np.ndarray:  # pragma: no cover - interfaz
        raise NotImplementedError

    def clone(self) -> LocalModel:
        new = copy.copy(self)
        new.fitted_ = None
        return new

    def __repr__(self) -> str:
        return f"{type(self).__name__}(alias={self.alias!r})"
