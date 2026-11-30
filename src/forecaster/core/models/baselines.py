"""Modelos de referencia: todo modelo serio debe ganarles en backtest."""

from __future__ import annotations

import numpy as np

from forecaster.core.models.base import LocalModel


class Naive(LocalModel):
    def fit(self, y):
        self._last = y[-1]
        self.fitted_ = np.r_[np.nan, y[:-1]]
        return self

    def predict(self, h):
        return np.full(h, self._last, dtype=float)


class SeasonalNaive(LocalModel):
    def __init__(self, season_length: int = 7, alias=None):
        super().__init__(alias)
        self.season_length = season_length

    def fit(self, y):
        m = self.season_length
        if len(y) < m:
            self._season = np.full(m, y[-1])
        else:
            self._season = y[-m:].astype(float)
        self.fitted_ = (
            np.r_[np.full(min(m, len(y)), np.nan), y[:-m]]
            if len(y) > m
            else (np.full(len(y), np.nan))
        )
        return self

    def predict(self, h):
        reps = int(np.ceil(h / self.season_length))
        return np.tile(self._season, reps)[:h]


class HistoricAverage(LocalModel):
    def fit(self, y):
        self._mean = float(np.mean(y))
        csum = np.cumsum(y)
        self.fitted_ = np.r_[np.nan, csum[:-1] / np.arange(1, len(y))]
        return self

    def predict(self, h):
        return np.full(h, self._mean)


class WindowAverage(LocalModel):
    def __init__(self, window_size: int = 28, alias=None):
        super().__init__(alias)
        self.window_size = window_size

    def fit(self, y):
        w = self.window_size
        self._mean = float(np.mean(y[-w:]))
        roll = np.convolve(y, np.ones(w) / w, mode="valid")  # media de y[t-w+1..t]
        fitted = np.full(len(y), np.nan)
        fitted[w:] = roll[:-1]
        self.fitted_ = fitted
        return self

    def predict(self, h):
        return np.full(h, self._mean)


class RandomWalkWithDrift(LocalModel):
    def fit(self, y):
        n = len(y)
        self._last = y[-1]
        self._drift = (y[-1] - y[0]) / (n - 1) if n > 1 else 0.0
        self.fitted_ = np.r_[np.nan, y[:-1] + self._drift]
        return self

    def predict(self, h):
        return self._last + self._drift * np.arange(1, h + 1)
