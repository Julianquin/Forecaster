"""Catálogo de modelos locales del núcleo propio."""

from forecaster.core.models.base import LocalModel
from forecaster.core.models.baselines import (
    HistoricAverage,
    Naive,
    RandomWalkWithDrift,
    SeasonalNaive,
    WindowAverage,
)
from forecaster.core.models.intermittent import (
    ADIDA,
    IMAPA,
    TSB,
    CrostonClassic,
    CrostonOptimized,
    CrostonSBA,
)
from forecaster.core.models.smoothing import ETS, AutoETS, SimpleExponentialSmoothing, Theta

SEASONAL = {"SeasonalNaive", "AutoETS", "Theta"}

REGISTRY: dict[str, type[LocalModel]] = {
    c.__name__: c
    for c in [
        Naive,
        SeasonalNaive,
        HistoricAverage,
        WindowAverage,
        RandomWalkWithDrift,
        SimpleExponentialSmoothing,
        AutoETS,
        Theta,
        CrostonClassic,
        CrostonSBA,
        CrostonOptimized,
        TSB,
        ADIDA,
        IMAPA,
    ]
}


def build_model(name: str, season_length: int = 7, **kwargs) -> LocalModel:
    if name not in REGISTRY:
        raise KeyError(f"Modelo '{name}' no existe en el núcleo. Disponibles: {sorted(REGISTRY)}")
    cls = REGISTRY[name]
    if name in SEASONAL:
        kwargs.setdefault("season_length", season_length)
    return cls(**kwargs)


__all__ = ["REGISTRY", "build_model", "LocalModel", "ETS", *REGISTRY.keys()]
