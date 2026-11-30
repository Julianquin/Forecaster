"""Selección de motor: 'native' (núcleo propio, por defecto) o 'nixtla' (opcional).

El resto del producto solo habla con la interfaz común (forecast / cross_validation /
forecast_fitted_values), así que cambiar de motor no cambia los casos de uso.
"""

from __future__ import annotations

from forecaster.core import LocalEngine
from forecaster.core.models import build_model


def nixtla_available() -> bool:
    try:
        import statsforecast  # noqa: F401

        return True
    except ImportError:
        return False


def get_local_engine(
    model_names: list[str],
    freq="D",
    season_length: int = 7,
    engine: str = "native",
    n_jobs: int = -1,
    nonnegative: bool = True,
):
    if engine == "native":
        models = [build_model(n, season_length=season_length) for n in model_names]
        return LocalEngine(models, freq=freq, n_jobs=n_jobs, nonnegative=nonnegative)
    if engine == "nixtla":
        if not nixtla_available():
            raise ImportError("Motor 'nixtla' no instalado: pip install -e '.[nixtla]'")
        from forecaster.engines.nixtla_adapter import NixtlaLocalEngine

        return NixtlaLocalEngine(
            model_names,
            freq=freq,
            season_length=season_length,
            n_jobs=n_jobs,
            nonnegative=nonnegative,
        )
    raise ValueError(f"Motor desconocido: {engine}")
