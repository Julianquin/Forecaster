"""Modelos neuronales globales con exógenas futuras, históricas y estáticas (PyTorch).

Requiere el extra [neural]. CPU o GPU según `device` ("auto" por defecto). Ver
forecaster.core.device para instalar PyTorch con CUDA (RTX 50xx: CUDA >= 12.8).
"""

from forecaster.core.neural.forecaster import NeuralForecaster

__all__ = ["NeuralForecaster"]
