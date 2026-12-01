"""Selección de dispositivo de cómputo: `auto` (GPU si hay, si no CPU), `cpu`, `cuda`, `mps`.

Se configura en conf/config.yaml -> compute.device, o por variable de entorno
FORECASTER_DEVICE (tiene prioridad). El mismo código corre en una laptop sin GPU y en una
con RTX 5090.

Nota RTX 50xx (Blackwell, sm_120): requiere PyTorch con CUDA >= 12.8:
    pip install torch --index-url https://download.pytorch.org/whl/cu128
"""

from __future__ import annotations

import os


def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_device(device: str | None = "auto") -> str:
    """Devuelve 'cuda', 'mps' o 'cpu'. Si se pide 'cuda' y no hay GPU, avisa y usa CPU."""
    device = (os.getenv("FORECASTER_DEVICE") or device or "auto").lower()
    if not torch_available():
        return "cpu"
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        import warnings

        warnings.warn("Se pidió CUDA pero no hay GPU visible; se usa CPU", stacklevel=2)
        return "cpu"
    return device


def device_info() -> dict:
    """Diagnóstico para la bitácora / soporte: versión de torch, CUDA y GPU detectada."""
    info = {"device": resolve_device("auto"), "torch": None, "cuda": None, "gpu": None}
    if torch_available():
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            info["compute_capability"] = f"sm_{cap[0]}{cap[1]}"
    return info


def gbm_device_params(library: str, device: str) -> dict:
    """Parámetros de GPU para boosters (solo si device == 'cuda').

    - xgboost >= 2: device='cuda' (incluido en la rueda pip).
    - catboost: task_type='GPU'.
    - lightgbm: la rueda pip es solo CPU (GPU requiere compilarlo) -> CPU siempre.
    """
    if device != "cuda":
        return {}
    return {
        "xgboost": {"device": "cuda", "tree_method": "hist"},
        "catboost": {"task_type": "GPU"},
    }.get(library, {})
