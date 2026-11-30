"""Carga de configuración: conf/config.yaml + overrides opcionales por caso de uso."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "conf" / "config.yaml"


def _deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, use_case: str | None = None) -> dict[str, Any]:
    """Lee la config global y, si existe, mezcla conf/use_cases/<use_case>.yaml encima."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    if use_case:
        uc_path = ROOT / "conf" / "use_cases" / f"{use_case}.yaml"
        if uc_path.exists():
            with open(uc_path) as f:
                cfg = _deep_update(cfg, yaml.safe_load(f) or {})
    return cfg


def resolve_path(rel: str) -> Path:
    """Rutas siempre relativas a la raíz del repo."""
    return ROOT / rel
