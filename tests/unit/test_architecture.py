"""Reglas de arquitectura (ADR 0002): el producto no depende de Nixtla."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NIXTLA = re.compile(
    r"^\s*(from|import)\s+(statsforecast|mlforecast|hierarchicalforecast|neuralforecast|"
    r"coreforecast|utilsforecast|nixtla)\b",
    re.M,
)
ALLOWED = {ROOT / "src/forecaster/engines/nixtla_adapter.py"}


def test_no_nixtla_imports_outside_adapter():
    offenders = [
        str(p.relative_to(ROOT))
        for folder in ("src", "app")
        for p in (ROOT / folder).rglob("*.py")
        if p not in ALLOWED and NIXTLA.search(p.read_text())
    ]
    # engines/__init__.py solo importa statsforecast dentro de nixtla_available() (try/except)
    offenders = [o for o in offenders if o != "src/forecaster/engines/__init__.py"]
    assert not offenders, f"Importaciones de Nixtla fuera del adaptador: {offenders}"
