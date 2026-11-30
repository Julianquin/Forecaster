import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ["FORECASTER_API_TOKEN"] = "test-token"
from app.api import app  # noqa: E402

client = TestClient(app)
HEAD = {"x-api-token": "test-token"}


def _payload(n=120):
    y = 50 + 10 * np.sin(np.arange(n) * 2 * np.pi / 7)
    days = np.datetime64("2026-01-01") + np.arange(n)
    return [
        {"unique_id": "tienda1/sku1", "ds": str(d), "y": float(v)}
        for d, v in zip(days, y, strict=True)
    ]


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_auth_required():
    assert client.post("/forecast", json={"data": _payload()}).status_code == 401


def test_forecast_endpoint():
    r = client.post("/forecast", headers=HEAD, json={"data": _payload(), "h": 7})
    assert r.status_code == 200
    assert len(r.json()["forecast"]) == 7
