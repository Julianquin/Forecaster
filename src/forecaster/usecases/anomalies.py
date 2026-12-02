"""Casos de uso de detección de anomalías:

- Online (Real-Time) Anomaly Detection: `OnlineDetector` procesa observaciones en streaming;
  pronostica 1 paso con la historia hasta t-1 y marca si y_t cae fuera del intervalo.
- Controlling the Anomaly Detection Process: parámetros `level` (sensibilidad), `direction`
  (solo caídas, solo picos o ambos), `min_consecutive` (alertar solo si persiste),
  `min_history` y `refit_every` (coste vs adaptación).
- Local vs Global: `detect_local` (un modelo por serie, intervalos sobre residuos propios)
  vs `detect_global` (modelo global ML; umbral conformal con residuos escalados de TODAS
  las series). Global detecta mejor en series cortas/nuevas; local respeta la dinámica
  propia de cada serie.

Uso retail: caídas de ventas por quiebre de stock o falla de POS, picos por error de
carga de datos, fraude en devoluciones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from forecaster.core import GlobalMLForecaster
from forecaster.core.models import build_model
from forecaster.engines import get_local_engine


@dataclass
class AnomalyConfig:
    level: float = 99.0  # % del intervalo; mayor = menos alertas
    direction: str = "both"  # both | up | down
    min_consecutive: int = 1  # alertar solo si hay k anomalías seguidas
    min_history: int = 56  # no evaluar hasta tener esta historia


def _flag(y, lo, hi, cfg: AnomalyConfig) -> np.ndarray:
    up = y > hi
    down = y < lo
    raw = {"both": up | down, "up": up, "down": down}[cfg.direction]
    if cfg.min_consecutive <= 1:
        return raw
    out = np.zeros_like(raw)
    run = 0
    for i, r in enumerate(raw):
        run = run + 1 if r else 0
        if run >= cfg.min_consecutive:
            out[i - cfg.min_consecutive + 1 : i + 1] = True
    return out


def _postprocess(df: pd.DataFrame, lo: str, hi: str, cfg: AnomalyConfig) -> pd.DataFrame:
    df = df.copy()
    df["_pos"] = df.groupby("unique_id").cumcount()
    parts = []
    for _uid, g in df.groupby("unique_id"):
        flag = _flag(g["y"].to_numpy(), g[lo].to_numpy(), g[hi].to_numpy(), cfg)
        flag &= g["_pos"].to_numpy() >= cfg.min_history
        flag &= np.isfinite(g[lo].to_numpy())
        parts.append(g.assign(anomaly=flag))
    return pd.concat(parts).drop(columns="_pos")


def _trimmed_std(r: pd.Series, trim: float = 0.01) -> float:
    r = r.dropna()
    if len(r) < 10:
        return float(r.std()) if len(r) > 1 else np.nan
    lo, hi = r.quantile([trim / 2, 1 - trim / 2])
    return float(r[(r >= lo) & (r <= hi)].std())


# --------------------------------------------------------------------------- batch: local/global
def detect_local(
    df: pd.DataFrame,
    cfg: AnomalyConfig | None = None,
    model: str = "AutoETS",
    season_length: int = 7,
    engine: str = "native",
) -> pd.DataFrame:
    cfg = cfg or AnomalyConfig()
    eng = get_local_engine([model], season_length=season_length, engine=engine, nonnegative=False)
    eng.forecast(df[["unique_id", "ds", "y"]], h=1, fitted=True)
    fit = eng.forecast_fitted_values()[["unique_id", "ds", "y", model]].rename(
        columns={model: "expected"}
    )
    # sigma por serie con desviación recortada: las propias anomalías no inflan el umbral.
    # (La MAD no sirve: en series intermitentes vale 0 y todo se vuelve anomalía.)
    resid = fit["y"] - fit["expected"]
    sigma = resid.groupby(fit["unique_id"]).transform(_trimmed_std)
    half = norm.ppf(0.5 + cfg.level / 200) * sigma
    fit["lo"], fit["hi"] = fit["expected"] - half, fit["expected"] + half
    return _postprocess(fit, "lo", "hi", cfg)


def detect_global(
    df: pd.DataFrame,
    cfg: AnomalyConfig | None = None,
    exog: list[str] | None = None,
    static: list[str] | None = None,
) -> pd.DataFrame:
    cfg = cfg or AnomalyConfig()
    ml = GlobalMLForecaster(exog=exog, static=static, alias="expected", nonnegative=False)
    ml.fit(df)
    fit = ml.forecast_fitted_values().merge(ml.scales_, left_on="unique_id", right_index=True)
    resid_scaled = (fit["y"] - fit["expected"]) / fit["scale"]
    q = np.nanquantile(np.abs(resid_scaled), cfg.level / 100)  # umbral común a todas las series
    fit["lo"] = fit["expected"] - q * fit["scale"]
    fit["hi"] = fit["expected"] + q * fit["scale"]
    return _postprocess(fit, "lo", "hi", cfg).drop(columns="scale")


# --------------------------------------------------------------------------- online
class OnlineDetector:
    """Detector en streaming para una serie. Re-ajusta cada `refit_every` observaciones.

    det = OnlineDetector(AnomalyConfig(level=99), model="AutoETS")
    det.warm_start(historia)
    for y in stream: alerta = det.update(ds, y)
    """

    def __init__(
        self,
        cfg: AnomalyConfig | None = None,
        model: str = "AutoETS",
        season_length: int = 7,
        refit_every: int = 14,
        window: int = 365,
    ):
        cfg = cfg or AnomalyConfig()
        self.cfg, self.model_name = cfg, model
        self.season_length, self.refit_every, self.window = season_length, refit_every, window
        self.history: list[float] = []
        self._pending: list[float] = []
        self._run = 0
        self._z = norm.ppf(0.5 + cfg.level / 200)

    def _refit(self):
        y = np.asarray(self.history[-self.window :], dtype=float)
        self.model_ = build_model(self.model_name, season_length=self.season_length).fit(y)
        resid = y - self.model_.fitted_
        self.sigma_ = float(np.nanstd(resid))
        self._pending = list(self.model_.predict(self.refit_every))
        self._since = 0

    def warm_start(self, y) -> OnlineDetector:
        self.history = list(map(float, y))
        self._refit()
        return self

    def update(self, ds, y: float) -> dict:
        y = float(y)
        enough = len(self.history) >= self.cfg.min_history
        if enough and self._since >= len(self._pending):
            self._refit()
        if enough:
            expected = self._pending[self._since]
            # incertidumbre crece con pasos desde el último re-ajuste
            half = self._z * self.sigma_ * np.sqrt(self._since + 1)
            lo, hi = expected - half, expected + half
            up, down = y > hi, y < lo
            is_out = {"both": up or down, "up": up, "down": down}[self.cfg.direction]
            self._since += 1
        else:
            expected = lo = hi = np.nan
            is_out = False
        self._run = self._run + 1 if is_out else 0
        alert = self._run >= self.cfg.min_consecutive
        # la anomalía no contamina la historia: se reemplaza por lo esperado
        self.history.append(expected if (is_out and np.isfinite(expected)) else y)
        if enough and self._since >= self.refit_every:
            self._refit()
        return {
            "ds": ds,
            "y": y,
            "expected": expected,
            "lo": lo,
            "hi": hi,
            "is_outlier": bool(is_out),
            "alert": bool(alert),
        }


def run_online(
    df: pd.DataFrame, cfg: AnomalyConfig | None = None, warmup: int = 180, **kwargs
) -> pd.DataFrame:
    """Simula streaming sobre cada serie: warm-start con `warmup` puntos y luego punto a punto."""
    out = []
    for uid, g in df.sort_values("ds").groupby("unique_id"):
        det = OnlineDetector(cfg, **kwargs).warm_start(g["y"].iloc[:warmup])
        recs = [
            det.update(ds, y)
            for ds, y in zip(g["ds"].iloc[warmup:], g["y"].iloc[warmup:], strict=True)
        ]
        out.append(pd.DataFrame(recs).assign(unique_id=uid))
    return pd.concat(out, ignore_index=True)


def score_detection(pred: pd.DataFrame, truth: pd.DataFrame, flag_col: str = "anomaly") -> dict:
    """Precision/recall contra etiquetas `is_anomaly` (datos sintéticos o etiquetados)."""
    m = pred.merge(truth[["unique_id", "ds", "is_anomaly"]], on=["unique_id", "ds"])
    tp = int(((m[flag_col] == 1) & (m.is_anomaly == 1)).sum())
    fp = int(((m[flag_col] == 1) & (m.is_anomaly == 0)).sum())
    fn = int(((m[flag_col] == 0) & (m.is_anomaly == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def tune_level(
    df: pd.DataFrame,
    levels=(95, 99, 99.5, 99.9),
    method: str = "local",
    base_cfg: AnomalyConfig | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Controlling the process: precisión/recall/alertas por nivel de confianza.

    Requiere etiquetas `is_anomaly` (históricas o de un piloto con el cliente). Con la tasa
    base real de anomalías muy baja (<1%), niveles bajos generan sobre todo falsas alarmas:
    elegir el nivel según el costo de revisar una alerta vs el de perder una anomalía.
    """
    base_cfg = base_cfg or AnomalyConfig()
    rows = []
    for lv in levels:
        cfg = AnomalyConfig(
            level=lv,
            direction=base_cfg.direction,
            min_consecutive=base_cfg.min_consecutive,
            min_history=base_cfg.min_history,
        )
        pred = (
            detect_local(df, cfg, **kwargs)
            if method == "local"
            else detect_global(df, cfg, **kwargs)
        )
        sc = score_detection(pred, df)
        rows.append({"level": lv, "alerts": sc["tp"] + sc["fp"], **sc})
    return pd.DataFrame(rows)


def retail_alerts(
    df: pd.DataFrame,
    cfg: AnomalyConfig | None = None,
    since: pd.Timestamp | None = None,
    explain_cols=("promo", "quincena", "festivo", "puente", "prima"),
    min_expected_zero: float = 5.0,
    season_length: int = 7,
) -> pd.DataFrame:
    """Alertas para el cliente (lo que se muestra en el portal), no el detector crudo.

    1. Desvíos fuera del intervalo del modelo local que NO explica el calendario ni una
       promoción ese día (un pico en quincena no es noticia para el cliente).
    2. Venta en cero en un producto que normalmente vende (esperado >= `min_expected_zero`):
       posible quiebre de stock o falla del punto de venta, aunque caiga dentro del intervalo.
    Devuelve: unique_id, ds, y, expected, kind (pico | caida | cero), reason.
    """
    cfg = cfg or AnomalyConfig()
    res = detect_local(df, cfg, season_length=season_length)
    cols = [c for c in explain_cols if c in df.columns]
    res = res.merge(df[["unique_id", "ds", *cols]], on=["unique_id", "ds"], how="left")
    explained = res[cols].fillna(0).sum(axis=1) > 0 if cols else False
    dev = res["anomaly"] & ~explained
    zero = (res["y"] == 0) & (res["expected"] >= min_expected_zero)
    out = res[dev | zero].copy()
    out["kind"] = np.where(
        out["y"] == 0, "cero", np.where(out["y"] > out["expected"], "pico", "caida")
    )
    reasons = {
        "cero": "Venta en cero en un producto de alta rotación: posible quiebre o falla del POS",
        "pico": "Venta muy por encima de lo esperado sin promoción ni fecha especial",
        "caida": "Venta muy por debajo de lo esperado sin causa de calendario",
    }
    out["reason"] = out["kind"].map(reasons)
    if since is not None:
        out = out[out["ds"] > since]
    return out[["unique_id", "ds", "y", "expected", "kind", "reason"]].reset_index(drop=True)
