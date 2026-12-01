"""CLI del producto.  Uso: `forecaster --help`

forecaster demo-data                     # genera datos sintéticos en data/raw
forecaster validate data/raw/retail.parquet
forecaster forecast data/raw/retail.parquet --h 28
forecaster backtest data/raw/retail.parquet --models AutoETS,Theta
forecaster hierarchical data/raw/retail.parquet
forecaster anomalies data/raw/retail.parquet --level 99.9
forecaster benchmark data/raw/retail.parquet   # núcleo propio vs Nixtla (si está instalado)
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import typer

from forecaster.config import load_config, resolve_path
from forecaster.data.io import load_dataset, save_dataset

app = typer.Typer(help="Forecaster — forecasting retail para Colombia", no_args_is_help=True)


def _out(name: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    return resolve_path("data/processed") / f"{name}_{stamp}.parquet"


@app.command("demo-data")
def demo_data():
    """Genera datasets sintéticos (retail, tráfico, irregular) en data/raw/."""
    from forecaster.data.synthetic import (
        make_irregular_dataset,
        make_retail_dataset,
        make_traffic_dataset,
    )

    raw = resolve_path("data/raw")
    for name, fn in [
        ("retail_sintetico", make_retail_dataset),
        ("trafico_sintetico", make_traffic_dataset),
        ("irregular_sintetico", make_irregular_dataset),
    ]:
        p = save_dataset(fn(), raw / f"{name}.parquet")
        typer.echo(f"✓ {p.relative_to(resolve_path('.'))}")


@app.command()
def validate(path: Path, freq: str = "D"):
    """Valida el formato largo (unique_id, ds, y) y reporta calidad."""
    from forecaster.data.validation import validate_long_df

    typer.echo(str(validate_long_df(load_dataset(path), freq=freq)))


@app.command()
def forecast(
    path: Path,
    h: int = typer.Option(None, help="Horizonte (default config)"),
    ml: bool = typer.Option(True, help="Incluir modelo global LightGBM"),
    engine: str = typer.Option(None, help="native | nixtla"),
):
    """Pipeline de demanda: clasifica, hace backtest, elige mejor modelo por serie y pronostica."""
    from forecaster.usecases.demand import run_demand_pipeline

    cfg = load_config()
    h = h or cfg["forecast"]["horizon"]
    df = load_dataset(path)
    t = time.time()
    res = run_demand_pipeline(
        df,
        h=h,
        level=cfg["forecast"]["levels"],
        use_ml=ml,
        n_windows=cfg["backtest"]["n_windows"],
        engine=engine or cfg["engine"],
    )
    typer.echo(res["leaderboard"].round(2).to_string())
    out = save_dataset(res["forecast"], _out("forecast"))
    typer.echo(f"\n✓ {len(res['forecast'])} filas -> {out}  ({time.time() - t:.0f}s)")


@app.command()
def backtest(
    path: Path,
    models: str = "AutoETS,Theta,SeasonalNaive",
    h: int = 28,
    n_windows: int = 3,
    engine: str = "native",
):
    """Backtest de modelos locales y leaderboard."""
    from forecaster.core.metrics import evaluate, leaderboard
    from forecaster.engines import get_local_engine

    df = load_dataset(path)[["unique_id", "ds", "y"]]
    eng = get_local_engine(models.split(","), engine=engine)
    cv = eng.cross_validation(df, h=h, n_windows=n_windows, step_size=h)
    typer.echo(leaderboard(evaluate(cv, train_df=df)).round(2).to_string())


@app.command()
def hierarchical(path: Path, levels: str = "region;region,store;region,store,item", h: int = 28):
    """Pronóstico jerárquico reconciliado y error por nivel."""
    from forecaster.usecases.hierarchical import forecast_hierarchical

    spec = [lv.split(",") for lv in levels.split(";")]
    res = forecast_hierarchical(load_dataset(path), spec, h=h)
    typer.echo(res["evaluation_by_level"].to_string())
    save_dataset(res["forecast"], _out("hierarchical"))


@app.command()
def anomalies(path: Path, level: float = 99.9, direction: str = "both", method: str = "local"):
    """Detección de anomalías en el histórico."""
    from forecaster.usecases.anomalies import AnomalyConfig, detect_global, detect_local

    df = load_dataset(path)
    cfg = AnomalyConfig(level=level, direction=direction)
    res = detect_local(df, cfg) if method == "local" else detect_global(df, cfg)
    alerts = res[res.anomaly]
    typer.echo(f"{len(alerts)} anomalías en {alerts.unique_id.nunique()} series")
    typer.echo(alerts[["unique_id", "ds", "y", "expected", "lo", "hi"]].tail(20).to_string())
    save_dataset(res, _out("anomalies"))


@app.command()
def benchmark(
    path: Path,
    models: str = "AutoETS,Theta,SeasonalNaive,CrostonSBA",
    h: int = 28,
    n_windows: int = 2,
    max_series: int = 50,
):
    """Compara núcleo propio vs Nixtla (precisión y tiempo). Requiere extra [nixtla]."""
    from forecaster.core.metrics import evaluate
    from forecaster.engines import get_local_engine, nixtla_available

    df = load_dataset(path)[["unique_id", "ds", "y"]]
    ids = df.unique_id.drop_duplicates().head(max_series)
    df = df[df.unique_id.isin(ids)]
    engines = ["native"] + (["nixtla"] if nixtla_available() else [])
    rows = []
    for e in engines:
        t = time.time()
        cv = get_local_engine(models.split(","), engine=e).cross_validation(
            df, h=h, n_windows=n_windows, step_size=h
        )
        secs = time.time() - t
        ev = evaluate(cv, metrics=("mae", "wape")).groupby("model")[["mae", "wape"]].mean()
        rows.append(ev.assign(engine=e, seconds=round(secs, 1)).reset_index())
    out = pd.concat(rows).pivot(index="model", columns="engine", values=["wape", "mae"])
    typer.echo(out.round(2).to_string())
    typer.echo(
        {r.engine: r.seconds for r in pd.concat(rows).drop_duplicates("engine").itertuples()}
    )


@app.command()
def ingest(
    dataset: str = typer.Argument(..., help="m5 | favorita | walmart | electricity | m4 | all"),
):
    """Convierte datasets públicos de data/raw/DATA FORECAST al formato canónico (data/interim)."""
    from forecaster.data.loaders import DATASETS

    names = list(DATASETS) if dataset == "all" else [dataset]
    for n in names:
        t = time.time()
        DATASETS[n]()
        typer.echo(f"✓ {n} ({time.time() - t:.0f}s)")


@app.command("bench-m4")
def bench_m4(group: str = "Hourly", n_series: int = typer.Option(None, help="Muestra aleatoria")):
    """Benchmark M4 (sMAPE, MASE en el test oficial): núcleo propio vs Nixtla."""
    from forecaster.benchmarks import run_m4, summarize

    res = run_m4(group, n_series=n_series)
    typer.echo(summarize(res).to_string())
    typer.echo(res.groupby("engine").seconds.first().to_dict())


@app.command("bench-m5")
def bench_m5(stores: str = "CA_1", start: str = "2014-01-01", ml: bool = True):
    """Holdout oficial M5 (28 días): modelos locales + LightGBM global con precio/SNAP/eventos."""
    from forecaster.benchmarks import run_m5

    res = run_m5(stores=tuple(stores.split(",")), start=start, use_ml=ml)
    typer.echo(res["board"].to_string())
    typer.echo(f"series: {res['n_series']} · tiempos: {res['times']}")


if __name__ == "__main__":
    app()
