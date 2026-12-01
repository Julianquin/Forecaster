"""Ingesta de datasets públicos de referencia al esquema canónico (unique_id, ds, y, ...).

Fuente: data/raw/DATA FORECAST/ (inmutable). Salida: data/interim/<dataset>/*.parquet.
Se usa DuckDB para los archivos grandes (M5 ~59M filas, Favorita ~125M filas) sin cargarlos
completos en memoria. Cada `ingest_*` es idempotente: si el parquet existe, no rehace nada
salvo `force=True`. Cada `load_*` lee el parquet con filtros opcionales.

| Dataset | Dominio | Frecuencia | Casos de uso que habilita |
|---|---|---|---|
| M5 (Walmart 2020) | retail EE.UU., 30.490 ítems-tienda | diaria | demanda, intermitente, jerárquico, precios/what-if (sell_prices), eventos/SNAP |
| Favorita (Ecuador) | supermercados, 54 tiendas | diaria | demanda, promociones (onpromotion), tráfico (transactions), señales (petróleo), festivos LatAm |
| Walmart 2014 | ventas semanales tienda×depto | semanal | jerárquico, markdowns (promos), señales (clima, CPI, combustible) |
| Electricidad (UCI) | 370 clientes, 15 min | horaria (agregada) | tráfico/carga horaria, anomalías online, acotados |
| M4 | 100k series mixtas | H/D/W/M/Q/Y | benchmark estadístico estándar del núcleo |
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from forecaster.config import resolve_path

RAW = resolve_path("data/raw/DATA FORECAST")
INTERIM = resolve_path("data/interim")


def _duck():
    import duckdb

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET enable_progress_bar=false")
    con.execute("SET memory_limit='8GB'")  # máquina de 15 GB; el resto se vuelca a disco
    tmp = INTERIM / ".duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{_sql_path(tmp)}'")
    return con


def _out(dataset: str, name: str) -> Path:
    p = INTERIM / dataset / f"{name}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _sql_path(p: Path) -> str:
    return str(p).replace("'", "''")


# ============================================================================ M5
def ingest_m5(force: bool = False) -> Path:
    """M5 ancho (d_1..d_1941) -> largo con calendario (eventos, SNAP) y precio diario."""
    out = _out("m5", "m5_long")
    if out.exists() and not force:
        return out
    src = RAW / "M5"
    con = _duck()
    con.execute(f"""
    COPY (
      WITH sales AS (
        UNPIVOT (SELECT * EXCLUDE (id) FROM read_csv_auto('{_sql_path(src / "sales_train_evaluation.csv")}'))
        ON COLUMNS('^d_') INTO NAME d VALUE y
      ),
      cal AS (SELECT * FROM read_csv_auto('{_sql_path(src / "calendar.csv")}')),
      prices AS (SELECT * FROM read_csv_auto('{_sql_path(src / "sell_prices.csv")}'))
      SELECT
        s.store_id || '/' || s.item_id            AS unique_id,
        CAST(c.date AS DATE)                      AS ds,
        CAST(s.y AS FLOAT)                        AS y,
        s.state_id AS state, s.store_id AS store, s.cat_id AS cat, s.dept_id AS dept,
        s.item_id AS item,
        CAST(p.sell_price AS FLOAT)               AS price,
        CASE WHEN c.event_name_1 IS NOT NULL THEN 1 ELSE 0 END AS event,
        COALESCE(c.event_type_1, 'none')          AS event_type,
        CAST(CASE s.state_id WHEN 'CA' THEN c.snap_CA WHEN 'TX' THEN c.snap_TX
             ELSE c.snap_WI END AS TINYINT)       AS snap
      FROM sales s
      JOIN cal c ON s.d = c.d
      LEFT JOIN prices p ON p.store_id = s.store_id AND p.item_id = s.item_id
                        AND p.wm_yr_wk = c.wm_yr_wk
    ) TO '{_sql_path(out)}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    return out


def load_m5(
    stores: list[str] | None = None,
    cats: list[str] | None = None,
    depts: list[str] | None = None,
    start: str | None = None,
    drop_before_first_sale: bool = True,
) -> pd.DataFrame:
    """Carga un subconjunto de M5. Recorta cada serie antes de su primera venta / precio
    (el ítem aún no existía en la tienda: esos ceros no son demanda)."""
    path = ingest_m5()
    where = []
    if stores:
        where.append("store IN (" + ",".join(f"'{s}'" for s in stores) + ")")
    if cats:
        where.append("cat IN (" + ",".join(f"'{c}'" for c in cats) + ")")
    if depts:
        where.append("dept IN (" + ",".join(f"'{d}'" for d in depts) + ")")
    if start:
        where.append(f"ds >= DATE '{start}'")
    sql = f"SELECT * FROM '{_sql_path(path)}'" + (" WHERE " + " AND ".join(where) if where else "")
    df = _duck().execute(sql).df()
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    if drop_before_first_sale:
        started = df["price"].notna().groupby(df["unique_id"]).cummax()
        df = df[started].copy()
        df["price"] = df.groupby("unique_id")["price"].ffill()
    return df.reset_index(drop=True)


# ============================================================================ Favorita
def _extract_7z(archive: Path, dest: Path) -> None:
    import py7zr

    dest.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive, "r") as z:
        z.extractall(dest)


def ingest_favorita(force: bool = False) -> dict[str, Path]:
    """Favorita: train (125M filas) -> parquet; agregado tienda×familia diario con
    % de ítems en promo; transacciones (tráfico), petróleo y festivos (Ecuador)."""
    src = RAW / "favorita-grocery-sales-forecasting"
    ext = INTERIM / "favorita" / "extracted"
    outs = {
        k: _out("favorita", k)
        for k in ("store_family", "transactions", "oil", "holidays", "stores")
    }
    if all(p.exists() for p in outs.values()) and not force:
        return outs
    for name in ("items", "stores", "oil", "holidays_events", "transactions"):
        if not (ext / f"{name}.csv").exists():
            _extract_7z(src / f"{name}.csv.7z", ext)
    train_csv = src / "train.csv" / "train.csv"
    con = _duck()
    con.execute(f"""
    COPY (
      WITH t AS (
        SELECT CAST(date AS DATE) AS ds, store_nbr, item_nbr, unit_sales,
               CASE WHEN onpromotion = 'True' THEN 1 ELSE 0 END AS promo
        FROM read_csv('{_sql_path(train_csv)}', header=true,
          columns={{'id':'BIGINT','date':'DATE','store_nbr':'INTEGER','item_nbr':'BIGINT',
                    'unit_sales':'DOUBLE','onpromotion':'VARCHAR'}})
      ),
      it AS (SELECT * FROM read_csv_auto('{_sql_path(ext / "items.csv")}'))
      SELECT CAST(t.store_nbr AS VARCHAR) || '/' || it.family AS unique_id, t.ds,
             SUM(GREATEST(t.unit_sales, 0))   AS y,
             AVG(t.promo)                     AS promo_share,
             COUNT(*)                         AS n_items_sold,
             CAST(t.store_nbr AS VARCHAR)     AS store,
             it.family                        AS family
      FROM t JOIN it ON t.item_nbr = it.item_nbr
      GROUP BY ALL
    ) TO '{_sql_path(outs["store_family"])}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    con.execute(f"""COPY (SELECT CAST(store_nbr AS VARCHAR) AS unique_id, CAST(date AS DATE) AS ds,
        CAST(transactions AS DOUBLE) AS y FROM read_csv_auto('{_sql_path(ext / "transactions.csv")}'))
        TO '{_sql_path(outs["transactions"])}' (FORMAT PARQUET)""")
    con.execute(f"""COPY (SELECT CAST(date AS DATE) AS ds, dcoilwtico AS oil
        FROM read_csv_auto('{_sql_path(ext / "oil.csv")}')) TO '{_sql_path(outs["oil"])}' (FORMAT PARQUET)""")
    con.execute(f"""COPY (SELECT * FROM read_csv_auto('{_sql_path(ext / "holidays_events.csv")}'))
        TO '{_sql_path(outs["holidays"])}' (FORMAT PARQUET)""")
    con.execute(f"""COPY (SELECT * FROM read_csv_auto('{_sql_path(ext / "stores.csv")}'))
        TO '{_sql_path(outs["stores"])}' (FORMAT PARQUET)""")
    return outs


def load_favorita(
    stores: list[str] | None = None, families: list[str] | None = None, start: str | None = None
) -> pd.DataFrame:
    """Tienda×familia diario, con días faltantes = 0 (excepto 25-dic y 1-ene: tiendas cerradas,
    se excluyen) y exógenas: promo_share, oil (ffill), festivo nacional Ecuador."""
    p = ingest_favorita()
    df = pd.read_parquet(p["store_family"])
    if stores:
        df = df[df.store.isin(stores)]
    if families:
        df = df[df.family.isin(families)]
    df["ds"] = pd.to_datetime(df["ds"])
    if start:
        df = df[df.ds >= start]
    # grilla completa por serie (Favorita omite filas sin venta)
    full = []
    for uid, g in df.groupby("unique_id"):
        idx = pd.date_range(g.ds.min(), df.ds.max(), freq="D")
        g = g.set_index("ds").reindex(idx)
        g["unique_id"], g["store"], g["family"] = uid, *uid.split("/", 1)
        g[["y", "promo_share", "n_items_sold"]] = g[["y", "promo_share", "n_items_sold"]].fillna(0)
        full.append(g.rename_axis("ds").reset_index())
    df = pd.concat(full, ignore_index=True)
    df = df[~((df.ds.dt.month == 12) & (df.ds.dt.day == 25))]
    oil = pd.read_parquet(p["oil"]).assign(ds=lambda d: pd.to_datetime(d["ds"]))
    oil = oil.set_index("ds").reindex(pd.date_range(oil.ds.min(), df.ds.max())).ffill().bfill()
    df = df.merge(oil.rename_axis("ds").reset_index(), on="ds", how="left")
    hol = pd.read_parquet(p["holidays"])
    nat = hol[(hol["locale"] == "National") & (hol["transferred"] == False)]  # noqa: E712
    nat_days = set(pd.to_datetime(nat["date"]))
    df["festivo"] = df["ds"].isin(nat_days).astype(int)
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def load_favorita_transactions() -> pd.DataFrame:
    df = pd.read_parquet(ingest_favorita()["transactions"])
    df["ds"] = pd.to_datetime(df["ds"])
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


# ============================================================================ Walmart 2014
def load_walmart() -> pd.DataFrame:
    """Ventas semanales tienda×depto + features (markdowns, clima, CPI, combustible)."""
    out = _out("walmart", "walmart_long")
    if out.exists():
        return pd.read_parquet(out)
    src = RAW / "walmart-recruiting-store-sales-forecasting"
    tr = pd.read_csv(src / "train.csv", parse_dates=["Date"])
    ft = pd.read_csv(src / "features.csv", parse_dates=["Date"]).drop(columns="IsHoliday")
    st = pd.read_csv(src / "stores.csv")
    df = tr.merge(ft, on=["Store", "Date"], how="left").merge(st, on="Store", how="left")
    md = [f"MarkDown{i}" for i in range(1, 6)]
    df[md] = df[md].fillna(0)
    df = df.rename(
        columns={
            "Store": "store",
            "Dept": "dept",
            "Date": "ds",
            "Weekly_Sales": "y",
            "IsHoliday": "holiday",
            "Type": "store_type",
            "Size": "store_size",
        }
    )
    df["store"], df["dept"] = df["store"].astype(str), df["dept"].astype(str)
    df["unique_id"] = df["store"] + "/" + df["dept"]
    df["holiday"] = df["holiday"].astype(int)
    df["markdown_total"] = df[md].sum(axis=1)
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    cols = ["unique_id", "ds", "y"] + [c for c in df.columns if c not in ("unique_id", "ds", "y")]
    df[cols].to_parquet(out, index=False)
    return df[cols]


# ============================================================================ Electricidad
def load_electricity(clients: int | None = None, freq: str = "h") -> pd.DataFrame:
    """UCI ElectricityLoadDiagrams: kW cada 15 min -> energía (kWh) por hora/día.

    Recorta los ceros iniciales de cada cliente (aún no conectado)."""
    out = _out("electricity", f"electricity_{freq}")
    if not out.exists():
        raw = pd.read_csv(
            RAW / "ELECTRICIDAD" / "LD2011_2014.txt",
            sep=";",
            decimal=",",
            index_col=0,
            parse_dates=True,
        )
        # la marca de tiempo es el FIN del intervalo de 15 min
        e = (raw / 4).resample(freq, label="left", closed="right").sum()  # kWh
        long = e.reset_index(names="ds").melt(id_vars="ds", var_name="unique_id", value_name="y")
        long = long.sort_values(["unique_id", "ds"])
        started = (long["y"] > 0).groupby(long["unique_id"]).cummax()
        long = long[started]
        long[["unique_id", "ds", "y"]].to_parquet(out, index=False)
    df = pd.read_parquet(out)
    if clients:
        keep = sorted(df.unique_id.unique())[:clients]
        df = df[df.unique_id.isin(keep)]
    return df.reset_index(drop=True)


# ============================================================================ M4
M4_SEASONALITY = {"Hourly": 24, "Daily": 1, "Weekly": 1, "Monthly": 12, "Quarterly": 4, "Yearly": 1}
M4_HORIZON = {"Hourly": 48, "Daily": 14, "Weekly": 13, "Monthly": 18, "Quarterly": 8, "Yearly": 6}


def _m4_wide_to_long(path: Path, offset: dict | None = None) -> pd.DataFrame:
    wide = pd.read_csv(path)
    ids = wide.pop("V1")
    vals = wide.to_numpy(dtype=float)
    rows = []
    for uid, row in zip(ids, vals, strict=True):
        v = row[~np.isnan(row)]
        start = offset[uid] if offset else 0
        rows.append(
            pd.DataFrame({"unique_id": uid, "ds": np.arange(start, start + len(v)), "y": v})
        )
    return pd.concat(rows, ignore_index=True)


def load_m4(
    group: str = "Daily", n_series: int | None = None, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Devuelve (train, test, horizonte, estacionalidad). ds entero (índice), como en el
    benchmark oficial: M4 no publica fechas reales confiables por serie."""
    out_tr, out_te = _out("m4", f"{group}_train"), _out("m4", f"{group}_test")
    if not out_tr.exists():
        tr = _m4_wide_to_long(RAW / "M4" / f"{group}-train.csv")
        last = tr.groupby("unique_id")["ds"].max() + 1
        te = _m4_wide_to_long(RAW / "M4" / f"{group}-test.csv", offset=last.to_dict())
        tr.to_parquet(out_tr, index=False)
        te.to_parquet(out_te, index=False)
    tr, te = pd.read_parquet(out_tr), pd.read_parquet(out_te)
    if n_series:
        ids = pd.Series(tr.unique_id.unique()).sample(n_series, random_state=seed)
        tr, te = tr[tr.unique_id.isin(ids)], te[te.unique_id.isin(ids)]
    return (
        tr.reset_index(drop=True),
        te.reset_index(drop=True),
        M4_HORIZON[group],
        M4_SEASONALITY[group],
    )


DATASETS = {
    "m5": ingest_m5,
    "favorita": ingest_favorita,
    "walmart": load_walmart,
    "electricity": lambda: load_electricity(),
    "m4": lambda: [load_m4(g) for g in M4_HORIZON],
}
