"""Forecasting jerárquico: agregación y reconciliación coherente.

Una cadena colombiana planea en varios niveles (total país -> región -> tienda -> SKU).
Los pronósticos independientes por nivel no suman; reconciliar los hace coherentes
y, con MinTrace, suele mejorar la precisión de todos los niveles.

    Y_df, S_df, tags = aggregate(df, [["region"], ["region", "store"], ["region", "store", "item"]])
    rec = reconcile(Y_hat_df, S_df, tags, methods=["BottomUp", "MinTrace_mint_shrink"],
                    Y_df=insample)

Referencias: Hyndman et al. (2011); Wickramasuriya, Athanasopoulos & Hyndman (2019, MinT).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.core.utils import model_columns

SEP = "/"


def aggregate(
    df: pd.DataFrame, spec: list[list[str]], add_total: bool = True, agg_cols: dict | None = None
):
    """Agrega un df bottom-level (con columnas de jerarquía) a todos los niveles.

    Devuelve Y_df (unique_id, ds, y), S_df (unique_id + columnas bottom) y tags {nivel: ids}.
    """
    agg_cols = agg_cols or {"y": "sum"}
    levels = ([[]] if add_total else []) + spec
    frames, tags = [], {}
    bottom_cols = spec[-1]
    bottom = df[bottom_cols].drop_duplicates().astype(str)
    bottom["unique_id"] = bottom[bottom_cols].agg(SEP.join, axis=1)
    bottom = bottom.sort_values("unique_id").reset_index(drop=True)
    S_rows = []
    for lvl in levels:
        name = SEP.join(lvl) if lvl else "total"
        if lvl:
            g = df.groupby(lvl + ["ds"], as_index=False).agg(agg_cols)
            g["unique_id"] = g[lvl].astype(str).agg(SEP.join, axis=1)
            keys = bottom[lvl].agg(SEP.join, axis=1)
        else:
            g = df.groupby("ds", as_index=False).agg(agg_cols)
            g["unique_id"] = "total"
            keys = pd.Series("total", index=bottom.index)
        ids = sorted(g["unique_id"].unique())
        tags[name] = np.array(ids)
        for uid in ids:
            S_rows.append((uid, (keys == uid).to_numpy().astype(float)))
        frames.append(g[["unique_id", "ds"] + list(agg_cols)])
    Y_df = pd.concat(frames, ignore_index=True).sort_values(["unique_id", "ds"])
    S = np.vstack([r[1] for r in S_rows])
    S_df = pd.DataFrame(S, columns=bottom["unique_id"].to_list())
    S_df.insert(0, "unique_id", [r[0] for r in S_rows])
    return Y_df.reset_index(drop=True), S_df, tags


def _shrink_cov(resid: np.ndarray) -> np.ndarray:
    """Covarianza con shrinkage hacia la diagonal (Schäfer & Strimmer, 2005)."""
    r = resid - np.nanmean(resid, axis=1, keepdims=True)
    r = np.nan_to_num(r)
    n = r.shape[1]
    cov = r @ r.T / n
    sd = np.sqrt(np.diag(cov))
    sd[sd == 0] = 1e-8
    corr = cov / np.outer(sd, sd)
    xs = r / sd[:, None]
    w2 = (xs**2) @ (xs.T**2) / n
    var_corr = (w2 - corr**2) * n / (n - 1) ** 2 if n > 1 else np.zeros_like(corr)
    off = ~np.eye(len(corr), dtype=bool)
    lam = np.sum(var_corr[off]) / max(np.sum(corr[off] ** 2), 1e-12)
    lam = float(np.clip(lam, 0, 1))
    shrunk = corr * (1 - lam)
    np.fill_diagonal(shrunk, 1.0)
    return shrunk * np.outer(sd, sd)


def _projection(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    """P = (S' W⁻¹ S)⁻¹ S' W⁻¹ ; ỹ = S P ŷ."""
    Winv_S = np.linalg.solve(W, S)
    return np.linalg.solve(S.T @ Winv_S, Winv_S.T)


def reconcile(
    Y_hat_df: pd.DataFrame,
    S_df: pd.DataFrame,
    tags: dict,
    methods=("BottomUp", "MinTrace_ols"),
    Y_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Reconcilia cada columna de modelo de Y_hat_df. Salida: columnas '<modelo>/<método>'.

    Y_df (in-sample: unique_id, ds, y, <modelo>) es necesario para TopDown, MinTrace_wls_var
    y MinTrace_mint_shrink.
    """
    ids = S_df["unique_id"].to_list()
    S = S_df.drop(columns="unique_id").to_numpy()
    bottom_ids = S_df.columns[1:].to_list()
    models = model_columns(Y_hat_df)
    out = Y_hat_df[["unique_id", "ds"]].copy()
    dates = np.sort(Y_hat_df["ds"].unique())
    for mdl in models:
        wide = Y_hat_df.pivot(index="unique_id", columns="ds", values=mdl).reindex(ids)[dates]
        yhat = wide.to_numpy()
        resid = None
        if Y_df is not None and mdl in Y_df:
            rw = Y_df.assign(r=Y_df["y"] - Y_df[mdl]).pivot(
                index="unique_id", columns="ds", values="r"
            )
            resid = rw.reindex(ids).to_numpy()
        for method in methods:
            if method == "BottomUp":
                ytil = S @ wide.reindex(bottom_ids).to_numpy()
            elif method == "TopDown":
                if Y_df is None or "total" not in ids:
                    raise ValueError("TopDown requiere nivel 'total' e Y_df histórico")
                hist = Y_df.pivot(index="unique_id", columns="ds", values="y")
                tot = hist.loc["total"].to_numpy()
                props = hist.reindex(bottom_ids).to_numpy() / np.where(tot == 0, np.nan, tot)
                p = np.nanmean(props, axis=1)
                ytil = S @ (np.outer(p, wide.loc["total"].to_numpy()))
            elif method.startswith("MinTrace"):
                kind = method.split("_", 1)[1]
                if kind == "ols":
                    W = np.eye(len(ids))
                elif kind == "wls_struct":
                    W = np.diag(S.sum(axis=1))
                elif kind in ("wls_var", "mint_shrink"):
                    if resid is None:
                        raise ValueError(f"{method} requiere Y_df con valores ajustados de {mdl}")
                    if kind == "wls_var":
                        W = np.diag(np.maximum(np.nanvar(resid, axis=1), 1e-8))
                    else:
                        W = _shrink_cov(resid) + 1e-8 * np.eye(len(ids))
                else:
                    raise ValueError(f"Método desconocido {method}")
                ytil = S @ (_projection(S, W) @ yhat)
            else:
                raise ValueError(f"Método desconocido {method}")
            rec = pd.DataFrame(ytil, index=ids, columns=dates).stack().rename(f"{mdl}/{method}")
            rec.index.names = ["unique_id", "ds"]
            out = out.merge(rec.reset_index(), on=["unique_id", "ds"], how="left")
        out = out.merge(Y_hat_df[["unique_id", "ds", mdl]], on=["unique_id", "ds"], how="left")
    return out


def coherence_error(df: pd.DataFrame, S_df: pd.DataFrame, col: str) -> float:
    """Máxima diferencia |agregado - suma de bottom| (0 = coherente)."""
    ids = S_df["unique_id"].to_list()
    S = S_df.drop(columns="unique_id").to_numpy()
    bottom_ids = S_df.columns[1:].to_list()
    wide = df.pivot(index="unique_id", columns="ds", values=col)
    return float(
        np.nanmax(np.abs(wide.reindex(ids).to_numpy() - S @ wide.reindex(bottom_ids).to_numpy()))
    )
