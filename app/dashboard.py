"""Dashboard demo para clientes.  Ejecutar: `make dashboard`  ->  http://localhost:8501

Pestañas: Datos · Pronóstico · What-if & Promos · Anomalías · Jerárquico · Explicabilidad.
Usa datos sintéticos por defecto o un archivo del cliente (parquet/csv en formato largo).
"""

from __future__ import annotations

import warnings

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# Paleta validada (skill dataviz, references/palette.md): orden categórico fijo
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BAND_80, BAND_95 = "rgba(37,125,224,0.28)", "rgba(37,125,224,0.14)"
CRITICAL = "#dc3c3d"

st.set_page_config(page_title="Forecaster", layout="wide")


def style(fig: go.Figure, title: str, y_title: str = "Unidades") -> go.Figure:
    fig.update_layout(
        title=title,
        hovermode="x unified",
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=INK),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        yaxis=dict(title=y_title, gridcolor=GRID, zeroline=False, color=INK2),
        xaxis=dict(gridcolor=GRID, color=INK2),
    )
    return fig


@st.cache_data(show_spinner="Generando datos sintéticos…")
def demo_data() -> pd.DataFrame:
    from forecaster.data.synthetic import make_retail_dataset

    return make_retail_dataset()


@st.cache_data(show_spinner=False)
def read_upload(file) -> pd.DataFrame:
    df = pd.read_parquet(file) if file.name.endswith(".parquet") else pd.read_csv(file)
    df["ds"] = pd.to_datetime(df["ds"])
    return df


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Forecaster")
st.sidebar.caption("Forecasting retail · Colombia")
up = st.sidebar.file_uploader("Datos del cliente (unique_id, ds, y, …)", type=["parquet", "csv"])
df = read_upload(up) if up else demo_data()
h = st.sidebar.slider("Horizonte (días)", 7, 90, 28, step=7)
ids = sorted(df.unique_id.unique())
uid = st.sidebar.selectbox("Serie", ids, index=min(2, len(ids) - 1))

tabs = st.tabs(
    ["Datos", "Pronóstico", "What-if & Promos", "Anomalías", "Jerárquico", "Explicabilidad"]
)

# ------------------------------------------------------------------ Datos
with tabs[0]:
    from forecaster.data.validation import validate_long_df
    from forecaster.usecases.intermittent import classify_demand

    rep = validate_long_df(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Series", rep.stats.get("n_series"))
    c2.metric("Filas", f"{rep.stats.get('n_rows'):,}")
    c3.metric("Desde", rep.stats.get("ds_min", "")[:10])
    c4.metric("Hasta", rep.stats.get("ds_max", "")[:10])
    for w in rep.warnings:
        st.warning(w)
    for e in rep.errors:
        st.error(e)
    st.subheader("Clasificación de demanda (Syntetos-Boylan)")
    st.dataframe(classify_demand(df).round(2), width="stretch", hide_index=True)

# ------------------------------------------------------------------ Pronóstico
with tabs[1]:
    from forecaster.engines import get_local_engine

    models = st.multiselect(
        "Modelos",
        ["AutoETS", "Theta", "SeasonalNaive", "WindowAverage", "CrostonSBA", "TSB", "IMAPA"],
        default=["AutoETS", "SeasonalNaive"],
    )
    if models and st.button("Pronosticar serie", type="primary"):
        s = df[df.unique_id == uid][["unique_id", "ds", "y"]]
        fc = get_local_engine(models).forecast(s, h=h, level=[80, 95])
        hist = s.tail(120)
        fig = go.Figure()
        main = models[0]
        fig.add_trace(
            go.Scatter(
                x=fc.ds,
                y=fc[f"{main}-hi-95"],
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc.ds,
                y=fc[f"{main}-lo-95"],
                fill="tonexty",
                fillcolor=BAND_95,
                line=dict(width=0),
                name=f"{main} 95%",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc.ds,
                y=fc[f"{main}-hi-80"],
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc.ds,
                y=fc[f"{main}-lo-80"],
                fill="tonexty",
                fillcolor=BAND_80,
                line=dict(width=0),
                name=f"{main} 80%",
            )
        )
        fig.add_trace(
            go.Scatter(x=hist.ds, y=hist.y, name="Histórico", line=dict(color=INK2, width=2))
        )
        for m, col in zip(
            models, [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"], strict=False
        ):
            fig.add_trace(go.Scatter(x=fc.ds, y=fc[m], name=m, line=dict(color=col, width=2)))
        st.plotly_chart(style(fig, f"Pronóstico · {uid}"), width="stretch")
        st.dataframe(fc.round(1), width="stretch", hide_index=True)

# ------------------------------------------------------------------ What-if
with tabs[2]:
    needed = {"price", "promo", "store", "item"}
    if not needed.issubset(df.columns):
        st.info(f"Requiere columnas {sorted(needed)}")
    else:
        from forecaster.usecases.promotions import PromoAction, PromoPlan, simulate_plans
        from forecaster.usecases.what_if import WhatIfSimulator

        store = uid.split("/")[1] if uid.count("/") == 2 else df.store.iloc[0]
        sub = df[df.store == store]
        cut = sub.ds.max() - pd.Timedelta(days=h)
        hist, fut = sub[sub.ds <= cut], sub[sub.ds > cut].drop(columns="y")

        @st.cache_resource(show_spinner="Entrenando simulador…")
        def simulator(store: str, h: int):
            return WhatIfSimulator(h=h).fit(hist)

        sim = simulator(store, h)
        st.subheader(f"Escenarios de precio · tienda {store}")
        changes = [-0.2, -0.1, 0.0, 0.1, 0.2]
        sc = sim.scenarios(fut, price_changes=changes, ids=[uid])
        fig = go.Figure(
            go.Bar(
                x=[f"{c:+.0%}" for c in sc.price_change],
                y=sc.units,
                marker_color=BLUE,
                hovertemplate="%{y:.0f} unidades",
            )
        )
        st.plotly_chart(
            style(fig, f"Demanda total {h} días vs cambio de precio · {uid}"),
            width="stretch",
        )
        el = sim.implied_elasticity(sc).iloc[0]
        st.metric("Elasticidad implícita", f"{el:.2f}")

        st.subheader("Simular promoción (acoplada)")
        c1, c2, c3 = st.columns(3)
        disc = c1.slider("Descuento", 0.05, 0.5, 0.2, 0.05)
        days = c2.slider("Días", 1, h, 7)
        start = c3.date_input("Inicio", fut.ds.min().date())
        plan = PromoPlan(f"{uid} -{disc:.0%} x{days}d", [PromoAction(uid, str(start), days, disc)])
        res = simulate_plans(sim, fut, [plan])
        st.dataframe(res["summary"].round(1), width="stretch", hide_index=True)

# ------------------------------------------------------------------ Anomalías
with tabs[3]:
    from forecaster.usecases.anomalies import AnomalyConfig, detect_local

    c1, c2 = st.columns(2)
    level = c1.select_slider("Nivel (sensibilidad)", [95.0, 99.0, 99.5, 99.9, 99.99], 99.9)
    direction = c2.radio("Dirección", ["both", "up", "down"], horizontal=True)
    s = df[df.unique_id == uid]
    res = detect_local(s, AnomalyConfig(level=level, direction=direction))
    an = res[res.anomaly]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=res.ds, y=res.hi, line=dict(width=0), showlegend=False, hoverinfo="skip")
    )
    fig.add_trace(
        go.Scatter(
            x=res.ds,
            y=res.lo,
            fill="tonexty",
            fillcolor=BAND_95,
            line=dict(width=0),
            name=f"Rango esperado {level}%",
        )
    )
    fig.add_trace(go.Scatter(x=res.ds, y=res.y, name="Real", line=dict(color=INK2, width=1.5)))
    fig.add_trace(
        go.Scatter(
            x=an.ds,
            y=an.y,
            mode="markers",
            name="Anomalía",
            marker=dict(color=CRITICAL, size=9, symbol="x", line=dict(color="white", width=2)),
        )
    )
    st.plotly_chart(style(fig, f"{len(an)} anomalías · {uid}"), width="stretch")

# ------------------------------------------------------------------ Jerárquico
with tabs[4]:
    if not {"region", "store", "item"}.issubset(df.columns):
        st.info("Requiere columnas region, store, item")
    elif st.button("Reconciliar jerarquía", type="primary"):
        from forecaster.usecases.hierarchical import forecast_hierarchical

        with st.spinner("Pronosticando todos los niveles…"):
            res = forecast_hierarchical(
                df, [["region"], ["region", "store"], ["region", "store", "item"]], h=h
            )
        st.caption("WAPE % por nivel (menor es mejor) — holdout de los últimos h días")
        st.dataframe(res["evaluation_by_level"], width="stretch")

# ------------------------------------------------------------------ Explicabilidad
with tabs[5]:
    if "price" not in df.columns or "store" not in df.columns:
        st.info("Requiere el dataset retail con precio/promo")
    elif st.button("Explicar pronóstico (SHAP)", type="primary"):
        from forecaster.explain.advanced import grouped_shap
        from forecaster.explain.shap_explain import explain_forecast, waterfall
        from forecaster.usecases.what_if import WhatIfSimulator

        store = uid.split("/")[1]
        sub = df[df.store == store]
        cut = sub.ds.max() - pd.Timedelta(days=h)
        sim = WhatIfSimulator(h=h).fit(sub[sub.ds <= cut])
        sim.predict(sub[sub.ds > cut].drop(columns="y"))
        sl = explain_forecast(sim.ml_)
        wf = waterfall(sl, uid)
        body = wf.drop(index=["__base__", "= pronóstico"])
        fig = go.Figure(
            go.Waterfall(
                orientation="h",
                y=["Base"] + body.index.tolist() + ["Pronóstico"],
                x=[wf.loc["__base__", "shap"]] + body.shap.tolist() + [0],
                measure=["absolute"] + ["relative"] * len(body) + ["total"],
                increasing=dict(marker_color=BLUE),
                decreasing=dict(marker_color=ORANGE),
                totals=dict(marker_color=INK2),
            )
        )
        fig = style(fig, f"¿Por qué este pronóstico? (suma {h} días) · {uid}", "")
        fig.update_layout(hovermode="closest", height=460)
        st.plotly_chart(fig, width="stretch")
        st.subheader("Peso de cada grupo de factores (%)")
        st.dataframe(grouped_shap(sl), width="stretch")
