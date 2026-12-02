"""Features de negocio retail derivadas (sin leakage: solo usan información conocida a futuro)."""

from __future__ import annotations

import pandas as pd

CALENDAR_EXOG = ["festivo", "puente", "quincena", "prima"]


def add_price_index(
    df: pd.DataFrame, ref: pd.Series | None = None, window: int = 91
) -> tuple[pd.DataFrame, pd.Series]:
    """price_index = precio / precio regular reciente.

    - Histórico (ref=None): referencia = mediana móvil de los `window` días ANTERIORES
      (sin el día actual => sin leakage). Así la inflación general no se confunde con
      cambios de precio que el cliente sí percibe (promos, subidas de lista).
    - Futuro (ref dado): referencia fija = última mediana móvil conocida por serie, de modo
      que un escenario "+10% precio" se traduce en price_index ≈ 1.10.

    Hace comparable el efecto precio entre SKUs de 4.500 y 320.000 COP.
    Devuelve (df con price_index, referencia final por serie para usar en el futuro).
    """
    df = df.sort_values(["unique_id", "ds"])
    if ref is None:
        g = df.groupby("unique_id")["price"]
        roll = g.transform(lambda s: s.shift(1).rolling(window, min_periods=7).median())
        price_ref = roll.fillna(g.transform(lambda s: s.expanding().median()))
        last_ref = g.apply(lambda s: s.iloc[-window:].median()).rename("price_ref")
        return df.assign(price_index=df["price"] / price_ref), last_ref
    out = df.merge(ref.rename("price_ref"), left_on="unique_id", right_index=True, how="left")
    out["price_index"] = out["price"] / out["price_ref"]
    return out.drop(columns="price_ref"), ref


def add_store_promo_share(df: pd.DataFrame, store_col: str = "store") -> pd.DataFrame:
    """Fracción de ítems en promoción en la misma tienda y día.

    Acopla los ítems entre sí: una promo en un ítem cambia esta feature para los demás,
    permitiendo al modelo aprender canibalización / efecto tráfico.
    """
    share = df.groupby([store_col, "ds"])["promo"].transform("mean")
    return df.assign(store_promo_share=share)


def retail_exog(df: pd.DataFrame) -> list[str]:
    cols = ["price_index", "promo", "store_promo_share"] + CALENDAR_EXOG
    return [c for c in cols if c in df.columns]


def add_price_momentum(df: pd.DataFrame, col: str = "price_index", lags=(7,)) -> pd.DataFrame:
    """Cambio relativo del precio frente a hace k periodos: `{col}_chg{k}` = p_t / p_{t-k} - 1.

    Se calcula sobre la serie de precios PLANEADA (historia + futuro), así que es una exógena
    conocida a futuro. Captura "acaba de bajar/subir el precio" (efecto de corto plazo).
    """
    out = df.sort_values(["unique_id", "ds"]).copy()
    g = out.groupby("unique_id")[col]
    for k in lags:
        out[f"{col}_chg{k}"] = (out[col] / g.shift(k) - 1).fillna(0.0)
    return out
