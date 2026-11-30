"""Generador de datos sintéticos de retail colombiano para demos y tests.

Produce ventas diarias por región/tienda/ítem con:
- estacionalidad semanal y anual, tendencia suave
- efecto de festivos, quincenas y primas
- precio con elasticidad conocida: cambios de lista + promociones (para validar what-if)
- canibalización: otros ítems de la tienda en promo restan demanda (simulación acoplada)
- ítems intermitentes (demanda esporádica)
- tráfico de tienda (visitantes)
- anomalías inyectadas con etiqueta `is_anomaly` (para evaluar detección)

La "verdad" (elasticidades) se guarda en df.attrs para poder testear el what-if.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecaster.data.calendar import calendar_frame

REGIONS = {
    "andina": ["bogota_norte", "bogota_sur", "medellin"],
    "caribe": ["barranquilla", "cartagena"],
    "pacifico": ["cali"],
}
ITEMS = {
    # item: (base diaria, precio base COP, elasticidad, intermitente)
    "arroz_1kg": (40, 4_500, -0.6, False),
    "aceite_1l": (25, 12_000, -1.1, False),
    "cafe_500g": (18, 16_000, -1.4, False),
    "gaseosa_1_5l": (35, 6_000, -1.8, False),
    "detergente_1kg": (15, 14_000, -1.2, False),
    "licuadora": (0.4, 180_000, -2.0, True),
    "freidora_aire": (0.25, 320_000, -2.3, True),
}


def make_retail_dataset(
    start: str = "2024-01-01",
    end: str = "2026-10-31",
    seed: int = 42,
    anomaly_rate: float = 0.003,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ds = pd.date_range(start, end, freq="D")
    cal = calendar_frame(ds).set_index("ds")
    t = np.arange(len(ds))
    weekly = 1 + 0.25 * np.isin(ds.dayofweek, [4, 5]) + 0.1 * (ds.dayofweek == 6)
    yearly = (
        1
        + 0.15 * np.sin(2 * np.pi * (ds.dayofyear - 300) / 365.25)
        + 0.35 * ((ds.month == 12) & (ds.day >= 10))
    )
    calendar_effect = (
        1
        + 0.30 * cal["quincena"].to_numpy()
        + 0.20 * cal["prima"].to_numpy()
        - 0.15 * cal["festivo"].to_numpy()
        + 0.20 * cal["puente"].to_numpy()
    )

    frames = []
    for region, stores in REGIONS.items():
        region_mult = {"andina": 1.3, "caribe": 1.0, "pacifico": 0.9}[region]
        for store in stores:
            store_mult = rng.uniform(0.7, 1.3) * region_mult
            inflation = (1 + 0.08) ** (t / 365.25)
            # 1) precios y promos de todos los ítems de la tienda (para acoplarlos)
            plan = {}
            for item, (_b, price0, _e, _i) in ITEMS.items():
                promo = (rng.random(len(ds)) < 0.06).astype(int)
                promo = np.maximum(promo, np.roll(promo, 1))  # promos de >=2 días
                discount = np.where(promo == 1, rng.uniform(0.1, 0.3, len(ds)), 0.0)
                # cambios de precio de lista cada ~2-4 meses (independientes de la promo)
                n_steps = len(ds) // 60 + 1
                levels = rng.uniform(0.9, 1.12, n_steps)
                cuts = np.sort(rng.choice(np.arange(30, len(ds)), n_steps - 1, replace=False))
                list_mult = levels[np.searchsorted(cuts, t, side="right")]
                price = price0 * inflation * list_mult * (1 + rng.normal(0, 0.01, len(ds)))
                price = price * (1 - discount)
                plan[item] = (promo, price)
            promo_count = np.sum([p for p, _ in plan.values()], axis=0)
            for item, (base, price0, elasticity, intermittent) in ITEMS.items():
                promo, price = plan[item]
                # la inflación general no afecta la demanda: cuenta el precio real
                rel_price = price / (price0 * inflation)
                price_effect = rel_price**elasticity
                # canibalización: otros ítems de la tienda en promo restan demanda
                share_others = (promo_count - promo) / (len(ITEMS) - 1)
                cannibal = 1 - 0.5 * share_others
                trend = 1 + 0.10 * t / len(ds)
                lam = (
                    base
                    * store_mult
                    * weekly
                    * yearly
                    * calendar_effect
                    * price_effect
                    * trend
                    * cannibal
                )
                if intermittent:
                    y = rng.poisson(lam)
                else:
                    y = rng.negative_binomial(n=20, p=20 / (20 + lam))
                y = y.astype(float)
                is_anom = rng.random(len(ds)) < anomaly_rate
                y[is_anom] = np.where(
                    rng.random(is_anom.sum()) < 0.5, y[is_anom] * rng.uniform(3, 5), 0.0
                )
                frames.append(
                    pd.DataFrame(
                        {
                            "unique_id": f"{region}/{store}/{item}",
                            "ds": ds,
                            "y": np.round(y),
                            "region": region,
                            "store": store,
                            "item": item,
                            "price": np.round(price, 0),
                            "promo": promo,
                            "is_anomaly": is_anom.astype(int),
                        }
                    )
                )
    df = pd.concat(frames, ignore_index=True)
    df = df.merge(cal.reset_index(), on="ds", how="left")
    df.attrs["elasticities"] = {k: v[2] for k, v in ITEMS.items()}
    df.attrs["cannibalization"] = 0.5  # demanda * (1 - 0.5 * fracción de otros ítems en promo)
    return df


def make_traffic_dataset(
    start: str = "2025-06-01", end: str = "2026-10-31", seed: int = 7
) -> pd.DataFrame:
    """Visitantes por hora por tienda (horario 8:00-21:00)."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, end + " 23:00", freq="h")
    hours = hours[(hours.hour >= 8) & (hours.hour <= 21)]
    cal = calendar_frame(hours.normalize()).set_index("ds")
    q = cal.loc[hours.normalize(), "quincena"].to_numpy()
    frames = []
    for stores in REGIONS.values():
        for store in stores:
            base = rng.uniform(80, 200)
            hourly = (
                1
                + 0.8 * np.exp(-((hours.hour - 12.5) ** 2) / 4)
                + 1.0 * np.exp(-((hours.hour - 18.5) ** 2) / 3)
            )
            weekly = 1 + 0.3 * (hours.dayofweek >= 5)
            lam = base * hourly * weekly * (1 + 0.25 * q)
            frames.append(
                pd.DataFrame({"unique_id": store, "ds": hours, "y": rng.poisson(lam).astype(float)})
            )
    return pd.concat(frames, ignore_index=True)


def make_irregular_dataset(n_series: int = 5, seed: int = 3) -> pd.DataFrame:
    """Transacciones B2B con timestamps irregulares (pedidos en días hábiles aleatorios)."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_series):
        days = pd.bdate_range("2025-01-01", "2026-10-31")
        keep = np.sort(rng.choice(len(days), size=int(len(days) * 0.45), replace=False))
        ds = days[keep]
        y = rng.gamma(4, 50 + 10 * i, len(ds)) * (1 + 0.3 * np.sin(np.arange(len(ds)) / 20))
        frames.append(pd.DataFrame({"unique_id": f"cliente_{i}", "ds": ds, "y": y.round(2)}))
    return pd.concat(frames, ignore_index=True)
