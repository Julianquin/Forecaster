"""Caso de uso: Plan Retail Promotions with Coupled Simulation.

"Acoplado" en dos sentidos:
1. En el tiempo: la predicción es recursiva, así que el pico de la promo alimenta los
   rezagos de los días siguientes (captura el "valle post-promo" si existe en la historia).
2. Entre productos: `store_promo_share` cambia para TODOS los ítems de la tienda cuando
   uno entra en promo, así el modelo propaga canibalización / efecto tráfico.

Cada plan = lista de (unique_id, fecha_inicio, días, descuento). Se simula el plan
completo de una vez (no ítem por ítem) y se evalúa unidades, ingreso y margen contra el
escenario base. Luego se rankean los planes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from forecaster.usecases.what_if import WhatIfSimulator


@dataclass
class PromoAction:
    unique_id: str
    start: str
    days: int
    discount: float  # 0.2 = 20% de descuento


@dataclass
class PromoPlan:
    name: str
    actions: list[PromoAction] = field(default_factory=list)


def apply_plan(X_future: pd.DataFrame, plan: PromoPlan) -> pd.DataFrame:
    X = X_future.copy()
    for a in plan.actions:
        start = pd.Timestamp(a.start)
        m = (
            (X["unique_id"] == a.unique_id)
            & (X["ds"] >= start)
            & (X["ds"] < start + pd.Timedelta(days=a.days))
        )
        X.loc[m, "price"] = X.loc[m, "price"] * (1 - a.discount)
        X.loc[m, "promo"] = 1
    return X


def simulate_plans(
    sim: WhatIfSimulator,
    X_future: pd.DataFrame,
    plans: list[PromoPlan],
    unit_cost: pd.Series | None = None,
    cost_ratio: float = 0.7,
) -> dict:
    """Simula cada plan y compara contra el plan base (sin acciones).

    unit_cost: costo unitario por unique_id (COP). Si falta: cost_ratio * precio regular.
    """
    base_plan = PromoPlan("base")
    results, details = [], {}
    for plan in [base_plan, *plans]:
        X = apply_plan(X_future, plan)
        fc = sim.predict(X).merge(X[["unique_id", "ds", "price"]], on=["unique_id", "ds"])
        if unit_cost is not None:
            fc["cost"] = fc["unique_id"].map(unit_cost)
        else:
            reg = X_future.groupby("unique_id")["price"].median() * cost_ratio
            fc["cost"] = fc["unique_id"].map(reg)
        fc["revenue"] = fc["forecast"] * fc["price"]
        fc["margin"] = fc["forecast"] * (fc["price"] - fc["cost"])
        details[plan.name] = fc
        results.append(
            {
                "plan": plan.name,
                "units": fc["forecast"].sum(),
                "revenue": fc["revenue"].sum(),
                "margin": fc["margin"].sum(),
                "n_actions": len(plan.actions),
            }
        )
    summary = pd.DataFrame(results)
    base = summary.iloc[0]
    for c in ("units", "revenue", "margin"):
        summary[f"{c}_vs_base_%"] = (summary[c] / base[c] - 1) * 100
    # efecto cruzado: cambio en ítems NO promocionados del plan (canibalización/halo)
    cross = []
    for plan in plans:
        promo_ids = {a.unique_id for a in plan.actions}
        d, b = details[plan.name], details["base"]
        others = d[~d.unique_id.isin(promo_ids)]["forecast"].sum()
        others_b = b[~b.unique_id.isin(promo_ids)]["forecast"].sum()
        cross.append((others / others_b - 1) * 100 if others_b else 0.0)
    summary["cross_effect_others_%"] = [0.0] + cross
    return {"summary": summary.sort_values("margin", ascending=False), "details": details}
