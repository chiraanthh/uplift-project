"""Campaign plan arithmetic: the reference implementation that web/lib/plan.ts must match exactly.

Model estimate part (the planner):
    ranking                     = stable sort by uplift_raw, highest first (ties keep input order). The isotonic
                                  calibration map is non-decreasing, so this is also the calibrated order.
    contacts for a budget of p% = clamp(floor((p * n + 50) / 100), 1, n)   (round half up, never 0)
    extra visits for the top k  = cumulative sum of uplift_CALIBRATED in ranked order, element k-1
    profit                      = extra_visits * value - contacts * cost
    best budget                 = the first budget in 1..100 % with the highest profit
    send to all                 = the same with k = n (a model estimate too)

Measured part (no model valuation): the held-out experiment's mean test profit per split for e-mailing
everyone, the naive plan and the best uplift plan (each with its budget chosen on validation), from
reports/tables/cost_curve_by_seed.csv at the table's value per visit. Profit is linear in value at a fixed
cost/value ratio and every validation choice depends only on that ratio, so at the user's (cost, value):
    profit(cost, value) = value / v0 * P(cost * v0 / value)
with P linearly interpolated on the measured cost grid; outside the grid nothing is reported. Profits are
scaled to 1,000 customers by the mean test-split size.

The naive ranking is NOT valued with the uplift model here (that comparison is circular); it appears only
in the measured part.
"""
from __future__ import annotations

import math

import numpy as np

BUDGETS = list(range(1, 101))


def contacts_for_pct(pct: float, n: int) -> int:
    return min(n, max(1, math.floor((pct * n + 50) / 100)))


def measured_at(table: dict | None, cost: float, value: float) -> dict | None:
    """Held-out measured profits per 1,000 customers at (cost, value); None if no table."""
    if table is None:
        return None
    v0, costs = table["value_per_visit_inr"], table["costs"]
    base = {"in_range": False, "equivalent_cost_inr": None, "send_to_all_per_1000": None, "naive_per_1000": None,
            "uplift_per_1000": None, "naive_budget_pct": None, "uplift_budget_pct": None, "uplift_ahead_splits": None,
            "n_seeds": table["n_seeds"], "best": None}
    if value <= 0:
        return base
    c = cost * v0 / value
    if c < costs[0] or c > costs[-1]:
        return {**base, "equivalent_cost_inr": c}
    i = 0
    while i < len(costs) - 2 and c > costs[i + 1]:
        i += 1
    t = (c - costs[i]) / (costs[i + 1] - costs[i])
    near = i if t < 0.5 else i + 1

    def at(key: str) -> float:
        p = table[key][i] + t * (table[key][i + 1] - table[key][i])
        return value / v0 * p * 1000 / table["n_rows"]

    sta, nv, up = at("send_to_all"), at("naive"), at("uplift")
    best = "send_to_all"
    if nv > sta:
        best = "naive"
    if up > max(sta, nv):
        best = "uplift"
    return {"in_range": True, "equivalent_cost_inr": c, "send_to_all_per_1000": sta, "naive_per_1000": nv,
            "uplift_per_1000": up, "naive_budget_pct": table["naive_budget_median"][near],
            "uplift_budget_pct": table["uplift_budget_median"][near],
            "uplift_ahead_splits": table["uplift_ahead_splits"][near], "n_seeds": table["n_seeds"], "best": best}


def compute_plan(ids: list[str], uplift_raw, uplift_calibrated, budget_pct: float | None = None,
                 budget_count: int | None = None, cost: float = 5.0, value: float = 0.0,
                 measured_table: dict | None = None) -> dict:
    n = len(ids)
    if n == 0:
        raise ValueError("no customers to plan")
    if (budget_pct is None) == (budget_count is None):
        raise ValueError("give exactly one of budget_pct or budget_count")
    raw = np.asarray(uplift_raw, dtype=np.float64)
    cal = np.asarray(uplift_calibrated, dtype=np.float64)
    order = np.argsort(-raw, kind="stable")
    cum = np.cumsum(cal[order])
    k = contacts_for_pct(budget_pct, n) if budget_pct is not None else min(n, max(1, int(budget_count)))

    def option(kk: int) -> dict:
        visits = float(cum[kk - 1])
        return {"contacts": kk, "extra_visits": visits, "profit_inr": visits * value - kk * cost}

    up, everyone = option(k), option(n)
    curve = []
    for p in BUDGETS:
        o = option(contacts_for_pct(p, n))
        curve.append({"budget_pct": p, "contacts": o["contacts"], "extra_visits": o["extra_visits"],
                      "profit_inr": o["profit_inr"]})
    best_i = 0
    for i in range(1, len(curve)):
        if curve[i]["profit_inr"] > curve[best_i]["profit_inr"]:
            best_i = i
    best = curve[best_i]
    return {
        "n_customers": n,
        "contacts": k,
        "budget_pct_effective": k / n * 100,
        "uplift": up,
        "send_to_all": everyone,
        "vs_send_to_all_inr": up["profit_inr"] - everyone["profit_inr"],
        "curve": curve,
        "best": {"budget_pct": best["budget_pct"], "contacts": best["contacts"], "extra_visits": best["extra_visits"],
                 "profit_inr": best["profit_inr"], "profitable": best["profit_inr"] > 0},
        "targeted_ids": [ids[i] for i in order[:k]],
        "measured": measured_at(measured_table, cost, value),
    }
