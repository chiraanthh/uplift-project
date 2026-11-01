"""Business simulation: what is each targeting strategy worth in rupees?

Run:  python -m src.simulate          (reads saved validation + test predictions; trains nothing)

For every seed, every strategy (random, naive, each uplift model) and every budget from 1% to
100% of customers, on both the VALIDATION and the TEST rows of that seed's split:

    incremental outcome(k) = (treated rate - control rate among the top-k by score) * k * N
    profit(k)              = incremental outcome * value - contacts * cost

(metrics.incremental_at_counts; random = overall ATE * contacts, its expected value).

Budget choice WITHOUT leakage. For each seed and strategy the budget is chosen where the
VALIDATION profit is highest, and the profit reported is the TEST profit at that budget.
"Best uplift model" is chosen the same way: the (uplift model, budget) pair with the highest
validation profit. The Phase 6 numbers, which chose the budget on the test rows themselves,
are kept only as columns marked "optimistic_superseded".

Seeds: Hillstrom uses all 30 pre-registered seeds (42-71) when their predictions exist; Criteo
uses 5 (42-46).

What gets priced (all rupee values are ASSUMPTIONS; the data is international):
    Hillstrom A/B  incremental VISITS, ranked by the visit models. Value per visit = control-arm
                   spend / control-arm visits on the seed-42 TRAIN rows, x ₹85 per $.
                   Cost: ₹5 per e-mail.
    Criteo         incremental CONVERSIONS at ₹500 each, ranked by the VISIT models (PLAN.md §1;
                   sensitivity: conversion models). Cost: ₹0.2 per display impression.

Outputs
    reports/tables/profit_curves.csv        incremental outcome per part x seed x strategy x budget
                                            (value-free: the app re-prices it with its sliders)
    reports/tables/profit_summary.csv       per strategy: test ₹ at 10/20/30/100%, validation-chosen
                                            budget (spread, stability) and its test ₹; old test-chosen
                                            numbers as optimistic_superseded_* columns
    reports/tables/blanket_vs_best.csv      contact everyone vs each strategy at its validation-chosen budget
    reports/tables/cost_curve_by_seed.csv   per cost x seed: blanket, naive best, uplift best (validation-chosen)
    reports/tables/cost_crossover.csv       crossover cost where the best uplift plan beats blanket AND naive
    reports/tables/break_even_cost.csv      cost per contact at which each plan stops making money
    reports/tables/sim_assumptions.json
    reports/figures/profit_<dataset>_<ranking>.png, cost_crossover_<dataset>_<ranking>.png
    reports/business_summary.md
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src import metrics as M
from src.data import load_dataset
from src.evaluate import COLORS, predictions_path
from src.split import load_train_val
from src.utils import ensure_dirs, get_logger, track_run

BUDGETS = np.arange(1, 101)                 # % of customers contacted, 1..100
REPORT_BUDGETS = [10, 20, 30]
UNSTABLE_SPREAD_PP = 20                     # p10-p90 range of per-seed chosen budgets above this -> "unstable"
FX_INR_PER_USD = 85.0                       # assumption
VALUE_PER_CONVERSION = config.DEFAULT_VALUE_PER_CONVERSION  # ₹500, assumption (Criteo)
COST_GRIDS = {"hillstrom": np.arange(1.0, 50.0 + 1e-9, 1.0),          # ₹1..50 per e-mail
              "criteo": np.round(np.arange(0.05, 2.0 + 1e-9, 0.05), 2)}  # ₹0.05..2 per impression
UPLIFT_MODELS = ["tlearner", "slearner", "ct", "ct_standard", "cf"]

# (dataset, ranking outcome, priced outcome, primary?)
SCENARIOS = [
    ("hillstrom_a", "visit", "visit", True),
    ("hillstrom_b", "visit", "visit", True),
    ("criteo", "visit", "conversion", True),
    ("criteo", "conversion", "conversion", False),
]
T, F = config.TABLES_DIR, config.FIGURES_DIR


def strategy_label(s: str) -> str:
    return config.MODEL_LABELS.get(s, s)


def default_cost(key: str) -> float:
    return config.DEFAULT_COST_PER_CONTACT[config.DATASETS[key]["family"]]


def cost_label(key: str, cost: float | None = None) -> str:
    fam = config.DATASETS[key]["family"]
    c = default_cost(key) if cost is None else cost
    return f"₹{c:g} per {config.COST_CHANNEL[fam]} (assumption)"


def seeds_for(key: str) -> list[int]:
    """30 seeds for Hillstrom once every validation + test prediction file exists, else the 5 base seeds."""
    if key in config.EXTENDED_DATASETS:
        ok = all(predictions_path(s, key).exists() and predictions_path(s, key, "val").exists()
                 for s in config.EXTENDED_SEEDS)
        if ok:
            return list(config.EXTENDED_SEEDS)
    return list(config.EVAL_SEEDS)


def value_per_visit_usd(key: str, seed: int = config.SEED) -> float:
    """Average $ spend per visit in the CONTROL arm of the train rows (no test rows involved)."""
    df = load_dataset(key)
    tr, _ = load_train_val(key, seed)
    c = df.iloc[tr]
    c = c[c.treatment == 0]
    return float(c.spend.sum() / c.visit.sum())


def default_values() -> dict:
    """Default ₹ value of one unit of the priced outcome and cost per contact, per dataset (all assumptions)."""
    out = {"fx_inr_per_usd": FX_INR_PER_USD, "criteo_value_per_conversion_inr": VALUE_PER_CONVERSION,
           "values": {}}
    for key in ("hillstrom_a", "hillstrom_b"):
        usd = value_per_visit_usd(key)
        out["values"][key] = {"priced_outcome": "visit", "usd": usd, "inr": usd * FX_INR_PER_USD,
                              "source": "control-arm spend / control-arm visits, seed-42 train rows, x FX"}
    out["values"]["criteo"] = {"priced_outcome": "conversion", "inr": VALUE_PER_CONVERSION, "source": "assumption"}
    for key in out["values"]:
        fam = config.DATASETS[key]["family"]
        out["values"][key].update(cost_per_contact_inr=default_cost(key), cost_channel=config.COST_CHANNEL[fam],
                                  cost_grid=[float(c) for c in COST_GRIDS[fam]])
    return out


# ---------------------------------------------------------------------------
# Step 1: incremental-outcome curves per part and seed (value-free)
# ---------------------------------------------------------------------------
def scenario_curves(key: str, rank_outcome: str, value_outcome: str, seeds: list[int]) -> pd.DataFrame:
    rows = []
    strategies = config.models_for(key, rank_outcome)
    for part in ("val", "test"):
        for seed in seeds:
            p = pd.read_parquet(predictions_path(seed, key, part))
            y, t = p[value_outcome].to_numpy(np.float64), p["treatment"].to_numpy()
            n = len(p)
            counts = np.maximum(1, np.round(BUDGETS / 100 * n).astype(int))
            curves = {"random": M.overall_ate(y, t) * counts}
            for s in strategies:
                curves[s] = M.incremental_at_counts(y, p[f"{s}__{rank_outcome}"].to_numpy(), t, counts)
            for s, inc in curves.items():
                rows.append(pd.DataFrame({"dataset": key, "rank_outcome": rank_outcome, "value_outcome": value_outcome,
                                          "part": part, "seed": seed, "strategy": s, "budget_pct": BUDGETS,
                                          "contacts": counts, "n_rows": n, "incremental": inc}))
    return pd.concat(rows, ignore_index=True)


def add_profit(curves: pd.DataFrame, value: float, cost: float) -> pd.DataFrame:
    """profit = incremental * value - contacts * cost (works on any slice of profit_curves.csv)."""
    return curves.assign(profit=curves.incremental * value - curves.contacts * cost)


def to_arrays(curves: pd.DataFrame) -> dict:
    """{(part, strategy): (incremental [seed x budget], contacts [seed x budget])} plus the seed order."""
    out, seeds = {}, sorted(curves.seed.unique())
    for (part, s), g in curves.groupby(["part", "strategy"], sort=False):
        inc = g.pivot(index="seed", columns="budget_pct", values="incremental").reindex(seeds)
        cnt = g.pivot(index="seed", columns="budget_pct", values="contacts").reindex(seeds)
        out[(part, s)] = (inc.to_numpy(), cnt.to_numpy(np.float64))
    out["seeds"] = seeds
    return out


# ---------------------------------------------------------------------------
# Step 2: budget choice on VALIDATION, profit on TEST
# ---------------------------------------------------------------------------
def choose_on_validation(val_profit: np.ndarray, test_profit: np.ndarray,
                         budgets: np.ndarray = BUDGETS) -> tuple[np.ndarray, np.ndarray]:
    """Per row (seed): budget with the highest VALIDATION profit, and the TEST profit at that budget.

    val_profit, test_profit: [n_seeds x n_budgets]. NaN validation profits are never chosen.
    """
    idx = np.nanargmax(np.where(np.isnan(val_profit), -np.inf, val_profit), axis=1)
    rows = np.arange(len(idx))
    return budgets[idx].astype(float), test_profit[rows, idx]


def profits(arr: dict, part: str, strategy: str, value: float, cost: float) -> np.ndarray:
    inc, cnt = arr[(part, strategy)]
    return inc * value - cnt * cost


def plans_at_cost(arr: dict, strategies: list[str], value: float, cost: float) -> pd.DataFrame:
    """One row per seed: blanket send, naive at its validation-chosen budget, and the best uplift plan,
    i.e. the (uplift model, budget) with the highest validation profit, all scored on TEST."""
    uplift = [s for s in strategies if s in UPLIFT_MODELS]
    out = pd.DataFrame({"seed": arr["seeds"]})
    out["blanket"] = profits(arr, "test", "naive", value, cost)[:, -1]       # 100%: every strategy coincides
    out["naive_budget"], out["naive_best"] = choose_on_validation(profits(arr, "val", "naive", value, cost),
                                                                  profits(arr, "test", "naive", value, cost))
    best_val = np.full(len(out), -np.inf)
    out["uplift_best"], out["uplift_budget"], out["uplift_model"] = np.nan, np.nan, ""
    for s in uplift:
        v, t = profits(arr, "val", s, value, cost), profits(arr, "test", s, value, cost)
        b, tp = choose_on_validation(v, t)
        vbest = np.nanmax(np.where(np.isnan(v), -np.inf, v), axis=1)
        better = vbest > best_val
        best_val = np.where(better, vbest, best_val)
        out.loc[better, "uplift_best"] = tp[better]
        out.loc[better, "uplift_budget"] = b[better]
        out.loc[better, "uplift_model"] = s
    return out


# ---------------------------------------------------------------------------
# Step 3: summaries
# ---------------------------------------------------------------------------
def spread(budgets: np.ndarray) -> float:
    """p10-p90 range of per-seed chosen budgets (robust with 30 seeds; with 5 seeds ~ the min-max range)."""
    lo, hi = np.percentile(budgets, [10, 90])
    return float(hi - lo)


def summarise(curves: pd.DataFrame, value: float, cost: float) -> pd.DataFrame:
    """One row per strategy at one (value, cost): test ₹ at fixed budgets, validation-chosen budget + test ₹."""
    arr = to_arrays(curves)
    rows = []
    key, rank, val_out = curves.dataset.iloc[0], curves.rank_outcome.iloc[0], curves.value_outcome.iloc[0]
    for s in dict.fromkeys(curves.strategy):
        vt, tt = profits(arr, "val", s, value, cost), profits(arr, "test", s, value, cost)
        b, tp = choose_on_validation(vt, tt)
        mean_test = np.nanmean(tt, axis=0)
        opt = int(np.nanargmax(mean_test))
        row = {"dataset": key, "rank_outcome": rank, "value_outcome": val_out, "strategy": s,
               "n_seeds": len(arr["seeds"]), "value_inr": value, "cost_per_contact_inr": cost}
        for k in REPORT_BUDGETS + [100]:
            col = tt[:, k - 1]
            row.update({f"profit_{k}pct_mean": np.nanmean(col), f"profit_{k}pct_p10": np.nanpercentile(col, 10),
                        f"profit_{k}pct_p90": np.nanpercentile(col, 90)})
        row.update({"val_chosen_budget_median": float(np.median(b)), "val_chosen_budget_min": float(b.min()),
                    "val_chosen_budget_max": float(b.max()), "val_chosen_budget_spread_pp": spread(b),
                    "val_chosen_stability": "unstable" if spread(b) > UNSTABLE_SPREAD_PP else "stable",
                    "test_profit_at_val_choice_mean": float(np.nanmean(tp)),
                    "test_profit_at_val_choice_p10": float(np.nanpercentile(tp, 10)),
                    "test_profit_at_val_choice_p90": float(np.nanpercentile(tp, 90)),
                    "optimistic_superseded_test_argmax_budget": float(BUDGETS[opt]),
                    "optimistic_superseded_test_argmax_profit": float(mean_test[opt]),
                    "n_rows_mean": float(curves[curves.part == "test"].n_rows.mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def blanket_vs_best(curves: pd.DataFrame, value: float, cost: float) -> pd.DataFrame:
    """Each ranked strategy at its validation-chosen budget vs contacting everyone, paired per seed (test)."""
    arr = to_arrays(curves)
    rows = []
    for s in [x for x in dict.fromkeys(curves.strategy) if x != "random"]:
        b, tp = choose_on_validation(profits(arr, "val", s, value, cost), profits(arr, "test", s, value, cost))
        everyone = profits(arr, "test", s, value, cost)[:, -1]
        d = tp - everyone
        rows.append({"dataset": curves.dataset.iloc[0], "rank_outcome": curves.rank_outcome.iloc[0], "strategy": s,
                     "val_chosen_budget_median": float(np.median(b)), "test_profit_val_choice_mean": tp.mean(),
                     "test_profit_everyone_mean": everyone.mean(), "gain_vs_everyone_mean": d.mean(),
                     "gain_p10": np.percentile(d, 10), "gain_p90": np.percentile(d, 90),
                     "seeds_better_than_everyone": int((d > 0).sum()), "n_seeds": len(d)})
    return pd.DataFrame(rows)


def cost_curve(curves: pd.DataFrame, value: float, grid: np.ndarray) -> pd.DataFrame:
    arr = to_arrays(curves)
    strategies = list(dict.fromkeys(curves.strategy))
    out = [plans_at_cost(arr, strategies, value, c).assign(cost_per_contact_inr=c) for c in grid]
    return pd.concat(out, ignore_index=True).assign(dataset=curves.dataset.iloc[0],
                                                     rank_outcome=curves.rank_outcome.iloc[0])


def first_crossing(costs: np.ndarray, ahead: np.ndarray) -> float:
    """Smallest cost from which `ahead` is True; NaN if never. (ahead is aligned with sorted costs.)"""
    hit = np.flatnonzero(ahead)
    return float(costs[hit[0]]) if len(hit) else float("nan")


def crossover(cc: pd.DataFrame) -> dict:
    """Where does the best uplift plan beat BOTH blanket send and naive's plan (test profit, per cost)?

    crossover = first grid cost at which the mean uplift plan is ahead of both; the ahead WINDOW runs from there
    to the last cost at which it is ahead (at high costs every plan shrinks to ~₹0 and the sign becomes noise).
    peak = largest mean advantage over max(blanket, naive), the cost where it occurs, and the share of splits
    ahead at that cost. Per-split crossovers give the spread.
    """
    costs = np.sort(cc.cost_per_contact_inr.unique())
    m = cc.groupby("cost_per_contact_inr")[["blanket", "naive_best", "uplift_best"]].mean().reindex(costs)
    ahead = (m.uplift_best > m.blanket) & (m.uplift_best > m.naive_best)
    x = first_crossing(costs, ahead.to_numpy())
    per_seed = []
    for _, g in cc.groupby("seed"):
        g = g.set_index("cost_per_contact_inr").reindex(costs)
        per_seed.append(first_crossing(costs, ((g.uplift_best > g.blanket) & (g.uplift_best > g.naive_best)).to_numpy()))
    per_seed = np.array(per_seed)
    found = per_seed[~np.isnan(per_seed)]
    vs_naive = first_crossing(costs, (m.uplift_best > m.naive_best).to_numpy())
    vs_blanket = first_crossing(costs, (m.uplift_best > m.blanket).to_numpy())
    adv_seed = cc.assign(adv=cc.uplift_best - cc[["blanket", "naive_best"]].max(axis=1))
    adv = adv_seed.groupby("cost_per_contact_inr").adv.mean().reindex(costs)
    on = costs[ahead.to_numpy()]
    peak_cost = float(adv.idxmax())
    at_peak = adv_seed[adv_seed.cost_per_contact_inr == peak_cost].adv
    return {"dataset": cc.dataset.iloc[0], "rank_outcome": cc.rank_outcome.iloc[0],
            "grid_min": costs[0], "grid_max": costs[-1], "n_seeds": cc.seed.nunique(),
            "crossover_cost_mean_curve": x,
            "ahead_window_end": float(on.max()) if len(on) else np.nan,
            "ahead_share_of_window": float(ahead.to_numpy()[(costs >= x) & (costs <= on.max())].mean())
            if len(on) else np.nan,
            "peak_advantage_mean": float(adv.max()), "peak_advantage_cost": peak_cost,
            "splits_ahead_at_peak": int((at_peak > 0).sum()),
            "crossover_vs_blanket_only": vs_blanket, "crossover_vs_naive_only": vs_naive,
            "per_seed_crossover_median": float(np.median(found)) if len(found) else np.nan,
            "per_seed_crossover_p10": float(np.percentile(found, 10)) if len(found) else np.nan,
            "per_seed_crossover_p90": float(np.percentile(found, 90)) if len(found) else np.nan,
            "seeds_with_crossover": int(len(found))}


def break_even_costs(curves: pd.DataFrame, value: float) -> pd.DataFrame:
    """Cost per contact at which a plan's TEST profit is exactly 0: value x incremental / contacts.

    For fixed budgets (10/20/30/100%) and for the plan whose budget maximises this on VALIDATION.
    """
    arr = to_arrays(curves)
    rows = []
    for s in dict.fromkeys(curves.strategy):
        inc_v, cnt_v = arr[("val", s)]
        inc_t, cnt_t = arr[("test", s)]
        be_v, be_t = value * inc_v / cnt_v, value * inc_t / cnt_t
        b, be_chosen = choose_on_validation(be_v, be_t)
        row = {"dataset": curves.dataset.iloc[0], "rank_outcome": curves.rank_outcome.iloc[0], "strategy": s}
        for k in REPORT_BUDGETS + [100]:
            row[f"break_even_cost_{k}pct_mean"] = float(np.nanmean(be_t[:, k - 1]))
        row.update({"break_even_cost_val_chosen_mean": float(np.nanmean(be_chosen)),
                    "break_even_cost_val_chosen_p10": float(np.nanpercentile(be_chosen, 10)),
                    "break_even_cost_val_chosen_p90": float(np.nanpercentile(be_chosen, 90)),
                    "val_chosen_budget_median": float(np.median(b))})
        rows.append(row)
    return pd.DataFrame(rows)


def target_list(key: str, rank_outcome: str, strategy: str, budget_pct: float, seed: int = config.SEED) -> pd.DataFrame:
    """Top-k customers of one seed's test set by a strategy's score (the app's download).

    customer_row = row number in data/processed/<dataset>.parquet. Random = seeded random score.
    """
    col = "random" if strategy == "random" else f"{strategy}__{rank_outcome}"
    p = pd.read_parquet(predictions_path(seed, key), columns=["row", col])
    k = max(1, int(round(budget_pct / 100 * len(p))))
    top = p.iloc[np.argsort(-p[col].to_numpy(), kind="mergesort")[:k]]
    return pd.DataFrame({"rank": np.arange(1, k + 1), "customer_row": top["row"].to_numpy(),
                         "score": top[col].to_numpy(), "strategy": strategy, "ranked_by": rank_outcome})


# ---------------------------------------------------------------------------
# Step 4: figures
# ---------------------------------------------------------------------------
def plot_profit(curves: pd.DataFrame, summary: pd.DataFrame, key: str, rank: str, value: float, cost: float,
                path) -> None:
    priced = add_profit(curves[curves.part == "test"], value, cost)
    n_seeds = curves.seed.nunique()
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for s, g in priced.groupby("strategy", sort=False):
        piv = g.pivot(index="budget_pct", columns="seed", values="profit")
        mean = piv.mean(axis=1)
        r = summary[summary.strategy == s].iloc[0]
        lab = strategy_label(s) + (" [budget unstable]" if r.val_chosen_stability == "unstable" and s != "random"
                                   else "")
        ax.plot(mean.index, mean.to_numpy(), "--" if s == "random" else "-", color=COLORS[s], lw=2, label=lab)
        ax.fill_between(mean.index, piv.quantile(0.1, axis=1), piv.quantile(0.9, axis=1), color=COLORS[s], alpha=0.10)
        if s != "random":
            ax.plot(r.val_chosen_budget_median, r.test_profit_at_val_choice_mean, "o", color=COLORS[s], ms=7, mec="black")
    ax.axhline(0, color="black", lw=0.8)
    ax.plot([], [], "o", color="grey", mec="black", label="● validation-chosen budget (median) → test ₹ (mean)")
    unit = summary.value_outcome.iloc[0]
    ax.set(title=f"Test profit vs budget, mean of {n_seeds} splits (band = 10th–90th percentile over splits)\n"
                 f"{config.DATASETS[key]['label']}, ranked by {rank} models\n"
                 f"₹{value:,.0f} per incremental {unit}, {cost_label(key, cost)}",
           xlabel="Budget (% of test customers contacted, best-scored first)",
           ylabel=f"Profit on one test split (₹, ~{summary.n_rows_mean.iloc[0]:,.0f} customers)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best", title="Strategy (rupee values are assumptions)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_crossover(cc: pd.DataFrame, xo: dict, key: str, rank: str, value: float, path) -> None:
    g = cc.groupby("cost_per_contact_inr")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for col, color, lab in (("blanket", "#8d8d8d", "Contact everyone (blanket send)"),
                            ("naive_best", COLORS["naive"], "Naive response, validation-chosen budget"),
                            ("uplift_best", COLORS["slearner"], "Best uplift plan (model + budget chosen on validation)")):
        ax.plot(g[col].mean().index, g[col].mean(), color=color, lw=2, label=lab)
        ax.fill_between(g[col].mean().index, g[col].quantile(0.1), g[col].quantile(0.9), color=color, alpha=0.12)
    adv = cc.assign(adv=cc.uplift_best - cc[["blanket", "naive_best"]].max(axis=1)).groupby("cost_per_contact_inr").adv
    ax2.plot(adv.mean().index, adv.mean(), color=COLORS["slearner"], lw=2,
             label="Best uplift plan − max(blanket, naive), mean")
    ax2.fill_between(adv.mean().index, adv.quantile(0.1), adv.quantile(0.9), color=COLORS["slearner"], alpha=0.15,
                     label="10th–90th percentile over splits")
    ax2.axhline(0, color="black", lw=0.8)
    for a in (ax, ax2):
        if not np.isnan(xo["crossover_cost_mean_curve"]):
            a.axvline(xo["crossover_cost_mean_curve"], color="black", ls="--", lw=1,
                      label=f"crossover ₹{xo['crossover_cost_mean_curve']:g}" if a is ax else None)
        a.grid(alpha=0.3)
    ax.axhline(0, color="black", lw=0.6)
    fam = config.DATASETS[key]["family"]
    ax.set(title=f"Uplift value vs contact cost: {config.DATASETS[key]['label']}, ranked by {rank} models\n"
                 f"test profit per split, mean of {xo['n_seeds']} splits (band = 10th–90th pct); ₹{value:,.0f} per "
                 f"incremental {cc_value_unit(key)} (assumption)",
           ylabel="Test profit per split (₹)")
    ax2.set(xlabel=f"Cost per {config.COST_CHANNEL[fam]} (₹, assumption)", ylabel="Uplift advantage (₹)")
    ax.legend(fontsize=8, loc="best", title="Plan")
    ax2.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cc_value_unit(key: str) -> str:
    return "visit" if config.DATASETS[key]["family"] == "hillstrom" else "conversion"


# ---------------------------------------------------------------------------
# Step 5: generated summary
# ---------------------------------------------------------------------------
def _be(x: float) -> str:
    return "n/a" if np.isnan(x) else f"₹{x:,.2f}"


def write_business_summary(summary, blanket, xover, be, assumptions) -> str:
    L = ["# Business simulation summary", "",
         "_Generated by `python -m src.simulate`. **Rupee values are assumptions. Data is international (US/EU).**_",
         ""]
    w = L.append
    a = assumptions
    w("## Assumptions and method")
    w("")
    for key in ("hillstrom_a", "hillstrom_b"):
        v = a["values"][key]
        w(f"- {config.DATASETS[key]['label']}: ₹{v['inr']:.0f} per incremental visit (${v['usd']:.2f} × "
          f"₹{a['fx_inr_per_usd']:.0f}/$, {v['source']}); ₹{v['cost_per_contact_inr']:g} per e-mail.")
    v = a["values"]["criteo"]
    w(f"- Criteo: ₹{v['inr']:.0f} per incremental conversion; ₹{v['cost_per_contact_inr']:g} per display impression. "
      "Primary ranking: visit models (PLAN.md §1); conversion models = sensitivity.")
    w("- **Budget choice without leakage:** per seed, the budget (and for 'best uplift plan' also the model) with the "
      "highest **validation** profit is chosen; the reported number is the **test** profit at that choice.")
    w(f"- Seeds: Hillstrom {summary[summary.dataset == 'hillstrom_b'].n_seeds.iloc[0]} splits, Criteo "
      f"{summary[summary.dataset == 'criteo'].n_seeds.iloc[0]} splits. Bands and ranges are 10th–90th percentiles "
      "over splits (the splits overlap, so these are not confidence intervals).")
    w(f"- A strategy's budget is **unstable** if the 10th–90th percentile range of its per-split chosen budgets exceeds "
      f"{UNSTABLE_SPREAD_PP} pp.")
    w("- Phase 6 numbers that chose the budget on the test rows are kept only as `optimistic_superseded_*` columns.")
    w("")
    for (key, rank), g in summary.groupby(["dataset", "rank_outcome"], sort=False):
        primary = next(p for k, r, _, p in SCENARIOS if k == key and r == rank)
        w(f"## {config.DATASETS[key]['label']}: ranked by {rank} models" + ("" if primary else " (sensitivity)")
          + f", {cost_label(key)}")
        w("")
        w("| strategy | test ₹ at 10% | at 20% | at 30% | everyone (100%) | validation-chosen budget: median "
          "(min–max) | stability | test ₹ at that budget (p10–p90) | superseded: test-chosen budget (₹) |")
        w("|---|---|---|---|---|---|---|---|---|")
        for _, r in g.iterrows():
            w(f"| {strategy_label(r.strategy)} | {r.profit_10pct_mean:,.0f} | {r.profit_20pct_mean:,.0f} | "
              f"{r.profit_30pct_mean:,.0f} | {r.profit_100pct_mean:,.0f} | {r.val_chosen_budget_median:.0f}% "
              f"({r.val_chosen_budget_min:.0f}–{r.val_chosen_budget_max:.0f}) | {r.val_chosen_stability} | "
              f"{r.test_profit_at_val_choice_mean:,.0f} ({r.test_profit_at_val_choice_p10:,.0f} to "
              f"{r.test_profit_at_val_choice_p90:,.0f}) | optimistic: {r.optimistic_superseded_test_argmax_budget:.0f}% "
              f"({r.optimistic_superseded_test_argmax_profit:,.0f}) |")
        w("")
        b = blanket[(blanket.dataset == key) & (blanket.rank_outcome == rank)].set_index("strategy")
        best = b.gain_vs_everyone_mean.idxmax()
        r = b.loc[best]
        if r.gain_vs_everyone_mean <= 0:
            w("- **Contacting everyone is the best plan here**: no strategy at its validation-chosen budget beats it on "
              f"test (best: {strategy_label(best)}, ₹{r.gain_vs_everyone_mean:+,.0f}).")
        else:
            w(f"- Best vs contacting everyone: **{strategy_label(best)}** at its validation-chosen budget "
              f"(median {r.val_chosen_budget_median:.0f}%), ₹{r.gain_vs_everyone_mean:+,.0f} on test (p10–p90 "
              f"{r.gain_p10:+,.0f} to {r.gain_p90:+,.0f}; better in {r.seeds_better_than_everyone}/{r.n_seeds} splits).")
        w("")
    w("## Cost crossover: when does the best uplift plan beat both blanket send and naive?")
    w("")
    w("| dataset | ranking | cost grid | uplift ahead of both (mean curve) | peak advantage (cost, splits ahead) | "
      "per-split crossover: median (p10–p90) | splits with a crossover | vs blanket only | vs naive only |")
    w("|---|---|---|---|---|---|---|---|---|")
    for _, r in xover.iterrows():
        x = ("never in grid" if np.isnan(r.crossover_cost_mean_curve) else
             f"₹{r.crossover_cost_mean_curve:g}–₹{r.ahead_window_end:g}")
        pk = (f"₹{r.peak_advantage_mean:+,.0f} at ₹{r.peak_advantage_cost:g} ({r.splits_ahead_at_peak}/{r.n_seeds})"
              if r.peak_advantage_mean > 0 else "never ahead")
        ps = ("n/a" if np.isnan(r.per_seed_crossover_median) else
              f"₹{r.per_seed_crossover_median:g} (₹{r.per_seed_crossover_p10:g}–₹{r.per_seed_crossover_p90:g})")
        vb = "none" if np.isnan(r.crossover_vs_blanket_only) else f"₹{r.crossover_vs_blanket_only:g}"
        vn = "none" if np.isnan(r.crossover_vs_naive_only) else f"₹{r.crossover_vs_naive_only:g}"
        w(f"| {config.DATASETS[r.dataset]['label'].split(':')[0]} | {r.rank_outcome} | ₹{r.grid_min:g}–₹{r.grid_max:g} | "
          f"{x} | {pk} | {ps} | {r.seeds_with_crossover}/{r.n_seeds} | {vb} | {vn} |")
    w("")
    w("At the top of each grid every plan shrinks to tiny budgets and ~₹0 profit, so small advantages there are noise; "
      "the peak advantage and the share of splits ahead at the peak show whether a window matters.")
    w("")
    w("## Break-even cost per contact (test; value × incremental / contacts)")
    w("")
    w("| dataset | ranking | strategy | at 10% | at 20% | at 30% | everyone | highest break-even budget on validation "
      "(median) → its test break-even: mean (p10–p90) |")
    w("|---|---|---|---|---|---|---|---|")
    for _, r in be.iterrows():
        if r.strategy == "random" and r.dataset != "criteo":
            continue
        w(f"| {config.DATASETS[r.dataset]['label'].split(':')[0]} | {r.rank_outcome} | {strategy_label(r.strategy)} | "
          f"{_be(r.break_even_cost_10pct_mean)} | {_be(r.break_even_cost_20pct_mean)} | "
          f"{_be(r.break_even_cost_30pct_mean)} | {_be(r.break_even_cost_100pct_mean)} | "
          f"{r.val_chosen_budget_median:.0f}% → {_be(r.break_even_cost_val_chosen_mean)} "
          f"({_be(r.break_even_cost_val_chosen_p10)}–{_be(r.break_even_cost_val_chosen_p90)}) |")
    w("")
    w("The last column is a different selection from the profit table: it picks the budget whose uplift RATE is highest "
      "(usually a tiny top slice), i.e. the most a contact could cost before even the best slice loses money.")
    w("")
    text = "\n".join(L)
    (config.REPORTS_DIR / "business_summary.md").write_text(text)
    return text


def main() -> None:
    ensure_dirs()
    logger = get_logger("simulate")
    with track_run("business simulation", logger):
        assumptions = default_values()
        (T / "sim_assumptions.json").write_text(json.dumps(assumptions, indent=2))
        curves = pd.concat([scenario_curves(k, r, v, seeds_for(k)) for k, r, v, _ in SCENARIOS], ignore_index=True)
        curves.to_csv(T / "profit_curves.csv", index=False)
        summ, blank, ccs, xos, bes = [], [], [], [], []
        for key, rank, _, primary in SCENARIOS:
            c = curves[(curves.dataset == key) & (curves.rank_outcome == rank)]
            value, cost = assumptions["values"][key]["inr"], default_cost(key)
            s = summarise(c, value, cost).assign(primary=primary)
            summ.append(s)
            blank.append(blanket_vs_best(c, value, cost))
            bes.append(break_even_costs(c, value))
            plot_profit(c, s, key, rank, value, cost, F / f"profit_{key}_{rank}.png")
            cc = cost_curve(c, value, COST_GRIDS[config.DATASETS[key]["family"]])
            ccs.append(cc)
            xo = crossover(cc) | {"primary": primary}
            xos.append(xo)
            plot_crossover(cc, xo, key, rank, value, F / f"cost_crossover_{key}_{rank}.png")
        summary = pd.concat(summ, ignore_index=True)
        summary.to_csv(T / "profit_summary.csv", index=False)
        blanket = pd.concat(blank, ignore_index=True)
        blanket.to_csv(T / "blanket_vs_best.csv", index=False)
        pd.concat(ccs, ignore_index=True).to_csv(T / "cost_curve_by_seed.csv", index=False)
        xover = pd.DataFrame(xos)
        xover.to_csv(T / "cost_crossover.csv", index=False)
        be = pd.concat(bes, ignore_index=True)
        be.to_csv(T / "break_even_cost.csv", index=False)
        (T / "cost_sensitivity.csv").unlink(missing_ok=True)       # Phase 6 table, superseded by cost_crossover
        write_business_summary(summary, blanket, xover, be, assumptions)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary[["dataset", "rank_outcome", "strategy", "n_seeds", "profit_10pct_mean", "profit_20pct_mean",
                       "profit_30pct_mean", "val_chosen_budget_median", "val_chosen_stability",
                       "test_profit_at_val_choice_mean"]].to_string(index=False, float_format="{:,.0f}".format))
        print(xover.to_string(index=False))
    logger.info("Wrote profit tables, cost crossover, break-even costs, figures and business_summary.md")


if __name__ == "__main__":
    main()
