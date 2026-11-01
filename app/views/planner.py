"""Page 3: campaign planner. Budgets chosen on VALIDATION rows, profit reported on TEST rows.

profit_curves.csv stores the incremental outcome per part (val/test) x seed x strategy x budget,
which does not depend on rupee values. Moving a slider re-prices those numbers and re-runs the
validation budget choice (src.simulate), so nothing here looks at test rows to pick a budget.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.views.common import COLORS, LABEL, TABLE_LABEL, ds_label, load_json, load_table, rgba
from src import config
from src.simulate import (COST_GRIDS, UNSTABLE_SPREAD_PP, add_profit, cost_curve, crossover, plans_at_cost,
                          summarise, target_list, to_arrays)


def _label(s: str) -> str:
    return LABEL.get(s, s)


@st.cache_data(max_entries=8)       # Criteo lists can be ~30 MB each: keep only a few in memory
def _target_csv(key: str, rank: str, strategy: str, budget: int) -> bytes:
    return target_list(key, rank, strategy, budget).to_csv(index=False).encode()


@st.cache_data(max_entries=16)
def _cost_curve(key: str, rank: str, value: float):
    curves = load_table("profit_curves.csv")
    c = curves[(curves.dataset == key) & (curves.rank_outcome == rank)]
    cc = cost_curve(c, value, COST_GRIDS[config.DATASETS[key]["family"]])
    return cc, crossover(cc)


def render(key: str) -> None:
    st.header(f"Campaign planner: {ds_label(key)}")
    a = load_json("sim_assumptions.json")
    v = a["values"][key]
    unit, channel = v["priced_outcome"], v["cost_channel"]
    if key == "criteo":
        rank = st.radio("Rank customers with models trained on", ["visit", "conversion"], horizontal=True,
                        key="plan_rank", help="visit = primary (PLAN.md: train on visit, price conversions); "
                                              "conversion = sensitivity check")
    else:
        rank = "visit"
    curves = load_table("profit_curves.csv")
    curves = curves[(curves.dataset == key) & (curves.rank_outcome == rank)]
    all_strats = list(dict.fromkeys(curves.strategy))
    n_seeds = curves.seed.nunique()
    c = st.columns(3)
    budget = c[0].slider("Budget: % of customers contacted", 1, 100, 20, step=1, key="budget")
    help_v = (f"Default = control-arm spend per visit on train rows (${v['usd']:.2f}) × ₹{a['fx_inr_per_usd']:.0f}/$"
              if unit == "visit" else "Default ₹500 per conversion (assumption)")
    value = c[1].number_input(f"Value per incremental {unit} (₹, assumption)", min_value=0.0,
                              value=float(round(v["inr"])), step=10.0, key=f"plan_value_{key}", help=help_v)
    # Widget keys include the dataset: Streamlit keeps a widget's value per key, so a shared key would carry
    # Hillstrom's ₹5 e-mail cost over to Criteo instead of its own ₹0.2 default.
    cost = c[2].number_input(f"Cost per {channel} (₹, assumption)", min_value=0.0,
                             value=float(v["cost_per_contact_inr"]),
                             step=1.0 if key != "criteo" else 0.05, key=f"plan_cost_{key}", format="%.2f")
    strats = st.multiselect("Strategies", all_strats, default=all_strats, format_func=_label, key="plan_strats")
    if not strats:
        st.warning("Pick at least one strategy.")
        return

    sub = curves[curves.strategy.isin(strats)]
    summ = summarise(sub, value, cost).set_index("strategy")
    test = add_profit(sub[sub.part == "test"], value, cost)
    agg = test.groupby(["strategy", "budget_pct"]).profit
    mean, p10, p90 = agg.mean(), agg.quantile(0.1), agg.quantile(0.9)
    n_rows = int(sub[sub.part == "test"].n_rows.mean())

    st.subheader(f"Test profit at {budget}% budget (mean of {n_seeds} splits, ~{n_rows:,} customers each)")
    rnd = mean.loc[("random", budget)] if "random" in strats else None
    for start in range(0, len(strats), 4):
        cols = st.columns(4)
        for col, s in zip(cols, strats[start:start + 4]):
            m = mean.loc[(s, budget)]
            delta = None if (s == "random" or rnd is None) else f"{m - rnd:+,.0f} ₹ vs random"
            col.metric(_label(s), f"₹{m:,.0f}", delta,
                       help=f"10th–90th percentile over splits: ₹{p10.loc[(s, budget)]:,.0f} to ₹{p90.loc[(s, budget)]:,.0f}")

    fig = go.Figure()
    for s in strats:
        r = summ.loc[s]
        x = mean.loc[s].index
        fig.add_scatter(x=x, y=p90.loc[s], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=p10.loc[s], mode="lines", line={"width": 0}, fill="tonexty",
                        fillcolor=rgba(COLORS[s], 0.10), showlegend=False, hoverinfo="skip")
        unstable = r.val_chosen_stability == "unstable" and s != "random"
        fig.add_scatter(x=x, y=mean.loc[s], mode="lines", name=_label(s) + (" (budget unstable)" if unstable else ""),
                        line={"color": COLORS[s], "width": 2, "dash": "dash" if s == "random" else "solid"})
        if s != "random" and not unstable:
            fig.add_scatter(x=[r.val_chosen_budget_median], y=[r.test_profit_at_val_choice_mean], mode="markers",
                            showlegend=False, marker={"symbol": "circle", "size": 10, "color": COLORS[s],
                                                      "line": {"width": 1}},
                            hovertext=f"{_label(s)}: validation-chosen budget {r.val_chosen_budget_median:.0f}% (median)")
    fig.add_scatter(x=[None], y=[None], mode="markers", marker={"symbol": "circle", "color": "grey"},
                    name="● validation-chosen budget (stable only)")
    fig.add_vline(x=budget, line_dash="dot", annotation_text=f"chosen {budget}%")
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(title=f"Test profit vs budget: {ds_label(key)}, ranked by {rank} models<br>"
                            f"<sup>₹{value:,.0f} per {unit}, ₹{cost:g} per {channel} (assumptions); band = 10th–90th "
                            f"percentile over {n_seeds} splits</sup>",
                      xaxis_title="Budget (% of test customers contacted, best-scored first)",
                      yaxis_title="Profit per test split (₹)", legend_title="Strategy", height=520)
    st.plotly_chart(fig)

    st.subheader("Plans chosen on validation, scored on test")
    arr = to_arrays(sub)
    plans = plans_at_cost(arr, strats, value, cost) if "naive" in strats else None
    if plans is not None and plans.uplift_model.ne("").all():
        c = st.columns(3)
        c[0].metric("Contact everyone", f"₹{plans.blanket.mean():,.0f}")
        c[1].metric("Naive, validation-chosen budget", f"₹{plans.naive_best.mean():,.0f}",
                    f"median budget {plans.naive_budget.median():.0f}%", delta_color="off")
        c[2].metric("Best uplift plan (model + budget on validation)", f"₹{plans.uplift_best.mean():,.0f}",
                    f"{plans.uplift_best.mean() - max(plans.blanket.mean(), plans.naive_best.mean()):+,.0f} ₹ vs "
                    "better of the other two")
        chosen = plans.uplift_model.map(_label).value_counts()
        st.caption("Uplift model chosen on validation, per split: " + ", ".join(f"{m} {n}" for m, n in chosen.items())
                   + f". Median budget {plans.uplift_budget.median():.0f}%.")
        r = summ.drop(index=[s for s in ("random", "naive") if s in summ.index])
        if len(r) and (r.val_chosen_stability == "unstable").all():
            st.warning(f"**Budgets are unstable** for every uplift model: the validation-chosen budget varies by more "
                       f"than {UNSTABLE_SPREAD_PP} pp across splits (10th–90th pct). Read the curve, not a single "
                       "recommended budget.")
    else:
        st.caption("Select naive and at least one uplift model to compare plans.")
    t = summ.reset_index()
    rs = lambda x: f"₹{x:,.0f}"  # noqa: E731
    st.dataframe(pd.DataFrame({
        "strategy": t.strategy.map(TABLE_LABEL), "₹ 10%": t.profit_10pct_mean.map(rs), "₹ 20%": t.profit_20pct_mean.map(rs),
        "₹ 30%": t.profit_30pct_mean.map(rs), "₹ everyone": t.profit_100pct_mean.map(rs),
        "val budget": t.val_chosen_budget_median.map("{:.0f}%".format),
        "spread": t.val_chosen_budget_spread_pp.map("{:.0f} pp".format), "stability": t.val_chosen_stability,
        "test ₹ at val budget": t.test_profit_at_val_choice_mean.map(rs),
        "superseded*": t.optimistic_superseded_test_argmax_budget.map("{:.0f}%".format)}),
        hide_index=True)
    st.caption("CT = class transformation. val budget = median validation-chosen budget over splits; spread = its 10th–90th percentile range. "
               "*superseded = Phase 6 budget picked on the test rows themselves (optimistic); reference only.")

    st.subheader("Uplift value vs contact cost (crossover)")
    cc, xo = _cost_curve(key, rank, float(value))
    g = cc.groupby("cost_per_contact_inr")
    fig = go.Figure()
    for col, color, name in (("blanket", COLORS["random"], "Contact everyone"),
                             ("naive_best", COLORS["naive"], "Naive, validation-chosen budget"),
                             ("uplift_best", COLORS["slearner"], "Best uplift plan (validation-chosen)")):
        x = g[col].mean().index
        fig.add_scatter(x=x, y=g[col].quantile(0.9), mode="lines", line={"width": 0}, showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=x, y=g[col].quantile(0.1), mode="lines", line={"width": 0}, fill="tonexty",
                        fillcolor=rgba(color, 0.12), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=g[col].mean(), mode="lines", name=name, line={"color": color, "width": 2})
    if not np.isnan(xo["crossover_cost_mean_curve"]):
        fig.add_vline(x=xo["crossover_cost_mean_curve"], line_dash="dash",
                      annotation_text=f"crossover ₹{xo['crossover_cost_mean_curve']:g}")
    fig.add_vline(x=cost, line_dash="dot", line_color="grey", annotation_text="your cost",
                  annotation_position="bottom right")
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(title=f"Test profit vs cost per {channel} (value ₹{value:,.0f} per {unit}; band = 10th–90th pct "
                            f"over {xo['n_seeds']} splits)",
                      xaxis_title=f"Cost per {channel} (₹, assumption)", yaxis_title="Profit per test split (₹)",
                      legend_title="Plan", height=480)
    st.plotly_chart(fig)
    x = xo["crossover_cost_mean_curve"]
    if np.isnan(x):
        st.caption(f"No cost in ₹{xo['grid_min']:g}–₹{xo['grid_max']:g} where the best uplift plan beats both blanket "
                   "send and naive (mean of splits). All plans are chosen on validation rows.")
    else:
        st.caption(f"The best uplift plan beats both blanket send and naive between **₹{x:g} and "
                   f"₹{xo['ahead_window_end']:g}** per {channel}, peaking at ₹{xo['peak_advantage_mean']:,.0f} per split "
                   f"at ₹{xo['peak_advantage_cost']:g} ({xo['splits_ahead_at_peak']}/{xo['n_seeds']} splits ahead there). "
                   "Near the top of the grid every plan shrinks to ~₹0, so small advantages there are noise. All plans "
                   "are chosen on validation rows.")

    st.subheader("Download a target list")
    dl = st.selectbox("Strategy for the list", strats, format_func=_label, key="dl_strategy",
                      index=strats.index("slearner") if "slearner" in strats else 0)      # default: S-learner
    st.download_button(f"Download top {budget}% customers (seed-42 test set) as CSV",
                       data=_target_csv(key, rank, dl, budget),
                       file_name=f"targets_{key}_{dl}_{rank}_{budget}pct.csv", mime="text/csv", key="dl_button")
    st.caption("customer_row = row number in data/processed/<dataset>.parquet. Only test-set customers are listed, "
               "because they are the only ones no model has seen.")
