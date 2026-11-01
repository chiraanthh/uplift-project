"""Page 5: segment insights (raw-data uplift per segment, heterogeneity tests, drivers, rank overlap)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.views.common import LABEL, badge, ds_label, load_table
from src import config

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]


def render() -> None:
    st.header("Segment insights (Hillstrom)")
    st.caption("Uplift per segment computed straight from the randomised experiment (treated rate − control rate, "
               "all rows, no model), with 95% CIs. Data is international (US/EU).")
    keys = ["hillstrom_a", "hillstrom_b"]
    c = st.columns(2)
    key = c[0].selectbox("Experiment", keys, index=1, format_func=ds_label, key="seg_ds")
    outcome = c[1].selectbox("Outcome", ["visit", "conversion"], key="seg_out")
    seg = load_table("segment_uplift.csv")
    het = load_table("segment_heterogeneity.csv")
    s = seg[(seg.dataset == key) & (seg.outcome == outcome)].reset_index(drop=True)
    h = het[(het.dataset == key) & (het.outcome == outcome)].set_index("variable")

    fig = go.Figure()
    for i, var in enumerate(dict.fromkeys(s.variable)):
        d = s[s.variable == var]
        fig.add_scatter(x=d.uplift * 100, y=[f"{var}: {lv}" for lv in d.level], mode="markers",
                        name=f"{var} (heterogeneity p Holm {h.loc[var, 'p_holm']:.3f})",
                        marker={"color": PALETTE[i % len(PALETTE)], "size": 9},
                        error_x={"type": "data", "symmetric": False, "array": (d.ci95_high - d.uplift) * 100,
                                 "arrayminus": (d.uplift - d.ci95_low) * 100})
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(title=f"Observed uplift per segment with 95% CI: {ds_label(key)}, {outcome}",
                      xaxis_title=f"Uplift in {outcome} rate (percentage points)", yaxis_title="Segment",
                      legend_title="Variable", height=max(420, 26 * len(s) + 160),
                      yaxis={"autorange": "reversed"})
    st.plotly_chart(fig)

    sig = h[h.heterogeneous_holm]
    if len(sig):
        st.success(f"Uplift differs across segments of **{', '.join(sig.index)}** (Cochran's Q, Holm p < 0.05).")
    else:
        st.info(f"**No detectable heterogeneity** on {ds_label(key)} / {outcome}: no variable's segments differ "
                "after Holm. The e-mail's effect looks roughly uniform across the segments we can see, so ranking "
                "customers by uplift has little to work with. This is why uplift models do not beat naive here.")
    if outcome == "conversion":
        st.warning("Conversion rests on few buyers per segment: wide CIs, treat as noise.")
    st.dataframe(h.reset_index()[["variable", "cochran_q", "df", "p_raw", "p_holm", "heterogeneous_holm"]]
                 .style.format({"cochran_q": "{:.1f}", "p_raw": "{:.4f}", "p_holm": "{:.4f}"}), hide_index=True)

    if key == "hillstrom_b" and outcome == "visit":
        st.subheader("What the models say drives uplift (Hillstrom B / visit)")
        c = st.columns(2)
        for col, fig_name, cap in ((c[0], "shap_bar_hillstrom_b.png", "S-learner, SHAP on uplift surrogate"),
                                   (c[1], "cf_importance_hillstrom_b.png", "Causal forest, EconML importance")):
            p = config.FIGURES_DIR / fig_name
            if p.exists():
                col.image(str(p), caption=cap)

    st.subheader("Why uplift beats naive in some places and not others (rank overlap)")
    ov = load_table("overlap.csv")
    best = ov[ov.is_best_uplift_model].copy()
    best["badge"] = [badge(t, d) for t, d in zip(best.tier, best.mean_diff_vs_naive)]
    short = {"hillstrom_a": "Hillstrom A", "hillstrom_b": "Hillstrom B", "criteo": "Criteo"}
    st.dataframe(best.assign(dataset=best.dataset.map(short), model=best.model.map(LABEL))
                 [["dataset", "outcome", "model", "spearman_vs_naive", "top10_overlap", "mean_diff_vs_naive",
                   "p_holm", "badge"]]
                 .style.format({"spearman_vs_naive": "{:.2f}", "top10_overlap": "{:.0%}",
                                "mean_diff_vs_naive": "{:+.4f}", "p_holm": "{:.3f}"}), hide_index=True,
                 column_config={"badge": st.column_config.TextColumn("badge (5 seeds)", width="medium"),
                                "dataset": st.column_config.TextColumn(width="small")})
    hb = _best_verdict("hillstrom_b")
    st.caption("Spearman ρ between the naive score and the best uplift model's score (seed-42 test set; badges = "
               "5-seed verdicts). High ρ (Criteo): naive already ranks persuadable customers near the top, so there is "
               "little left to gain. Moderate ρ with real heterogeneity (Hillstrom B / visit: womens buyers respond far "
               f"more): uplift models re-rank customers; {hb}. No heterogeneity (Hillstrom A): different rankings "
               "cannot help.")


def _best_verdict(key: str) -> str:
    """One generated phrase for the best uplift model on <key>/visit, preferring the 30-seed table."""
    import pandas as pd
    for name, n in (("vs_naive_30seed.csv", len(config.EXTENDED_SEEDS)), ("vs_naive.csv", len(config.EVAL_SEEDS))):
        path = config.TABLES_DIR / name
        if path.exists():
            v = pd.read_csv(path)
            v = v[(v.dataset == key) & (v.outcome == "visit") & (v.model != "random")]
            if len(v):
                r = v.loc[v.mean_diff.idxmax()]
                return (f"over {n} seeds the best ({LABEL[r.model]}) wins {r.wins}/{r.n_seeds} seeds, "
                        f"p Holm {r.p_holm:.3f} → {badge(r.tier, r.mean_diff)}")
    return "no verdict table found"
