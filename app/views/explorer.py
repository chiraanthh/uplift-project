"""Page 1: dataset explorer (sizes, arms, outcome rates, randomisation check)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.views.common import ds_label, load_json, load_preview, load_table
from src import config


def render(key: str) -> None:
    st.header(f"Dataset explorer: {ds_label(key)}")
    s = load_json("dataset_stats.json")[key]
    split = load_table("seed_results.csv")
    n_test = int(split[(split.dataset == key) & (split.seed == config.SEED)].n_test.iloc[0])
    c = st.columns(4)
    c[0].metric("Rows (processed)", f"{s['rows']:,}")
    c[1].metric("Columns", f"{s['columns']}")
    c[2].metric("Treatment share", f"{s['treatment_share']:.1%}")
    c[3].metric("Test rows per split (60/20/20)", f"{n_test:,}")
    if key == "criteo":
        st.caption(f"Criteo is a seeded {config.CRITEO_SAMPLE_FRAC:.0%} sample of the 13,979,592-row v2.1 file "
                   "(features f0–f11 are anonymised).")

    st.subheader("Outcome rates by arm and raw uplift (all rows, 95% CI)")
    ate = load_table(f"{key}_ate.csv")
    st.dataframe(ate.assign(**{"uplift (pp)": ate.ate * 100, "CI low (pp)": ate.ci95_low * 100,
                               "CI high (pp)": ate.ci95_high * 100})
                 [["outcome", "treated_mean", "control_mean", "uplift (pp)", "CI low (pp)", "CI high (pp)",
                   "relative_lift_pct", "n_treated", "n_control"]],
                 hide_index=True)

    st.subheader("Randomisation check: standardised mean difference (treated vs control)")
    smd = load_table(f"{key}_smd.csv").sort_values("abs_smd")
    fig = go.Figure(go.Bar(x=smd.smd, y=smd.feature, orientation="h", name="SMD", marker_color="#00798c"))
    for x in (-0.1, 0.1):
        fig.add_vline(x=x, line_dash="dash", line_color="#d1495b")
    fig.add_scatter(x=[None], y=[None], mode="lines", line={"dash": "dash", "color": "#d1495b"},
                    name="±0.1 imbalance threshold")
    fig.update_layout(title=f"SMD per feature: {ds_label(key)} (|SMD| < 0.1 = balanced)",
                      xaxis_title="Standardised mean difference", yaxis_title="Feature",
                      legend_title="Legend", height=max(300, 22 * len(smd) + 120))
    st.plotly_chart(fig)
    worst = smd.abs_smd.max()
    st.caption(f"Largest |SMD| = {worst:.3f}: " + ("all features balanced, consistent with randomisation."
                                                   if worst < 0.1 else "some imbalance: check the EDA."))
    with st.expander("Preview (first 10 rows of the processed data)"):
        st.dataframe(load_preview(key))
