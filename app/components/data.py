"""Shared loaders for every route. Numbers come only from reports/tables (written by the pipeline).

The examiner story uses `story_numbers()`, so every figure it shows is read from a table,
never typed into the page.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.views.common import (ASSUMPTION_NOTE, BADGE, COLORS, LABEL, PLAIN, badge, ds_label, load_json,  # noqa: F401
                              load_predictions, load_preview, load_table, missing_outputs, rgba)
from src import config

# Short names that fit the sidebar (the full label stays in every page header).
SHORT_LABEL = {"hillstrom_a": "Hillstrom A (Mens e-mail)", "hillstrom_b": "Hillstrom B (Womens e-mail)",
               "criteo": "Criteo (30% sample)"}
STORY_KEY = "hillstrom_b"          # the story follows Hillstrom B / visit, the pre-registered headline


def dataset_selector(default: str = "hillstrom_a") -> str:
    """Sidebar dataset picker used by the analyst pages (same key as before, so their logic is unchanged).

    `default` only applies the first time the widget is shown in a session; after that the choice persists.
    """
    labels = {SHORT_LABEL[k]: k for k in config.DATASETS}
    keys = list(labels.values())
    with st.sidebar:
        return labels[st.selectbox("Dataset", list(labels), index=keys.index(default), key="dataset",
                                   help="Full names: " + "; ".join(config.DATASETS[k]["label"] for k in keys))]


@st.cache_data
def story_numbers() -> dict:
    """Everything the 5-step story shows, read from reports/tables."""
    ate = load_table(f"{STORY_KEY}_ate.csv").set_index("outcome").loc["visit"]
    seg = load_table("segment_uplift.csv")
    seg = seg[(seg.dataset == STORY_KEY) & (seg.outcome == "visit") & (seg.variable == "womens")].set_index("level")
    het = load_table("segment_heterogeneity.csv")
    het = het[(het.dataset == STORY_KEY) & (het.outcome == "visit")].set_index("variable").loc["womens"]
    v30 = load_table("vs_naive_30seed.csv")
    v30 = v30[(v30.dataset == STORY_KEY) & (v30.outcome == "visit")].set_index("model")
    m30 = load_table("master_results_30seed.csv")
    m30 = m30[(m30.dataset == STORY_KEY) & (m30.outcome == "visit")].set_index("model")
    xo = load_table("cost_crossover.csv")
    xo = xo[(xo.dataset == STORY_KEY) & (xo.rank_outcome == "visit")].iloc[0]
    sim = load_json("sim_assumptions.json")["values"][STORY_KEY]
    personas = load_json("persona_thresholds.json")
    return {"ate": ate, "seg_yes": seg.loc["1"], "seg_no": seg.loc["0"], "het": het, "v30": v30, "m30": m30,
            "xo": xo, "value": sim["inr"], "default_cost": sim["cost_per_contact_inr"], "personas": personas,
            "n_seeds": int(v30.n_seeds.max()), "uplift_models": [m for m in v30.index if m != "random"]}


@st.cache_data
def cost_curves() -> pd.DataFrame:
    """Mean and 10th/90th percentile test profit per cost for the three plans (Hillstrom B, validation-chosen)."""
    cc = load_table("cost_curve_by_seed.csv")
    cc = cc[(cc.dataset == STORY_KEY) & (cc.rank_outcome == "visit")]
    g = cc.groupby("cost_per_contact_inr")[["blanket", "naive_best", "uplift_best"]]
    out = g.mean().add_suffix("_mean").join(g.quantile(0.1).add_suffix("_p10")).join(g.quantile(0.9).add_suffix("_p90"))
    return out.reset_index()
