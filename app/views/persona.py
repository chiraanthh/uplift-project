"""Page 4: customer persona (Hillstrom B only: its features are readable; Criteo's f0-f11 are not).

Scoring comes from api.scoring (the same 30-seed mean + calibration as the product API), so a customer gets
the same numbers and label in both apps.
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from app.views.common import load_json
from api.scoring import Ensemble, get_ensemble
from src.explain import PERSONA_FEATURES

COLOR = {"Persuadable": "green", "Persuadable (high base)": "green", "Sleeping dog": "red", "Sure thing": "blue",
         "Lost cause": "gray"}


@st.cache_resource
def _ensemble() -> Ensemble:
    """The shared scorer (30 seed models + calibration), loaded once per server."""
    return get_ensemble()


def render() -> None:
    st.header("Customer persona: Hillstrom B (Womens E-Mail vs No E-Mail), outcome = visit")
    st.caption("Model: mean of the 30 pre-registered seed S-learners, calibrated to the uplift measured on held-out test "
               "customers (the same scoring as the product API). Works on Hillstrom only, because Criteo's features "
               "(f0–f11) are anonymised. Data is international (US/EU).")
    thr = load_json("persona_thresholds.json")
    with st.expander("How the label is chosen (thresholds from the seed-42 test set)", expanded=True):
        st.markdown(
            f"- **Sleeping dog**: calibrated uplift < 0 (the e-mail makes a visit less likely)\n"
            f"- otherwise **high uplift** = calibrated uplift ≥ **{thr['uplift_median_nonneg'] * 100:.2f} pp** (median among "
            f"customers with uplift ≥ 0) and **high base** = baseline P(visit | no e-mail) ≥ "
            f"**{thr['baseline_median']:.1%}** (median of all test customers):\n"
            "  - **Persuadable** = high uplift, low base · **Persuadable (high base)** = high uplift, high base\n"
            "  - **Sure thing** = low uplift, high base · **Lost cause** = low uplift, low base\n\n"
            "Thresholds were set on the seed-42 model's raw scores, where the test-customer shares were: "
            + ", ".join(f"{k} {v:.1%}" for k, v in thr["shares"].items()) + ".")
    ens = _ensemble()
    zips = ens.categories["zip_code"]
    channels = ens.categories["channel"]
    st.subheader("Customer form")
    c = st.columns(4)
    recency = c[0].slider("Months since last purchase (recency)", 1, 12, 2, key="p_recency")
    history = c[1].number_input("$ spent in the past year (history)", min_value=0.0, value=600.0, step=10.0,
                                key="p_history")
    zip_code = c[2].selectbox("Area (zip_code)", zips, index=zips.index("Surburban"), key="p_zip",
                              format_func=lambda z: "Suburban" if z == "Surburban" else z)
    channel = c[3].selectbox("Purchase channel", channels, index=channels.index("Web"), key="p_channel")
    c = st.columns(3)
    mens = c[0].checkbox("Bought mens merchandise last year", value=False, key="p_mens")
    womens = c[1].checkbox("Bought womens merchandise last year", value=True, key="p_womens")
    newbie = c[2].checkbox("New customer (this year)", value=False, key="p_newbie")
    one = pd.DataFrame([{"recency": recency, "history": history, "mens": int(mens), "womens": int(womens),
                         "newbie": int(newbie), "zip_code": zip_code, "channel": channel}])
    r = ens.score_frame(one).iloc[0]

    c = st.columns([1, 1, 2])          # the persona label needs the room
    c[0].metric("Predicted uplift (calibrated)", f"{r.uplift_pp:+.2f} pp",
                help=f"Raw 30-model mean {r.uplift_raw_pp:+.2f} pp, spread ± {r.uplift_spread_pp:.2f} pp")
    c[1].metric("Baseline P(visit | no e-mail)", f"{r.baseline_visit_prob:.1%}")
    c[2].metric("Persona", r.label)
    st.markdown(f"### :{COLOR[r.label]}[{r.label}]: {r.suggestion}")
    st.markdown("**Top 3 reasons** (SHAP on the seed-42 uplift surrogate, R² "
                f"{ens.bundle['r2_test']:.3f} vs that model; it approximates the 30-model mean):")
    for text, (_f, _v, effect) in zip(r.reasons.split(" | "), r.reason_items):
        st.markdown(f"- {text} ({effect:+.2f} pp)")
    st.caption("history_segment is derived from history: " + r.history_segment.replace("$", "\\$") + ".")

    st.subheader("Or score a CSV of customers")
    st.caption("Columns needed: " + ", ".join(PERSONA_FEATURES) + " (mens/womens/newbie as 0/1).")
    up = st.file_uploader("Upload CSV", type="csv", key="p_upload")
    if up is not None:
        try:
            scored = ens.score_frame(pd.read_csv(io.BytesIO(up.getvalue())))
        except (ValueError, KeyError) as e:
            st.error(f"Could not score the file: {e}")
        else:
            scored = scored.drop(columns=["reason_items"])          # structured copy of `reasons`, not for display
            view = scored[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel", "uplift_pp",
                           "uplift_raw_pp", "label"]].round({"uplift_pp": 2, "uplift_raw_pp": 2})
            view["action"] = scored.suggestion.str.split(":").str[0]     # "Target" / "Skip ..."; full text in the CSV
            st.dataframe(view, hide_index=True)
            st.caption("uplift_pp is calibrated; uplift_raw_pp is the raw 30-model mean. The downloaded CSV also has "
                       "history_segment, the spread, baseline_visit_prob, naive_visit_prob and the three reasons.")
            st.download_button("Download scored CSV", scored.to_csv(index=False).encode(), "personas_scored.csv",
                               "text/csv", key="p_dl")
