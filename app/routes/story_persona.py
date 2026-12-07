"""/story-persona: type in a customer, get a plain label, one line of advice and three plain reasons."""
import pandas as pd
import streamlit as st

from app.components.data import load_json
from app.components.plain import ADVICE, COLOR, plain_reason
from app.views.persona import _ensemble

st.title("Who is this customer?")
st.caption("Hillstrom B model (Womens e-mail): mean of 30 seed models, calibrated to measured uplift; the same scoring as "
           "the product app. Data is from a US retailer; rupee values elsewhere are assumptions.")
ens = _ensemble()
zips = ens.categories["zip_code"]
channels = ens.categories["channel"]

with st.container(border=True):
    c = st.columns(3)
    womens = c[0].toggle("Bought womens clothing last year", value=True, key="sp_womens")
    mens = c[1].toggle("Bought mens clothing last year", value=False, key="sp_mens")
    newbie = c[2].toggle("New customer this year", value=False, key="sp_newbie")
    c = st.columns(4)
    recency = c[0].slider("Months since last purchase", 1, 12, 2, key="sp_recency")
    history = c[1].number_input("$ spent last year", min_value=0.0, value=600.0, step=25.0, key="sp_history")
    zip_code = c[2].selectbox("Area", zips, index=zips.index("Surburban"), key="sp_zip",
                              format_func=lambda z: "Suburban" if z == "Surburban" else z)
    channel = c[3].selectbox("Shops via", channels, index=channels.index("Web"), key="sp_channel")

one = pd.DataFrame([{"recency": recency, "history": history, "mens": int(mens), "womens": int(womens),
                     "newbie": int(newbie), "zip_code": zip_code, "channel": channel}])
r = ens.score_frame(one).iloc[0]

st.markdown(f"# :{COLOR[r.label]}[{r.label}]")
st.markdown(f"**{ADVICE[r.label]}**")
st.markdown("**Why:**")
for feature, value, effect in r.reason_items:
    st.markdown(f"- {plain_reason(feature, value, effect)}")

thr = load_json("persona_thresholds.json")
with st.expander("How the label is decided (thresholds)"):
    st.markdown(
        f"- Predicted extra visit chance from the e-mail (calibrated to held-out results): **{r.uplift_pp:+.2f} percentage "
        f"points**; chance of visiting "
        f"without it: **{r.baseline_visit_prob:.1%}**.\n"
        f"- *Sleeping dog* if the e-mail lowers the visit chance. Otherwise **high effect** = at least "
        f"{thr['uplift_median_nonneg'] * 100:.2f} points and **high base** = at least {thr['baseline_median']:.1%}, "
        "both medians of the test customers.\n"
        "- Persuadable = high effect, low base · Persuadable (high base) = high effect, high base · "
        "Sure thing = low effect, high base · Lost cause = low effect, low base.\n\n"
        "Thresholds were set on the seed-42 model's raw scores (test-customer shares there: "
        + ", ".join(f"{k} {v:.0%}" for k, v in thr["shares"].items()) + ").")
st.page_link("routes/analyst_persona.py", label="See full analysis: analyst persona tool (CSV upload) →")
