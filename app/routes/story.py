"""/story: the examiner walkthrough in 5 steps (Hillstrom B / visit). Deep link: /story?step=N.

Each step: at most one chart and two plain sentences. Every number is read from reports/tables
(app.components.data.story_numbers); jargon carries a tooltip from the glossary.
"""
import streamlit as st

from app.components.charts import experiment_chart, finding_chart, models_chart, money_chart
from app.components.data import LABEL, badge, cost_curves, story_numbers
from app.components.plain import CUSTOMER_TYPES, TERMS

N_STEPS = 5
TITLES = ["The problem", "The experiment", "The finding", "The models", "The money"]
FULL = {1: ("routes/analyst_persona.py", "customer persona tool"), 2: ("routes/analyst_explorer.py", "dataset explorer"),
        3: ("routes/analyst_segments.py", "segment insights"), 4: ("routes/analyst_comparison.py", "model comparison"),
        5: ("routes/analyst_planner.py", "campaign planner")}


def current_step() -> int:
    """Step from ?step=N (clamped to 1..5); defaults to 1."""
    try:
        return min(max(int(st.query_params.get("step", 1)), 1), N_STEPS)
    except ValueError:
        return 1


def go_to(step: int) -> None:
    st.query_params["step"] = str(step)


def pp(x: float) -> str:
    return f"{x * 100:+.1f} percentage points"


step = current_step()
st.title(f"Step {step} of {N_STEPS}: {TITLES[step - 1]}")
st.markdown(" ".join("●" if i <= step else "○" for i in range(1, N_STEPS + 1)) +
            f"  &nbsp; _{' → '.join(TITLES)}_")
n = story_numbers()

if step == 1:
    st.markdown("A shop can e-mail every customer, but some would buy anyway and some never will, so part of the "
                "budget is wasted.")
    st.markdown("**Uplift** modelling looks for the customers the e-mail actually *changes*.", help=TERMS["Uplift"])
    shares = n["personas"]["shares"]
    share = {"Persuadable": shares["Persuadable"] + shares["Persuadable (high base)"],
             "Sure thing": shares["Sure thing"], "Lost cause": shares["Lost cause"],
             "Sleeping dog": shares["Sleeping dog"]}
    cols = st.columns(4)
    for col, (name, text) in zip(cols, CUSTOMER_TYPES):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.markdown(text)
            st.caption(f"{share[name]:.1%} of test customers (Hillstrom B model)")

elif step == 2:
    a = n["ate"]
    st.markdown(f"In Hillstrom B, {int(a.n_treated):,} customers got the Womens e-mail and {int(a.n_control):,} got nothing, "
                "chosen by a coin flip.", help=TERMS["Randomised experiment"])
    st.markdown(f"{a.treated_mean:.1%} of e-mailed customers visited the website vs {a.control_mean:.1%} without it: "
                f"the e-mail added **{pp(a.ate)}** on average (95% CI {a.ci95_low * 100:+.1f} to "
                f"{a.ci95_high * 100:+.1f}).", help=TERMS["Confidence interval (CI)"])
    st.plotly_chart(experiment_chart(a))

elif step == 3:
    y, o, h = n["seg_yes"], n["seg_no"], n["het"]
    st.markdown(f"For customers who bought womens clothing last year the e-mail adds **{pp(y.uplift)}** "
                f"(CI {y.ci95_low * 100:+.1f} to {y.ci95_high * 100:+.1f}); for everyone else only **{pp(o.uplift)}** "
                f"(CI {o.ci95_low * 100:+.1f} to {o.ci95_high * 100:+.1f}).", help=TERMS["Uplift"])
    st.markdown(f"The gap is very unlikely to be chance (Holm-corrected p = {h.p_holm:.0e}), so *who* you e-mail "
                "matters.", help=TERMS["Holm correction"])
    st.plotly_chart(finding_chart(y, o))

elif step == 4:
    v, k = n["v30"].loc["slearner"], n["n_seeds"]
    st.markdown(f"On {k} fresh train/test splits the S-learner ranked persuadable customers better than the naive "
                f"model in **{v.wins} of {v.n_seeds}**.", help=TERMS["Qini coefficient"])
    st.markdown(f"After correcting for testing {int(v.holm_family_size)} uplift models at once the gain stays "
                f"significant (p = {v.p_holm:.3f}); verdict: **{badge(v.tier, v.mean_diff)}**.",
                help=TERMS["Holm correction"])
    st.plotly_chart(models_chart(n["m30"], k))
    others = [f"{LABEL[m]} {badge(n['v30'].loc[m, 'tier'], n['v30'].loc[m, 'mean_diff'])}"
              for m in n["uplift_models"] if m != "slearner"]
    st.caption("Other uplift models (pre-registered, Holm over all five): " + "; ".join(others) + ".")

else:
    xo, curves = n["xo"], cost_curves()
    lo, hi = int(curves.cost_per_contact_inr.min()), int(curves.cost_per_contact_inr.max())
    cost = st.slider("All-in cost of contacting one customer (₹, what-if)", lo, hi, int(n["default_cost"]), key="story_cost",
                     help="Rupee values are assumptions; the data is from a US retailer.")
    st.info("Sending a plain e-mail costs very little, so for e-mail alone the answer is: e-mail everyone. "
            "Higher values are a what-if for campaigns where each contact has real extra cost. "
            "The experiment tested e-mail only.")
    r = curves.set_index("cost_per_contact_inr").loc[float(cost)]
    plans = {"E-mail everyone": r.blanket_mean, "Naive model's best plan": r.naive_best_mean,
             "Uplift model's best plan": r.uplift_best_mean}
    best = max(plans, key=plans.get)
    st.markdown(f"At ₹{cost} per contact the best plan is **{best.lower()}** (₹{plans[best]:,.0f} per campaign of "
                f"~8.5K customers).", help="Each plan's budget is chosen on validation customers and scored on test "
                                           "customers it never saw.")
    st.markdown(f"Uplift targeting wins when a contact costs between **₹{xo.crossover_cost_mean_curve:g} and "
                f"₹{xo.ahead_window_end:g}**; when contacts are cheaper, e-mailing everyone is as good or better.",
                help=TERMS["Crossover cost"])
    c = st.columns(3)
    for col, (name, val) in zip(c, plans.items()):
        col.metric(name, f"₹{val:,.0f}")
    st.plotly_chart(money_chart(curves, xo, cost))
    st.page_link("routes/use_cases.py", label="Where is contact limited? See real use cases →")

path, what = FULL[step]
st.page_link(path, label=f"See full analysis: {what} →")
c = st.columns([1, 1, 4])
if c[0].button("← Back", key="story_back", disabled=step == 1):
    go_to(step - 1)
    st.rerun()
if c[1].button("Next →", key="story_next", disabled=step == N_STEPS, type="primary"):
    go_to(step + 1)
    st.rerun()
