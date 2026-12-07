"""/use-cases: where contact is limited, so choosing whom to contact matters."""
import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.data import load_table

st.title("Where would a business use this?")
st.markdown("Uplift modelling helps wherever contact is limited by **money, staff time or customer patience**. "
            "If you can contact everyone at almost no cost, you do not need it.")

st.table(pd.DataFrame(
    [("Telecalling (banks, insurance, ed-tech)", "Calls a team can make in a day", "People a call would change"),
     ("Discounts and coupons", "Every coupon used costs margin", "Those who would not buy without it"),
     ("WhatsApp or SMS campaigns", "Cost per message; too many get you blocked", "Those a message brings back"),
     ("Customer retention (telecom, subscriptions)", "Limited offer budget", "Those who stay because of the offer"),
     ("E-mail frequency caps", "Only so many e-mails per customer", "Who should get this campaign"),
     ("Printed catalogues", "Printing and postage", "Those whose visit depends on receiving one")],
    columns=["Use case", "What limits contact", "Who uplift picks"]).set_index("Use case"))
st.caption("These are possible applications, not tested here. This project tested e-mail only: the method carries "
           "over, the trained model does not. Each channel needs its own randomised test first.")

st.subheader("What a contact limit looks like in our experiment")
p = load_table("profit_summary.csv")
p = p[p.dataset == "hillstrom_b"].set_index("strategy")
names = {"random": "Random", "naive": "Naive model", "slearner": "Uplift model (S-learner)"}
data = pd.DataFrame([(f"{k}%", label, p.loc[s, f"profit_{k}pct_mean"])
                     for k in (10, 20, 30) for s, label in names.items()],
                    columns=["Share of customers contacted", "Ranking", "Test profit (₹)"])
st.plotly_chart(px.bar(data, x="Share of customers contacted", y="Test profit (₹)", color="Ranking",
                       barmode="group"))
gain = p.loc["slearner", "profit_20pct_mean"] / p.loc["naive", "profit_20pct_mean"] - 1
st.markdown(f"Contacting only 20%, the uplift model earns **{gain:.0%} more** than the naive model with the same "
            f"number of e-mails. With no limit, e-mailing everyone earns more than either "
            f"(₹{p.loc['naive', 'profit_100pct_mean']:,.0f}).")
st.caption("Womens e-mail, mean of 30 test splits, ₹548 per extra visit and ₹5 per e-mail (assumptions).")
st.page_link("routes/story.py", label="Back to the walkthrough →")
