"""/ : landing page with two entry points."""
import streamlit as st

st.title("Uplift targeting: who is worth e-mailing?")
st.markdown("Find the customers a campaign actually changes, not the ones who would buy anyway.")
c = st.columns(2)
with c[0].container(border=True):
    st.subheader("Examiner walkthrough")
    st.markdown("Five short steps: the problem, the experiment, the finding, the models and the money. "
                "Plus a customer tool and a glossary.")
    st.page_link("routes/story.py", label="Start the walkthrough →", query_params={"step": "1"})
    st.page_link("routes/story_persona.py", label="Try a customer →")
    st.page_link("routes/glossary.py", label="Glossary →")
with c[1].container(border=True):
    st.subheader("Analyst dashboard")
    st.markdown("Full tables, every model, all datasets (Hillstrom A/B, Criteo), Holm-corrected verdicts, "
                "profit planner, persona tool with CSV upload, segment insights.")
    st.page_link("routes/analyst_explorer.py", label="Dataset explorer →")
    st.page_link("routes/analyst_comparison.py", label="Model comparison →")
    st.page_link("routes/analyst_planner.py", label="Campaign planner →")
