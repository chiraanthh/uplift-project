"""Streamlit app: one app, several routes (st.navigation + st.Page with url_path).

Run (from the project folder):  streamlit run app/streamlit_app.py      then open http://localhost:8501

Routes
    /                    landing: two cards (Examiner walkthrough, Analyst dashboard)
    /story               examiner walkthrough, 5 steps, deep link /story?step=N
    /use-cases           where contact is limited, and what that is worth in the experiment
    /story-persona       type in a customer: plain label, advice, three reasons
    /glossary            ten terms, one line each
    /analyst-explorer    dataset explorer          (logic in app/views/explorer.py)
    /analyst-comparison  model comparison           (app/views/comparison.py)
    /analyst-planner     campaign planner           (app/views/planner.py)
    /analyst-persona     persona tool + CSV upload  (app/views/persona.py)
    /analyst-segments    segment insights           (app/views/segments.py)

The app never trains anything: it reads the pipeline's files (src.evaluate, src.simulate,
src.explain); the persona pages score input through api/scoring.py (30 Hillstrom B seed models, calibrated).
"""
from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run app/streamlit_app.py` puts app/ (not the project root) on the
# import path, so add the root manually; otherwise `import src` / `import app` fail.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components.data import ASSUMPTION_NOTE, missing_outputs  # noqa: E402

st.set_page_config(page_title="Uplift targeting", layout="wide")

PAGES = {
    "": [st.Page("routes/landing.py", title="Home", icon="🏠", default=True)],
    "Examiner": [st.Page("routes/story.py", title="Walkthrough", icon="📖", url_path="story"),
                 st.Page("routes/use_cases.py", title="Use cases", icon="💼", url_path="use-cases"),
                 st.Page("routes/story_persona.py", title="Try a customer", icon="🧑", url_path="story-persona"),
                 st.Page("routes/glossary.py", title="Glossary", icon="📚", url_path="glossary")],
    "Analyst": [st.Page("routes/analyst_explorer.py", title="Dataset explorer", url_path="analyst-explorer"),
                st.Page("routes/analyst_comparison.py", title="Model comparison", url_path="analyst-comparison"),
                st.Page("routes/analyst_planner.py", title="Campaign planner", url_path="analyst-planner"),
                st.Page("routes/analyst_persona.py", title="Customer persona", url_path="analyst-persona"),
                st.Page("routes/analyst_segments.py", title="Segment insights", url_path="analyst-segments")],
}
page = st.navigation(PAGES)
st.info(ASSUMPTION_NOTE, icon="💱")
missing = missing_outputs()
if missing:
    st.error("Pipeline outputs missing. Run the steps in README section 2.\n\nMissing: " + ", ".join(missing))
    st.stop()
page.run()
