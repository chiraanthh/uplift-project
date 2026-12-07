"""Headless tests of the 5-page Streamlit app (need the pipeline outputs to exist).

Run:  python -m pytest -q tests/test_app.py
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

if not (ROOT / "reports" / "tables" / "profit_curves.csv").exists():
    pytest.skip("run the pipeline first (evaluate, simulate, explain)", allow_module_level=True)

from app.components.data import SHORT_LABEL  # noqa: E402
from src import config  # noqa: E402

ROUTES = {"Home": "routes/landing.py", "Walkthrough": "routes/story.py", "Try a customer": "routes/story_persona.py",
          "Glossary": "routes/glossary.py", "Use cases": "routes/use_cases.py", "Dataset explorer": "routes/analyst_explorer.py",
          "Model comparison": "routes/analyst_comparison.py", "Campaign planner": "routes/analyst_planner.py",
          "Customer persona": "routes/analyst_persona.py", "Segment insights": "routes/analyst_segments.py"}
PAGES = ["Dataset explorer", "Model comparison", "Campaign planner", "Customer persona", "Segment insights"]
STRATEGY_LABELS = set(config.MODEL_LABELS.values())


def _app(page: str, **query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    if page != "Home":
        at.switch_page(ROUTES[page]).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _profits(at):
    return [m.value for m in at.metric if m.label in STRATEGY_LABELS]


def test_every_route_loads_with_assumption_banner():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    for page, path in ROUTES.items():
        at.switch_page(path).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert "Rupee values are assumptions. Data is international (US/EU)." in at.info[0].value


@pytest.mark.parametrize("page", PAGES[:3])
def test_dataset_pages_work_for_every_dataset(page):
    at = _app(page)
    for ds in at.sidebar.selectbox(key="dataset").options:
        at.sidebar.selectbox(key="dataset").set_value(ds).run()
        assert not at.exception, (page, ds, [e.value for e in at.exception])


@pytest.mark.parametrize("dataset_index", [0, 1, 2])
def test_planner_sliders_update_live(dataset_index):
    at = _app("Campaign planner")
    at.sidebar.selectbox(key="dataset").set_value(at.sidebar.selectbox(key="dataset").options[dataset_index]).run()
    key = list(config.DATASETS)[dataset_index]
    before = _profits(at)
    assert len(before) == len(config.models_for(key, "visit")) + 1     # every model + random
    at.slider(key="budget").set_value(60).run()
    assert not at.exception and _profits(at) != before
    after_budget = _profits(at)
    at.number_input(key=f"plan_cost_{key}").set_value(40.0 if key != "criteo" else 1.5).run()
    assert not at.exception and _profits(at) != after_budget
    at.multiselect(key="plan_strats").set_value(["random", "naive", "slearner"]).run()
    assert not at.exception and len(_profits(at)) == 3
    assert any("Download" in b.label for b in at.get("download_button"))
    if key == "criteo":
        at.radio(key="plan_rank").set_value("conversion").run()
        assert not at.exception


def test_planner_uses_validation_plans_cost_defaults_and_crossover():
    at = _app("Campaign planner")
    for key, default in (("hillstrom_b", 5.0), ("criteo", 0.2)):
        at.sidebar.selectbox(key="dataset").set_value(SHORT_LABEL[key]).run()
        assert not at.exception
        assert at.number_input(key=f"plan_cost_{key}").value == pytest.approx(default)  # per-dataset default
        labels = [m.label for m in at.metric]
        assert "Best uplift plan (model + budget on validation)" in labels and "Contact everyone" in labels
        assert any("crossover" in c.value.lower() or "beats both" in c.value for c in at.caption)
        subheaders = [h.value for h in at.subheader]
        assert "Uplift value vs contact cost (crossover)" in subheaders


def test_comparison_has_holm_badges_and_overlap():
    at = _app("Model comparison")
    if (config.TABLES_DIR / "vs_naive_30seed.csv").exists():                          # Hillstrom A is the default
        assert any("Pre-registered" in s.value for s in at.success)
    shown = [d.value for d in at.dataframe]
    assert any("p_holm" in df.columns and "badge" in df.columns for df in shown)
    assert any("Spearman" in m.label for m in at.metric)
    at.selectbox(key="cmp_out").set_value("conversion").run()
    assert not at.exception
    at.multiselect(key="cmp_models").set_value(at.multiselect(key="cmp_models").value[:2]).run()
    assert not at.exception


def test_persona_returns_label_and_three_reasons():
    at = _app("Customer persona")
    labels = {"Persuadable", "Persuadable (high base)", "Sleeping dog", "Sure thing", "Lost cause"}
    persona = next(m.value for m in at.metric if m.label == "Persona")
    assert persona in labels
    reasons = [m.value for m in at.markdown if m.value.startswith("- ") and "e-mail effect" in m.value]
    assert len(reasons) == 3
    uplift_before = next(m.value for m in at.metric if m.label.startswith("Predicted uplift"))
    at.checkbox(key="p_womens").set_value(False).run()                 # strongest driver on Hillstrom B
    assert not at.exception
    assert next(m.value for m in at.metric if m.label.startswith("Predicted uplift")) != uplift_before


def test_segments_page_states_hillstrom_a_has_no_detectable_heterogeneity():
    at = _app("Segment insights")
    at.selectbox(key="seg_ds").set_value("hillstrom_a").run()
    assert not at.exception
    assert any("No detectable heterogeneity" in i.value for i in at.info)
    at.selectbox(key="seg_ds").set_value("hillstrom_b").run()
    assert any("womens" in s.value for s in at.success)


# ----- examiner routes -----
@pytest.mark.parametrize("step", [1, 2, 3, 4, 5])
def test_story_deep_link_each_step(step):
    at = _app("Walkthrough", step=str(step))
    assert at.title[0].value.startswith(f"Step {step} of 5")
    assert len(at.get("plotly_chart")) <= 1                                  # at most one chart per step
    assert any("See full analysis" in pl.proto.label for pl in at.get("page_link"))


def test_story_next_back_and_bad_step():
    at = _app("Walkthrough", step="99")                                        # out of range -> clamped
    assert at.title[0].value.startswith("Step 5 of 5")
    at = _app("Walkthrough")
    assert at.title[0].value.startswith("Step 1 of 5")
    at.button(key="story_next").click().run()
    assert at.title[0].value.startswith("Step 2 of 5") and str(at.query_params["step"]).strip("[]'") == "2"
    at.button(key="story_back").click().run()
    assert at.title[0].value.startswith("Step 1 of 5")


def test_story_numbers_come_from_tables():
    import pandas as pd
    seg = pd.read_csv(config.TABLES_DIR / "segment_uplift.csv")
    seg = seg[(seg.dataset == "hillstrom_b") & (seg.outcome == "visit") & (seg.variable == "womens")]
    yes = seg[seg.level.astype(str) == "1"].uplift.iloc[0]
    at = _app("Walkthrough", step="3")
    assert any(f"{yes * 100:+.1f} percentage points" in m.value for m in at.markdown)
    v = pd.read_csv(config.TABLES_DIR / "vs_naive_30seed.csv")
    v = v[(v.dataset == "hillstrom_b") & (v.outcome == "visit") & (v.model == "slearner")].iloc[0]
    at = _app("Walkthrough", step="4")
    assert any(f"{v.wins} of {v.n_seeds}" in m.value for m in at.markdown)
    xo = pd.read_csv(config.TABLES_DIR / "cost_crossover.csv")
    xo = xo[(xo.dataset == "hillstrom_b") & (xo.rank_outcome == "visit")].iloc[0]
    at = _app("Walkthrough", step="5")
    assert any(f"₹{xo.crossover_cost_mean_curve:g} and ₹{xo.ahead_window_end:g}" in m.value for m in at.markdown)
    before = [m.value for m in at.metric]
    at.slider(key="story_cost").set_value(26).run()
    assert not at.exception and [m.value for m in at.metric] != before


def test_story_persona_label_advice_and_three_plain_reasons():
    at = _app("Try a customer")
    labels = {"Persuadable", "Persuadable (high base)", "Sleeping dog", "Sure thing", "Lost cause"}
    big = [m.value for m in at.markdown if m.value.startswith("# :")]
    assert len(big) == 1 and any(lab in big[0] for lab in labels)
    reasons = [m.value for m in at.markdown if m.value.startswith("- Customer ")]
    assert len(reasons) == 3 and all("percentage points" in r for r in reasons)
    at.toggle(key="sp_womens").set_value(False).run()
    assert not at.exception and [m.value for m in at.markdown if m.value.startswith("- Customer ")] != reasons


def test_glossary_has_ten_terms():
    at = _app("Glossary")
    assert len([m for m in at.markdown if m.value.startswith("**")]) == 10


def test_planner_defaults_hillstrom_b_slearner_20pct_5_rupees():
    at = _app("Campaign planner")
    assert at.sidebar.selectbox(key="dataset").value == SHORT_LABEL["hillstrom_b"]
    assert at.slider(key="budget").value == 20
    assert at.number_input(key="plan_cost_hillstrom_b").value == pytest.approx(5.0)
    assert at.selectbox(key="dl_strategy").value == "slearner"


# ----- one scoring source: Streamlit persona pages == product API -----
def _api_score(customer: dict) -> dict:
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        out = c.post("/score", json=[{"id": "x", **customer}]).json()
    return {"persona": out["persona"][0], "uplift_pp": out["uplift_calibrated"][0] * 100}


DEFAULT_CUSTOMER = {"recency": 2, "history": 600.0, "mens": 0, "womens": 1, "newbie": 0, "zip_code": "Surburban",
                    "channel": "Web"}


def test_streamlit_and_api_share_one_scorer():
    import app.views.persona as persona_view
    import api.engine
    import api.scoring
    assert persona_view.get_ensemble is api.scoring.get_ensemble and api.engine.get_ensemble is api.scoring.get_ensemble
    import inspect
    import app.routes  # noqa: F401  (package exists)
    src = (ROOT / "app" / "routes" / "story_persona.py").read_text() + inspect.getsource(persona_view)
    assert "score_customers" not in src            # the old seed-42-only scorer is no longer used by the app


@pytest.mark.parametrize("womens,recency", [(1, 2), (0, 2), (1, 11)])
def test_same_customer_same_label_in_streamlit_and_api(womens, recency):
    customer = {**DEFAULT_CUSTOMER, "womens": womens, "recency": recency}
    api_r = _api_score(customer)
    at = _app("Customer persona")
    at.checkbox(key="p_womens").set_value(bool(womens)).run()
    at.slider(key="p_recency").set_value(recency).run()
    assert not at.exception
    assert next(m.value for m in at.metric if m.label == "Persona") == api_r["persona"]
    shown = next(m.value for m in at.metric if m.label.startswith("Predicted uplift"))
    assert shown == f"{api_r['uplift_pp']:+.2f} pp"
    st = _app("Try a customer")
    st.toggle(key="sp_womens").set_value(bool(womens)).run()
    st.slider(key="sp_recency").set_value(recency).run()
    big = [m.value for m in st.markdown if m.value.startswith("# :")][0]
    assert f"[{api_r['persona']}]" in big
