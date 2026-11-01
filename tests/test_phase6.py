"""Phase 6/7 tests: Holm correction, profit formula, persona thresholds, segment uplift.

Run:  python -m pytest -q tests/test_phase6.py
"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src import metrics as M
from src.explain import heterogeneity_test, history_segment_for, segment_uplift
from src.simulate import add_profit


# ----- Holm -----
def test_holm_on_known_p_values():
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, max(0.06, 0.04*1)=0.06; returned in input order
    np.testing.assert_allclose(M.holm_adjust([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(M.holm_adjust([0.5, 0.9]), [1.0, 1.0])        # capped at 1
    out = M.holm_adjust([0.02, np.nan, 0.04])                                 # NaN ignored, m = 2
    assert np.isnan(out[1]) and out[0] == pytest.approx(0.04) and out[2] == pytest.approx(0.04)


def test_holm_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(0).random(7) / 10
    np.testing.assert_allclose(M.holm_adjust(p), sm.multipletests(p, method="holm")[1])


def test_corrected_p_agrees_with_ci():
    rng = np.random.default_rng(1)
    for _ in range(200):
        d = rng.normal(rng.normal(0, 0.02), 0.02, 5)
        _, lo, hi = M.corrected_resampled_ci(d, 60, 20)
        p = M.corrected_resampled_p(d, 60, 20)
        assert (p < 0.05) == (lo > 0 or hi < 0)


# ----- profit formula -----
def test_profit_formula_on_toy_data():
    # 8 customers, score = row order; top 4 = rows 0-3: treated y 1,1 / control y 0,1
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0], float)
    t = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    s = np.arange(8, 0, -1)
    inc = M.incremental_at_counts(y, s, t, np.array([4, 8]))
    assert inc[0] == pytest.approx((2 / 2 - 1 / 2) * 4)                    # (1.0 - 0.5) * 4 = 2
    assert inc[1] == pytest.approx((3 / 4 - 1 / 4) * 8)                    # overall ATE * N = 4
    curves = pd.DataFrame({"incremental": inc, "contacts": [4, 8]})
    prof = add_profit(curves, value=100, cost=10).profit.to_numpy()
    np.testing.assert_allclose(prof, [2 * 100 - 4 * 10, 4 * 100 - 8 * 10])


def test_history_segment_boundaries():
    assert history_segment_for(29.99) == "1) $0 - $100"
    assert history_segment_for(100) == "2) $100 - $200"
    assert history_segment_for(999.99) == "6) $750 - $1,000"
    assert history_segment_for(3345.9) == "7) $1,000 +"


# ----- segment uplift -----
def test_segment_uplift_on_toy_data():
    # segment a: treated 6/10, control 2/10 -> +0.4; segment b: treated 3/10, control 3/10 -> 0
    rows = []
    for seg, yt, yc in (("a", 6, 2), ("b", 3, 3)):
        rows += [{"seg": seg, "treatment": 1, "y": int(i < yt)} for i in range(10)]
        rows += [{"seg": seg, "treatment": 0, "y": int(i < yc)} for i in range(10)]
    s = segment_uplift(pd.DataFrame(rows), "seg", "y").set_index("level")
    assert s.loc["a", "uplift"] == pytest.approx(0.4) and s.loc["b", "uplift"] == pytest.approx(0.0)
    se_a = np.sqrt(np.var([1] * 6 + [0] * 4, ddof=1) / 10 + np.var([1] * 2 + [0] * 8, ddof=1) / 10)
    assert s.loc["a", "ci95_high"] - s.loc["a", "uplift"] == pytest.approx(1.96 * se_a)
    q, dof, p = heterogeneity_test(s.reset_index())
    assert dof == 1 and q > 0 and 0 < p < 1
    same = s.reset_index().assign(uplift=0.1)
    assert heterogeneity_test(same)[0] == pytest.approx(0.0)


@pytest.mark.skipif(not (config.MODELS_DIR / "explain" / "hillstrom_b_visit_surrogate.joblib").exists(),
                    reason="run python -m src.explain first")
def test_score_customers_csv_like_input():
    from src.explain import load_persona_bundle, score_customers
    raw = pd.DataFrame([{"recency": 2, "history": 600, "mens": 0, "womens": 1, "newbie": 1,
                         "zip_code": "Surburban", "channel": "Web"},
                        {"recency": 10, "history": 50, "mens": 1, "womens": 0, "newbie": 0,
                         "zip_code": "Rural", "channel": "Phone"}])
    out = score_customers(raw, load_persona_bundle())
    assert set(out.label) <= {"Persuadable", "Persuadable (high base)", "Sleeping dog", "Sure thing", "Lost cause"}
    assert out.uplift_pp.iloc[0] > out.uplift_pp.iloc[1]               # womens buyer > mens-only buyer
    assert all(len(r.split(" | ")) == 3 for r in out.reasons)
    with pytest.raises(ValueError):
        score_customers(raw.drop(columns="channel"), load_persona_bundle())
