"""Phase 8 tests: validation-chosen budgets, cost crossover, persona rules, pre-registration order,
30-seed Holm table, and README reproducibility.

Run:  python -m pytest -q tests/test_phase8.py
"""
import re
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src import config
from src import metrics as M
from src.explain import PERSONAS, persona_label, persona_thresholds
from src.simulate import BUDGETS, choose_on_validation, crossover, plans_at_cost

T = config.TABLES_DIR


# ----- budget selection on VALIDATION, profit on TEST -----
def test_budget_is_chosen_on_validation_not_test():
    b = np.arange(1, 6)
    val = np.array([[1.0, 5.0, 3.0, 2.0, 0.0],          # validation peaks at budget 2
                    [0.0, 1.0, 2.0, 9.0, 1.0]])         # ... and at budget 4
    test = np.array([[0.0, 1.0, 2.0, 3.0, 99.0],        # the test peak (99 at budget 5) must be ignored
                     [7.0, 0.0, 0.0, 4.0, 0.0]])
    budget, profit = choose_on_validation(val, test, b)
    np.testing.assert_array_equal(budget, [2, 4])
    np.testing.assert_array_equal(profit, [1.0, 4.0])
    nan_val = np.array([[np.nan, 1.0, np.nan, 0.5, 0.2]])   # NaN validation profit is never chosen
    assert choose_on_validation(nan_val, np.zeros((1, 5)), b)[0][0] == 2


def _arrays(n_seeds=3):
    """Toy curves: naive best at a small budget; one uplift model peaks later; budgets 1..100."""
    k = BUDGETS.astype(float)
    cnt = np.tile(k * 10, (n_seeds, 1))
    inc_naive = np.tile(np.minimum(k, 20) * 0.5, (n_seeds, 1))
    inc_up = np.tile(np.minimum(k, 40) * 0.6, (n_seeds, 1))
    arr = {("val", "naive"): (inc_naive, cnt), ("test", "naive"): (inc_naive, cnt),
           ("val", "slearner"): (inc_up, cnt), ("test", "slearner"): (inc_up * 0.9, cnt),
           ("val", "random"): (inc_naive, cnt), ("test", "random"): (inc_naive, cnt), "seeds": list(range(n_seeds))}
    return arr


def test_plans_at_cost_uses_validation_choice():
    arr = _arrays()
    out = plans_at_cost(arr, ["random", "naive", "slearner"], value=100.0, cost=1.0)
    # value*inc - cost*cnt: naive  50k - 10k grows while k <= 20 -> best 20; uplift 60k - 10k grows to k = 40
    assert (out.naive_budget == 20).all() and (out.uplift_budget == 40).all() and (out.uplift_model == "slearner").all()
    expected_test = 100 * 40 * 0.6 * 0.9 - 1.0 * 400        # TEST profit at the validation-chosen budget
    np.testing.assert_allclose(out.uplift_best, expected_test)
    np.testing.assert_allclose(out.blanket, 100 * 20 * 0.5 - 1.0 * 1000)


def test_crossover_finds_first_cost_where_uplift_beats_both():
    rows = []
    for seed in range(4):
        for c in [1, 2, 3, 4, 5]:
            rows.append({"dataset": "d", "rank_outcome": "visit", "seed": seed, "cost_per_contact_inr": c,
                         "blanket": 13 - 3 * c, "naive_best": 6.0, "uplift_best": 5.0 + 0.5 * c + 0.1 * seed})
    xo = crossover(pd.DataFrame(rows))
    # mean uplift = 5.15 + 0.5c: 5.65, 6.15, 6.65 ... beats naive (6) from c=2, blanket (10, 7, 4 ...) from c=3
    assert xo["crossover_vs_naive_only"] == 2 and xo["crossover_vs_blanket_only"] == 3
    assert xo["crossover_cost_mean_curve"] == 3 and xo["ahead_window_end"] == 5 and xo["ahead_share_of_window"] == 1
    assert xo["peak_advantage_cost"] == 5 and xo["splits_ahead_at_peak"] == 4
    assert xo["seeds_with_crossover"] == 4 and xo["per_seed_crossover_median"] == 3


# ----- persona rules -----
def test_persona_rules_and_thresholds():
    uplift = np.array([-0.01, 0.0, 0.01, 0.02, 0.03, 0.04])     # median of uplift >= 0: 0.02
    baseline = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50])   # median of all: 0.25
    thr = persona_thresholds(uplift, baseline)
    assert thr["uplift_median_nonneg"] == pytest.approx(0.02) and thr["baseline_median"] == pytest.approx(0.25)
    assert persona_label(-0.001, 0.9, thr) == "Sleeping dog"            # negative uplift wins over everything
    assert persona_label(0.03, 0.10, thr) == "Persuadable"              # high uplift, low base
    assert persona_label(0.03, 0.40, thr) == "Persuadable (high base)"  # high uplift, high base
    assert persona_label(0.01, 0.40, thr) == "Sure thing"               # low uplift, high base
    assert persona_label(0.01, 0.10, thr) == "Lost cause"               # low uplift, low base
    assert persona_label(0.02, 0.25, thr) == "Persuadable (high base)"  # ties at the medians count as high
    grid = [persona_label(u, b, thr) for u in np.linspace(-0.05, 0.1, 31) for b in np.linspace(0, 1, 31)]
    assert set(grid) == set(PERSONAS)                                   # every class reachable, nothing else


@pytest.mark.skipif(not (T / "persona_thresholds.json").exists(), reason="run python -m src.explain first")
def test_persona_shares_reported_and_balanced():
    import json
    thr = json.loads((T / "persona_thresholds.json").read_text())
    assert set(thr["shares"]) == set(PERSONAS) and sum(thr["shares"].values()) == pytest.approx(1.0)
    big = max(thr["shares"].values())
    text = (config.REPORTS_DIR / "explain_summary.md").read_text()
    assert big <= 0.45 or "> 45%" in text                              # either balanced or explained


# ----- pre-registration and the 30-seed table -----
@pytest.mark.skipif(not (T / "vs_naive_30seed.csv").exists(), reason="30-seed evaluation not run yet")
def test_preregistration_precedes_30_seed_results():
    pre = config.REPORTS_DIR / "preregistration.md"
    stamp = re.search(r"\*\*Registered:\*\* (\S+)", pre.read_text()).group(1)
    registered = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    first_ext_model = min(p.stat().st_mtime for s in range(47, 72) for k in config.EXTENDED_DATASETS
                          for p in (config.MODELS_DIR / f"s{s}" / k).rglob("*.joblib"))
    assert registered < first_ext_model < (T / "vs_naive_30seed.csv").stat().st_mtime
    assert pre.stat().st_mtime < first_ext_model


@pytest.mark.skipif(not (T / "vs_naive_30seed.csv").exists(), reason="30-seed evaluation not run yet")
def test_30_seed_table_has_raw_and_holm_p():
    from src.evaluate import verdict
    v = pd.read_csv(T / "vs_naive_30seed.csv")
    assert set(v.dataset) == set(config.EXTENDED_DATASETS) and (v.n_seeds == len(config.EXTENDED_SEEDS)).all()
    for _, g in v[v.model != "random"].groupby(["dataset", "outcome"]):
        np.testing.assert_allclose(g.p_holm, M.holm_adjust(g.p_raw.to_numpy()))
    for _, r in v.iterrows():
        assert r.verdict == verdict(r.ci95_low, r.ci95_high, r.p_holm)
    from src.report import comparison_line
    text = (config.REPORTS_DIR / "phase5_summary.md").read_text()
    for _, r in v.iterrows():
        assert comparison_line(r) in text


# ----- README is generated and reproducible -----
@pytest.mark.skipif(not (T / "cost_crossover.csv").exists(), reason="run the pipeline first")
def test_readme_block_is_generated_and_reproducible():
    from src.report import END, README, START, readme_block, readme_runtimes_block
    block = readme_block()
    assert block == readme_block()                                     # deterministic
    text = README.read_text()
    assert block in text, "README §5 is stale: run python -m src.report"
    assert readme_runtimes_block() in text, "README §2 runtimes are stale: run python -m src.report"
    table = text.split("## 2. Run order")[1].split("<!-- AUTO-RUNTIMES:START -->")[0]
    assert not any(u in table for u in (" min |", " s |", " h |")), "hand-typed runtimes left in the §2 table"
    between = text.split(START, 1)[1].split(END, 1)[0]
    assert re.search(r"\d", between)                                   # the numbers live inside the block
