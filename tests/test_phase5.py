"""Phase 4/5 tests: model formulas, signs and shapes, bootstrap bands, disk guard, summary wording.

Run:  python -m pytest -q
"""
import functools
import logging
import time

import numpy as np
import pandas as pd
import pytest

from src import config
from src import metrics as M
from src import utils
from src.models import (CausalForestModel, ClassTransformationModel, SLearner, nuisance_y_params,
                        transformed_outcome)

LOG = logging.getLogger("test")
SMALL_GRID = {"num_leaves": [7], "learning_rate": [0.1]}


def _synthetic(n=6000, effect=0.2, seed=0):
    """Randomised experiment, p(treated)=0.5; effect grows with x0 (0 at x0=0, `effect` at x0=1)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x0": rng.random(n), "x1": rng.random(n)}).astype(np.float32)
    t = rng.integers(0, 2, n)
    p = np.clip(0.3 + effect * t * X.x0.to_numpy(), 0.01, 0.99)
    y = (rng.random(n) < p).astype(float)
    return X, y, t


# ----- transformed outcome -----
def test_transformed_outcome_formula():
    y = np.array([1, 1, 0, 0])
    t = np.array([1, 0, 1, 0])
    np.testing.assert_allclose(transformed_outcome(y, t, 0.85), [1 / 0.85, -1 / 0.15, 0, 0])
    np.testing.assert_allclose(transformed_outcome(y, t, 0.5), [2, -2, 0, 0])


def test_transformed_outcome_mean_is_ate_with_unequal_split():
    rng = np.random.default_rng(1)
    n, p = 400_000, 0.85
    t = (rng.random(n) < p).astype(int)
    y = (rng.random(n) < 0.04 + 0.01 * t).astype(float)
    z = transformed_outcome(y, t, t.mean())
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert z.mean() == pytest.approx(ate, abs=3 * z.std() / np.sqrt(n))


def test_transformed_outcome_rejects_bad_share():
    with pytest.raises(ValueError):
        transformed_outcome([1], [1], 1.0)


def test_standard_ct_target():
    np.testing.assert_array_equal(ClassTransformationModel.target([1, 1, 0, 0], [1, 0, 1, 0]), [1, 0, 0, 1])


# ----- S-learner sign -----
@pytest.mark.parametrize("effect", [0.3, -0.25])
def test_slearner_uplift_sign(effect, tmp_path):
    X, y, t = _synthetic(effect=effect)
    Xv, yv, tv = _synthetic(n=3000, effect=effect, seed=1)
    m = SLearner("classification", SMALL_GRID).fit(X, y, t, Xv, yv, tv, tmp_path, LOG)
    u = m.predict_uplift(Xv)
    assert np.sign(u.mean()) == np.sign(effect)


# ----- causal forest -----
def test_cf_predict_shape_and_sign(tmp_path):
    X, y, t = _synthetic(n=4000, effect=0.4)
    Xv, yv, tv = _synthetic(n=1500, effect=0.4, seed=2)
    my = nuisance_y_params({"num_leaves": 7, "learning_rate": 0.1, "n_estimators": 50})
    m = CausalForestModel().fit(X, y, t, Xv, yv, tv, tmp_path, LOG, model_y_params=my,
                                grid={"min_samples_leaf": [20], "model_t": ["constant"]}, seed=0)
    u = m.predict_uplift(Xv)
    assert u.shape == (len(Xv),)
    assert u.mean() > 0                                    # true effect is positive everywhere
    assert np.corrcoef(u, Xv.x0)[0, 1] > 0                 # and grows with x0


# ----- bootstrap bands -----
def test_bootstrap_band_width_positive():
    rng = np.random.default_rng(3)
    n = 3000
    t = rng.integers(0, 2, n)
    x = rng.random(n)
    y = (rng.random(n) < 0.1 + 0.15 * t * x).astype(float)
    bands, coefs = M.bootstrap_qini_bands(y, t, {"good": x, "noise": rng.random(n)}, n_boot=30, seed=0)
    inner = bands[(bands.pct > 0)]
    assert ((inner.band_high - inner.band_low) > 0).all()
    assert (bands[bands.pct == 0].band_high == 0).all()     # every curve starts at (0, 0)
    assert set(coefs.model) == {"good", "noise"} and len(coefs) == 60


def test_corrected_ci_is_wider_than_naive_t():
    d = np.array([0.01, 0.02, -0.005, 0.015, 0.03])
    mean, lo, hi = M.corrected_resampled_ci(d, n_train=60, n_test=20)
    from scipy import stats
    plain = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
    assert mean == pytest.approx(d.mean())
    assert hi - mean > plain


# ----- disk guard -----
def test_disk_check_aborts_cleanly(monkeypatch):
    monkeypatch.setattr(utils, "free_disk_gb", lambda path=None: 1.2)
    with pytest.raises(SystemExit, match="ABORT: only 1.20 GB free"):
        utils.check_disk(LOG, min_gb=3.0, what="unit test")


def test_disk_check_passes_when_enough(monkeypatch):
    monkeypatch.setattr(utils, "free_disk_gb", lambda path=None: 50.0)
    utils.check_disk(LOG, min_gb=3.0)


# ----- child-process limits -----
def test_run_with_limits_stops_on_timeout():
    res = utils.run_with_limits(functools.partial(time.sleep, 30), {}, "sleep test", LOG,
                                max_seconds=1.5, max_gb=50)
    assert res["status"] == "timeout" and res["seconds"] < 10


# ----- summary wording follows the CIs + Holm exactly -----
def test_verdict_rule():
    from src.evaluate import tier, verdict
    assert verdict(0.01, 0.02, 0.01) == "significantly better than naive (survives Holm)"
    assert verdict(-0.02, -0.01, 0.01) == "significantly worse than naive (survives Holm)"
    assert verdict(0.01, 0.02, 0.06).startswith("marginal: better")
    assert verdict(-0.02, -0.01, 0.2).startswith("marginal: worse")
    assert verdict(-0.01, 0.02, 0.9).startswith("not significantly")
    assert verdict(0.01, 0.02).startswith("significantly better") and "uncorrected" in verdict(0.01, 0.02)
    assert [tier(verdict(*a)) for a in [(0.01, 0.02, 0.01), (0.01, 0.02, 0.06), (-0.01, 0.02, 0.9), (0.01, 0.02)]] == \
        ["significant", "marginal", "noise", "baseline"]


def test_summary_matches_vs_naive_cis():
    vs_path = config.TABLES_DIR / "vs_naive.csv"
    summary = config.REPORTS_DIR / "phase5_summary.md"
    if not (vs_path.exists() and summary.exists()):
        pytest.skip("run python -m src.evaluate first")
    from src.evaluate import verdict
    from src.report import comparison_line
    text = summary.read_text()
    vs = pd.read_csv(vs_path)
    for _, r in vs.iterrows():
        assert r.verdict == verdict(r.ci95_low, r.ci95_high, r.p_holm), f"stored verdict disagrees: {r.to_dict()}"
        # raw p and the CI are the same test: p < 0.05 exactly when the CI excludes 0
        assert r.significant_raw == ((r.ci95_low > 0) or (r.ci95_high < 0))
        assert comparison_line(r) in text, f"summary line missing or different for {r.dataset}/{r.outcome}/{r.model}"
    # stored Holm p-values are the Holm adjustment of the stored raw p-values, per dataset/outcome family
    for _, g in vs[vs.model != "random"].groupby(["dataset", "outcome"]):
        np.testing.assert_allclose(g.p_holm, M.holm_adjust(g.p_raw.to_numpy()))
    # each tier word appears exactly as often as the table justifies
    sec2 = text.split("## 2.")[1].split("## 3.")[0]
    assert sec2.count("→ significantly") == int(vs.verdict.str.startswith("significantly").sum())
    assert sec2.count("→ marginal") == int(vs.verdict.str.startswith("marginal").sum())
