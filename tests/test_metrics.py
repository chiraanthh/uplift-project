"""Cross-check src.metrics against scikit-uplift and assert basic invariants.

Run:  python -m pytest -q
"""
import warnings

import numpy as np
import pytest

from src import metrics as M


def _toy(n=4000, seed=0, continuous=False):
    """Random data where treatment helps more when x is large (so a good score exists)."""
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = rng.integers(0, 2, n)
    p = 0.1 + 0.15 * t * x
    y = (rng.random(n) < p).astype(float)
    if continuous:
        y = y * rng.gamma(2.0, 50.0, n)
    score = x + rng.normal(0, 0.3, n)        # informative but noisy
    return y, score, t


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_sklift(seed):
    sk = pytest.importorskip("sklift.metrics")
    y, s, t = _toy(seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)   # sklift uses a deprecated sklearn helper
        assert M.qini_coef(y, s, t) == pytest.approx(sk.qini_auc_score(y, s, t), abs=1e-9)
        assert M.auuc(y, s, t) == pytest.approx(sk.uplift_auc_score(y, s, t), abs=1e-9)
        for k in (0.1, 0.2, 0.3):
            assert M.uplift_at_k(y, s, t, k) == pytest.approx(
                sk.uplift_at_k(y, s, t, strategy="overall", k=k), abs=1e-12)
        x1, v1 = M.qini_curve(y, s, t)
        x2, v2 = sk.qini_curve(y, s, t)
        np.testing.assert_allclose(x1, x2)
        np.testing.assert_allclose(v1, v2)


def test_ties_match_sklift():
    sk = pytest.importorskip("sklift.metrics")
    y, s, t = _toy(seed=3)
    s = np.round(s, 1)                                # force many tied scores
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        assert M.qini_coef(y, s, t) == pytest.approx(sk.qini_auc_score(y, s, t), abs=1e-9)


def test_perfect_and_random():
    y, s, t = _toy(seed=4)
    assert M.qini_coef(y, M._oracle_score(y, t), t) == pytest.approx(1.0)
    # A constant score is one big tie -> straight line -> coefficient 0.
    assert M.qini_coef(y, np.zeros_like(s), t) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("continuous", [False, True])
def test_curves_share_end_point(continuous):
    y, s, t = _toy(seed=5, continuous=continuous)
    ends = {M.qini_curve(y, sc, t)[1][-1] for sc in (s, -s, np.zeros_like(s))}
    assert max(ends) - min(ends) < 1e-6


@pytest.mark.parametrize("continuous", [False, True])
def test_profit_equal_at_full_budget(continuous):
    y, s, t = _toy(seed=6, continuous=continuous)
    df = M.profit_curve(y, t, {"a": s, "b": -s}, np.array([10, 50, 100]), value=500, cost=5)
    full = df[df.budget_pct == 100]
    expected = M.overall_ate(y, t) * len(y) * 500 - len(y) * 5
    np.testing.assert_allclose(full.profit.to_numpy(), expected, rtol=1e-9)


def test_decile_table_shape():
    y, s, t = _toy(seed=7)
    d = M.uplift_by_decile(y, s, t)
    assert len(d) == 10 and d.n.sum() == len(y)
    assert d.observed_uplift.iloc[0] > d.observed_uplift.iloc[-1]   # informative score


def test_ties_count_at_expected_value_under_random_order():
    """A partial tie block must not depend on file order: compare with the average over random orders."""
    rng = np.random.default_rng(8)
    n = 600
    t = np.r_[np.ones(300), np.zeros(300)].astype(int)             # file sorted by treatment (like Criteo)
    y = (rng.random(n) < np.where(t == 1, 0.3, 0.1)).astype(float)
    s = np.r_[rng.random(100) + 1, np.zeros(500)]                    # one big tie block of 500 rows
    k = np.array([50, 200, 400, 600])
    got = M.incremental_at_counts(y, s, t, k)
    sims = []
    for _ in range(3000):                                          # random order of rows within the tie
        perm = rng.permutation(n)
        sims.append(M.incremental_at_counts(y[perm], s[perm] + 1e-9 * rng.random(n) * (s[perm] == 0), t[perm], k))
    np.testing.assert_allclose(got, np.mean(sims, axis=0), rtol=0.03, atol=0.5)
    # file order no longer matters: reversing the rows gives the same answer
    np.testing.assert_allclose(M.incremental_at_counts(y[::-1], s[::-1], t[::-1], k), got)
    assert M.uplift_at_k(y, s, t, 0.5) == pytest.approx(M.uplift_at_k(y[::-1], s[::-1], t[::-1], 0.5))
    d1, d2 = M.uplift_by_decile(y, s, t), M.uplift_by_decile(y[::-1], s[::-1], t[::-1])
    np.testing.assert_allclose(d1.observed_uplift, d2.observed_uplift)
