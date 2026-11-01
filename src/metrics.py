"""Uplift evaluation metrics, implemented from scratch with numpy.

All functions take three equally long 1-D arrays:
    y          observed outcome (0/1 for visit/conversion, or a number for spend)
    score      model score used for ranking (higher = target first)
    treatment  1 if the row was treated (got the e-mail / ad), 0 if control

Formulas follow scikit-uplift (sklift 0.5.1), so results can be cross-checked
against it on binary outcomes (see tests/test_metrics.py). Unlike sklift, these
functions also accept a continuous `y` (spend).

Key idea. Sort customers by score, best first. After targeting the top n:
    Qini(n)   = Y_t(n) - Y_c(n) * N_t(n) / N_c(n)
    Uplift(n) = (Y_t(n)/N_t(n) - Y_c(n)/N_c(n)) * n
where N_t/N_c count treated/control rows among the top n and Y_t/Y_c sum their
outcomes. "Incremental outcomes from targeting the top n," estimated from the
randomised control group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Shared machinery
# ---------------------------------------------------------------------------
def _as_arrays(y, score, treatment) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, score, t = (np.asarray(a, dtype=np.float64) for a in (y, score, treatment))
    if not (len(y) == len(score) == len(t)):
        raise ValueError("y, score and treatment must have the same length")
    if not np.isin(t, [0, 1]).all():
        raise ValueError("treatment must be 0/1")
    return y, score, t


def _desc_order(score: np.ndarray) -> np.ndarray:
    """Row order from highest to lowest score.

    A stable sort reversed, identical to sklift, so tied scores land in the same order.
    """
    return np.argsort(score, kind="mergesort")[::-1]


def _cumulative(y, score, t, group_ties: bool = True):
    """Running counts after sorting by score.

    Returns (n, n_t, y_t, y_c): rows targeted, treated rows, treated outcome sum,
    control outcome sum. With group_ties=True a curve point is only emitted at the
    end of each block of tied scores (you can't target half of a tie meaningfully).
    """
    order = _desc_order(score)
    y, score, t = y[order], score[order], t[order]
    if group_ties:
        # np.diff(score) != 0 marks positions where the next score differs;
        # np.r_ appends the final row so the curve always reaches 100%.
        idx = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]
    else:
        idx = np.arange(len(score))
    n = idx + 1.0
    n_t = np.cumsum(t)[idx]
    y_t = np.cumsum(y * t)[idx]
    y_c = np.cumsum(y * (1 - t))[idx]
    return n, n_t, y_t, y_c


def _expected_cumsums(y, score, t, counts) -> dict[str, np.ndarray]:
    """Cumulative sums after contacting the top-k rows, for each k in `counts`, with tied scores
    ordered at RANDOM (their expected value).

    Why: rows that share a score have no meaningful order. Taking "the first k" of a tie block in
    file order is biased when the file is sorted (the Criteo file is grouped by treatment and
    outcome). Under a random order, the expected sums for part of a tie block are a straight-line
    interpolation between the block's start and end, which np.interp computes exactly.
    Returns n_t, y_t, y_c, y2_t, y2_c, s (score sum) at each k (floats; fractional inside ties).
    """
    order = _desc_order(score)
    y, score, t = y[order], score[order], t[order]
    ends = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]      # last row of each tie block
    knots = np.r_[0.0, ends + 1.0]                                    # rows contacted at block boundaries
    k = np.asarray(counts, dtype=np.float64)
    parts = {"n_t": t, "y_t": y * t, "y_c": y * (1 - t), "y2_t": y * y * t, "y2_c": y * y * (1 - t), "s": score}
    return {name: np.interp(k, knots, np.r_[0.0, np.cumsum(v)[ends]]) for name, v in parts.items()}


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, with 0 where b == 0 (same convention as sklift)."""
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b != 0)


def _start_at_origin(x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prepend the point (0, 0) so every curve starts at the origin."""
    return np.r_[0.0, x], np.r_[0.0, v]


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------
def qini_curve(y, score, treatment) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve points (x = number targeted, v = incremental outcomes)."""
    y, score, t = _as_arrays(y, score, treatment)
    n, n_t, y_t, y_c = _cumulative(y, score, t)
    v = y_t - y_c * _safe_div(n_t, n - n_t)
    return _start_at_origin(n, v)


def uplift_curve(y, score, treatment) -> tuple[np.ndarray, np.ndarray]:
    """Uplift curve points (x = number targeted, v = uplift rate difference * x)."""
    y, score, t = _as_arrays(y, score, treatment)
    n, n_t, y_t, y_c = _cumulative(y, score, t)
    v = (_safe_div(y_t, n_t) - _safe_div(y_c, n - n_t)) * n
    return _start_at_origin(n, v)


def _oracle_score(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Ordering of a model that knows the answers: treated responders first, control responders last."""
    return y * t - y * (1 - t)


def perfect_qini_curve(y, treatment) -> tuple[np.ndarray, np.ndarray]:
    """Best possible Qini curve (sklift's negative_effect=True definition)."""
    y, _, t = _as_arrays(y, np.zeros(len(y)), treatment)
    return qini_curve(y, _oracle_score(y, t), t)


def perfect_uplift_curve(y, treatment) -> tuple[np.ndarray, np.ndarray]:
    """Best possible uplift curve.

    Binary y: sklift's construction. Continuous y (spend): the Qini oracle ordering
    (an approximation; sklift has no continuous version).
    """
    y, _, t = _as_arrays(y, np.zeros(len(y)), treatment)
    if np.isin(y, [0, 1]).all():
        control_responders = np.sum((y == 1) & (t == 0))
        treated_nonresponders = np.sum((y == 0) & (t == 1))
        summand = y if control_responders > treated_nonresponders else t
        perfect = 2 * (y == t) + summand
    else:
        perfect = _oracle_score(y, t)
    return uplift_curve(y, perfect, t)


def random_curve(x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Random targeting = straight line from (0, 0) to the curve's end point."""
    return np.array([0.0, x[-1]]), np.array([0.0, v[-1]])


def _area_above_random(x: np.ndarray, v: np.ndarray) -> float:
    """Area under the curve minus area of the random-targeting triangle.

    np.trapezoid integrates by joining the points with straight lines.
    """
    return float(np.trapezoid(v, x) - 0.5 * x[-1] * v[-1])


# ---------------------------------------------------------------------------
# Scalar metrics
# ---------------------------------------------------------------------------
def qini_coef(y, score, treatment) -> float:
    """Normalised Qini coefficient: (model area - random) / (perfect area - random).

    0 = no better than random, 1 = perfect, negative = worse than random.
    Equals sklift.metrics.qini_auc_score(..., negative_effect=True) on binary y.
    """
    model = _area_above_random(*qini_curve(y, score, treatment))
    perfect = _area_above_random(*perfect_qini_curve(y, treatment))
    return model / perfect if perfect != 0 else float("nan")


def auuc(y, score, treatment) -> float:
    """Normalised area under the uplift curve (same scaling idea as qini_coef).

    Equals sklift.metrics.uplift_auc_score on binary y.
    """
    model = _area_above_random(*uplift_curve(y, score, treatment))
    perfect = _area_above_random(*perfect_uplift_curve(y, treatment))
    return model / perfect if perfect != 0 else float("nan")


def uplift_at_k(y, score, treatment, k: float = 0.3) -> float:
    """Treated rate minus control rate among the top k fraction (sklift strategy='overall').

    Tied scores at the cut-off are taken at their expected value under a random order (identical to
    sklift when there are no ties). Returns NaN if the top k has < 1 treated or control row.
    """
    y, score, t = _as_arrays(y, score, treatment)
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    n = int(len(y) * k)
    c = _expected_cumsums(y, score, t, [n])
    nt, nc = c["n_t"][0], n - c["n_t"][0]
    if nt < 1 or nc < 1:
        return float("nan")
    return float(c["y_t"][0] / nt - c["y_c"][0] / nc)


def overall_ate(y, treatment) -> float:
    """Treated mean minus control mean over all rows: what random targeting achieves per person."""
    y, _, t = _as_arrays(y, np.zeros(len(y)), treatment)
    return float(y[t == 1].mean() - y[t == 0].mean())


def uplift_by_decile(y, score, treatment, n_bins: int = 10) -> pd.DataFrame:
    """Observed uplift in each score decile (decile 1 = highest scores).

    A good uplift model shows uplift falling from decile 1 to decile 10.
    """
    y, score, t = _as_arrays(y, score, treatment)
    n = len(y)
    # Bin b holds ranks r with r * n_bins // n == b (near-equal bins); its edges are ceil(b * n / n_bins).
    edges = -(-np.arange(n_bins + 1) * n // n_bins)
    c = _expected_cumsums(y, score, t, edges)          # ties split across a bin edge: expected value
    d = {k: np.diff(v) for k, v in c.items()}
    size = np.diff(edges).astype(float)
    rows = []
    for b in range(n_bins):
        nt, nc = d["n_t"][b], size[b] - d["n_t"][b]
        rate_t = d["y_t"][b] / nt if nt > 0 else np.nan
        rate_c = d["y_c"][b] / nc if nc > 0 else np.nan
        # Sample variance from sums: (sum y^2 - n * mean^2) / (n - 1); SE of a difference of two means.
        var_t = (d["y2_t"][b] - nt * rate_t ** 2) / (nt - 1) if nt > 1 else np.nan
        var_c = (d["y2_c"][b] - nc * rate_c ** 2) / (nc - 1) if nc > 1 else np.nan
        se = np.sqrt(max(var_t, 0) / nt + max(var_c, 0) / nc) if nt > 1 and nc > 1 else np.nan
        diff = rate_t - rate_c
        rows.append({"decile": b + 1, "n": int(size[b]), "n_treated": nt, "n_control": nc,
                     "treated_mean": rate_t, "control_mean": rate_c, "observed_uplift": diff,
                     "ci95_low": diff - 1.96 * se, "ci95_high": diff + 1.96 * se, "mean_score": d["s"][b] / size[b]})
    return pd.DataFrame(rows)


def qini_on_grid(y, score, treatment, grid_pct: np.ndarray) -> np.ndarray:
    """Qini curve values at fixed '% of customers targeted' points (straight-line interpolation).

    Needed to put curves from different bootstrap samples on the same x positions.
    """
    x, v = qini_curve(y, score, treatment)
    return np.interp(np.asarray(grid_pct) / 100 * x[-1], x, v)


def bootstrap_qini_bands(y, treatment, scores: dict[str, np.ndarray], n_boot: int = 200, seed: int = 42,
                         grid_pct: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap 95% bands for Qini curves and coefficients, all models on the SAME resamples.

    Each round draws len(y) rows with replacement, then recomputes every model's curve
    and Qini coefficient on those rows. Percentiles 2.5 and 97.5 across rounds give
    the band. This measures test-set sampling noise only (models are not refitted).

    Returns (bands, coefs):
      bands: model, pct, qini (curve on the full test set), band_low, band_high
      coefs: boot, model, qini_coef (one row per resample per model)
    """
    y, _, t = _as_arrays(y, np.zeros(len(y)), treatment)
    grid = np.linspace(0, 100, 101) if grid_pct is None else np.asarray(grid_pct)
    rng = np.random.default_rng(seed)
    curves = {m: np.empty((n_boot, len(grid))) for m in scores}
    coef_rows = []
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))   # row positions sampled with replacement
        y_b, t_b = y[i], t[i]
        # The perfect curve depends only on (y, t), so compute it once per resample (saves a sort per model).
        perfect = _area_above_random(*perfect_qini_curve(y_b, t_b))
        for m, s in scores.items():
            x, v = qini_curve(y_b, np.asarray(s)[i], t_b)
            curves[m][b] = np.interp(grid / 100 * x[-1], x, v)
            coef_rows.append({"boot": b, "model": m, "qini_coef": _area_above_random(x, v) / perfect})
    band_rows = []
    for m, s in scores.items():
        point = qini_on_grid(y, s, t, grid)
        lo, hi = np.percentile(curves[m], [2.5, 97.5], axis=0)
        band_rows += [{"model": m, "pct": g, "qini": p, "band_low": a, "band_high": c}
                      for g, p, a, c in zip(grid, point, lo, hi)]
    return pd.DataFrame(band_rows), pd.DataFrame(coef_rows)


def corrected_resampled_ci(diffs, n_train: int, n_test: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and (1 - alpha) CI of a difference measured on k repeated random splits.

    The k splits share most of their rows, so the k numbers are NOT independent and a
    plain t-interval would be too narrow. Nadeau & Bengio (2003) inflate the variance:
        var_corrected = s^2 * (1/k + n_test/n_train)
    and use a t distribution with k-1 degrees of freedom.
    Returns (mean, low, high); low/high are NaN when k < 2.
    """
    from scipy import stats
    d = np.asarray(diffs, dtype=np.float64)
    k = len(d)
    mean = float(d.mean())
    if k < 2:
        return mean, float("nan"), float("nan")
    se = np.sqrt(d.var(ddof=1) * (1 / k + n_test / n_train))
    half = stats.t.ppf(1 - alpha / 2, df=k - 1) * se
    return mean, mean - half, mean + half


def corrected_resampled_p(diffs, n_train: int, n_test: int) -> float:
    """Two-sided p-value of the same corrected resampled t-test as corrected_resampled_ci.

    t = mean / se_corrected with k-1 df, so p < 0.05 exactly when the 95% CI excludes 0.
    NaN when k < 2; 0 when every difference is identical and non-zero (se = 0).
    """
    from scipy import stats
    d = np.asarray(diffs, dtype=np.float64)
    k = len(d)
    if k < 2:
        return float("nan")
    se = np.sqrt(d.var(ddof=1) * (1 / k + n_test / n_train))
    if se == 0:
        return 0.0 if d.mean() != 0 else 1.0
    return float(2 * stats.t.sf(abs(d.mean() / se), df=k - 1))


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down), same order as the input.

    Sort the m p-values ascending: p(1) <= ... <= p(m). Adjusted p(i) =
    max over j <= i of min(1, (m - j + 1) * p(j)). Reject where adjusted p < alpha.
    This controls the family-wise error rate under any dependence between the tests.
    NaN inputs stay NaN and do not count towards m.
    """
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok], kind="mergesort")]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


# ---------------------------------------------------------------------------
# Profit
# ---------------------------------------------------------------------------
def incremental_at_counts(y, score, treatment, counts: np.ndarray) -> np.ndarray:
    """Estimated incremental outcome from contacting the top `k` rows, for each k in `counts`.

    incremental(k) = (treated mean - control mean among the top k) * k.
    Tied scores at the cut-off count at their expected value under a random order.
    NaN where the top k has < 1 treated or < 1 control row.
    """
    y, score, t = _as_arrays(y, score, treatment)
    k = np.asarray(counts, dtype=np.float64)
    c = _expected_cumsums(y, score, t, k)
    nt, nc = c["n_t"], k - c["n_t"]
    with np.errstate(invalid="ignore", divide="ignore"):   # silence 0/0 warnings; we mask below
        inc = (c["y_t"] / nt - c["y_c"] / nc) * k
    inc[(nt < 1) | (nc < 1)] = np.nan
    return inc


def profit_curve(y, treatment, scores: dict[str, np.ndarray], budgets_pct: np.ndarray,
                 value: float, cost: float) -> pd.DataFrame:
    """Profit for each strategy at each budget (% of customers contacted).

    profit = incremental outcome * value - contacts * cost
    "Random" uses the expected value of random targeting: overall ATE * contacts.
    At 100% budget every strategy contacts everyone, so all profits coincide.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    n_total = len(y_arr)
    counts = np.maximum(1, np.round(np.asarray(budgets_pct) / 100 * n_total).astype(int))
    curves = {"Random": overall_ate(y_arr, treatment) * counts}
    for name, s in scores.items():
        curves[name] = incremental_at_counts(y_arr, s, treatment, counts)
    rows = []
    for name, inc in curves.items():
        for b, k, v in zip(budgets_pct, counts, inc):
            rows.append({"strategy": name, "budget_pct": float(b), "contacts": int(k),
                         "incremental_outcome": float(v),
                         "profit": float(v * value - k * cost)})
    return pd.DataFrame(rows)
