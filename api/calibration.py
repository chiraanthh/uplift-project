"""Uplift calibration for the product: does the S-learner's predicted uplift match what was MEASURED?

Run:  python -m api.calibration          (reads saved test predictions; trains nothing; src/ unchanged)

For each of the 30 pre-registered Hillstrom B seeds, on that seed's own TEST rows (never seen by that seed's
model): split customers into predicted-uplift deciles and measure uplift per decile as
treated visit rate - control visit rate (a randomised experiment, so this difference is an unbiased
estimate of the decile's true uplift). The 30 x 10 (mean predicted, measured, n) points are pooled and a
monotone (isotonic, non-decreasing) map predicted -> measured is fitted with weights n.

The product applies the map to the 30-seed MEAN uplift. The map was learned on single-seed predictions on
held-out rows (no clean held-out set exists for the mean of 30 models whose training rows cover nearly all
customers). The two score distributions have almost the same spread, but this is an approximation.

The same test rows also produced the reported evidence; the map is used only to translate model scores
into expected visits in the planner, not to choose or rank models.

Outputs
    reports/tables/uplift_calibration.csv            kind=bin   rows: seed, decile, pred, measured, n, n_treated, n_control
                                                     kind=pooled rows: decile means over seeds
                                                     kind=curve rows: isotonic knots (pred -> calibrated)
    reports/tables/uplift_calibration_summary.json   slope/intercept (weighted least squares), per-seed slopes,
                                                     overall predicted vs measured, verdict
    reports/figures/uplift_calibration_hillstrom_b.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src import config
from src.evaluate import predictions_path

KEY, OUTCOME, MODEL = "hillstrom_b", "visit", "slearner"
N_BINS = 10
TABLE = config.TABLES_DIR / "uplift_calibration.csv"
SUMMARY = config.TABLES_DIR / "uplift_calibration_summary.json"
FIGURE = config.FIGURES_DIR / "uplift_calibration_hillstrom_b.png"


def decile_bins(pred: np.ndarray, y: np.ndarray, t: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    """Equal-count bins by predicted uplift (ties broken by position); measured = treated rate - control rate."""
    order = np.argsort(pred, kind="stable")
    rows = []
    for b, idx in enumerate(np.array_split(order, n_bins)):
        tt = t[idx] == 1
        rows.append({"decile": b + 1, "pred": float(pred[idx].mean()),
                     "measured": float(y[idx][tt].mean() - y[idx][~tt].mean()),
                     "n": int(len(idx)), "n_treated": int(tt.sum()), "n_control": int((~tt).sum())})
    return pd.DataFrame(rows)


def weighted_line(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(slope, intercept) of measured on predicted by weighted least squares. Slope 1, intercept 0 = calibrated."""
    sw = np.sqrt(w)
    A = np.column_stack([x, np.ones_like(x)]) * sw[:, None]
    slope, intercept = np.linalg.lstsq(A, y * sw, rcond=None)[0]
    return float(slope), float(intercept)


def fit_map(bins: pd.DataFrame) -> IsotonicRegression:
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(bins.pred, bins.measured, sample_weight=bins.n)


def apply_map(x, knots_x, knots_y) -> np.ndarray:
    """The saved isotonic map: linear interpolation between knots, clipped at both ends (= IsotonicRegression.predict)."""
    return np.interp(np.asarray(x, dtype=np.float64), knots_x, knots_y)


def load_map(path=TABLE) -> tuple[np.ndarray, np.ndarray]:
    t = pd.read_csv(path)
    c = t[t.kind == "curve"].sort_values("pred")
    return c.pred.to_numpy(np.float64), c.measured.to_numpy(np.float64)


def build() -> dict:
    per = []
    for s in config.EXTENDED_SEEDS:
        p = pd.read_parquet(predictions_path(s, KEY), columns=[f"{MODEL}__{OUTCOME}", "treatment", OUTCOME])
        b = decile_bins(p[f"{MODEL}__{OUTCOME}"].to_numpy(np.float64), p[OUTCOME].to_numpy(np.float64),
                        p.treatment.to_numpy())
        per.append(b.assign(seed=s))
    bins = pd.concat(per, ignore_index=True)
    iso = fit_map(bins)
    knots_x, knots_y = iso.X_thresholds_, iso.y_thresholds_
    pooled = bins.groupby("decile").apply(
        lambda g: pd.Series({"pred": np.average(g.pred, weights=g.n), "measured": np.average(g.measured, weights=g.n),
                             "n": g.n.sum(), "n_treated": g.n_treated.sum(), "n_control": g.n_control.sum()}),
        include_groups=False).reset_index()
    out = pd.concat([bins.assign(kind="bin"), pooled.assign(kind="pooled", seed=np.nan),
                     pd.DataFrame({"kind": "curve", "pred": knots_x, "measured": knots_y})], ignore_index=True)
    out = out[["kind", "seed", "decile", "pred", "measured", "n", "n_treated", "n_control"]]
    out.to_csv(TABLE, index=False)

    slope, intercept = weighted_line(bins.pred.to_numpy(), bins.measured.to_numpy(), bins.n.to_numpy(np.float64))
    seed_lines = [weighted_line(g.pred.to_numpy(), g.measured.to_numpy(), g.n.to_numpy(np.float64))
                  for _, g in bins.groupby("seed")]
    seed_slopes = np.array([s for s, _ in seed_lines])
    pred_all = float(np.average(bins.pred, weights=bins.n))
    meas_all = float(np.average(bins.measured, weights=bins.n))
    top = pooled[pooled.decile == N_BINS].iloc[0]
    bottom = pooled[pooled.decile == 1].iloc[0]
    summary = {
        "dataset": KEY, "outcome": OUTCOME, "model": MODEL, "n_seeds": len(config.EXTENDED_SEEDS), "n_bins": N_BINS,
        "slope": slope, "intercept": intercept,
        "per_seed_slope_median": float(np.median(seed_slopes)),
        "per_seed_slope_p10": float(np.percentile(seed_slopes, 10)),
        "per_seed_slope_p90": float(np.percentile(seed_slopes, 90)),
        "mean_predicted": pred_all, "mean_measured": meas_all,
        "top_decile_predicted": float(top.pred), "top_decile_measured": float(top.measured),
        "bottom_decile_predicted": float(bottom.pred), "bottom_decile_measured": float(bottom.measured),
        "verdict": ("understates" if meas_all > pred_all else "overstates") + " the average uplift by "
                   f"{abs(meas_all - pred_all) * 100:.2f} pp; slope {slope:.2f} "
                   + ("(spread between customers about right)" if 0.8 <= slope <= 1.2 else
                      "(spread between customers too wide)" if slope < 0.8 else "(spread too narrow)"),
        "note": "Map learned on single-seed predictions on each seed's own test rows; applied to the 30-model mean.",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2))
    plot(bins, pooled, knots_x, knots_y, summary)
    return summary


def plot(bins, pooled, kx, ky, s) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.4))
    ax.scatter(bins.pred * 100, bins.measured * 100, s=12, color="#8a9390", alpha=0.45,
               label=f"one decile of one split ({s['n_seeds']} splits × {s['n_bins']})")
    ax.plot(pooled.pred * 100, pooled.measured * 100, "o", color="#d45a1f", ms=8, mec="white",
            label="decile mean over splits")
    ax.plot(kx * 100, ky * 100, color="#007a6c", lw=2, label="isotonic map used by the planner (linear between knots)")
    lim = [min(bins.pred.min(), bins.measured.min()) * 100 - 1, max(bins.pred.max(), bins.measured.max()) * 100 + 1]
    ax.plot(lim, lim, color="black", lw=0.8, label="perfect calibration (measured = predicted)")
    ax.axhline(0, color="black", lw=0.4)
    ax.set(title="Uplift calibration: Hillstrom B / visit, S-learner, held-out test rows\n"
                 f"weighted fit: measured = {s['slope']:.2f} × predicted {s['intercept'] * 100:+.2f} pp; "
                 f"mean predicted {s['mean_predicted'] * 100:.2f} pp vs measured {s['mean_measured'] * 100:.2f} pp",
           xlabel="Predicted uplift in P(visit) (percentage points, mean of the decile)",
           ylabel="Measured uplift: treated − control visit rate (pp)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
