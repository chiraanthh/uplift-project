"""API engine: validation spec, sample pool, /meta, and the columnar score response.

All scoring goes through api.scoring.Ensemble (shared with the Streamlit persona pages).
Nothing here trains or tunes anything.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from src import config
from src.data import load_dataset
from src.explain import PERSONA_FEATURES, PERSONAS, SUGGESTION
from src.split import load_test_indices, load_train_val
from src.utils import get_logger
from api.calibration import SUMMARY as CALIBRATION_SUMMARY
from api.scoring import ACTION, CATEGORY_LABELS, KEY, OUTCOME, SEEDS, Ensemble, get_ensemble
from api.validation import TEMPLATE_COLUMNS, Spec

SAMPLE_SEED = config.SEED
T = config.TABLES_DIR
LOG = get_logger("api")
MAX_ROWS = 50_000
MAX_CSV_BYTES = 10_000_000
REASONS_TOP = 500           # /score explains only the best-ranked customers; the rest via POST /reasons
MAX_REASONS = 500
DECIMALS = 8                # probabilities rounded in responses (models agree with saved scores to ~1e-8 anyway)
SAMPLE_LABEL = "Demo customers from the experiment; scores slightly optimistic."

FEATURE_INFO = {
    "recency": ("integer", "Months since last purchase", "months", "Whole months since the customer last bought."),
    "history": ("number", "Spend in the past year", "US$",
                "Amount spent in the past year, in US dollars as in the training data (not rupees)."),
    "mens": ("binary", "Bought men's items in the past year", None, "1 = yes, 0 = no."),
    "womens": ("binary", "Bought women's items in the past year", None, "1 = yes, 0 = no."),
    "newbie": ("binary", "New customer in the past year", None, "1 = yes, 0 = no."),
    "zip_code": ("category", "Area", None, "Where the customer lives."),
    "channel": ("category", "Purchase channel", None, "How the customer bought in the past year."),
}


def _round(a) -> list[float]:
    return np.round(np.asarray(a, dtype=np.float64), DECIMALS).tolist()


def load_measured_table() -> dict:
    """Held-out mean test profit per split, by cost, at the simulation's value per visit (cost_curve_by_seed)."""
    cc = pd.read_csv(T / "cost_curve_by_seed.csv").query("dataset == @KEY and rank_outcome == @OUTCOME")
    g = cc.assign(ahead=cc.uplift_best > cc[["blanket", "naive_best"]].max(axis=1)).groupby("cost_per_contact_inr")
    m = g[["blanket", "naive_best", "uplift_best"]].mean()
    sim = json.loads((T / "sim_assumptions.json").read_text())["values"][KEY]
    prof = pd.read_csv(T / "profit_summary.csv").query("dataset == @KEY and rank_outcome == @OUTCOME")
    return {"value_per_visit_inr": float(sim["inr"]), "n_rows": float(prof.n_rows_mean.iloc[0]),
            "n_seeds": int(cc.seed.nunique()), "costs": [float(c) for c in m.index],
            "send_to_all": m.blanket.tolist(), "naive": m.naive_best.tolist(), "uplift": m.uplift_best.tolist(),
            "naive_budget_median": g.naive_budget.median().tolist(),
            "uplift_budget_median": g.uplift_budget.median().tolist(),
            "uplift_ahead_splits": [int(x) for x in g.ahead.sum()]}


class Engine:
    def __init__(self, ensemble: Ensemble | None = None) -> None:
        self.ens = ensemble or get_ensemble()
        self.df = load_dataset(KEY)
        train_rows = np.unique(np.concatenate([load_train_val(KEY, s)[0] for s in SEEDS]))
        tr = self.df.iloc[train_rows]
        cats = self.ens.categories
        self.spec = Spec(categories={c: cats[c] for c in ("zip_code", "channel")},
                         train_min={c: float(tr[c].min()) for c in ("recency", "history")},
                         train_max={c: float(tr[c].max()) for c in ("recency", "history")},
                         seen_mens_womens={(int(a), int(b)) for a, b in
                                           tr[["mens", "womens"]].drop_duplicates().itertuples(index=False)})
        self.sample_pool = self._sample_pool()
        self.reference = self._reference()
        self.measured_table = load_measured_table()
        LOG.info("API engine ready: %d seed models, %d sample rows", len(SEEDS), len(self.sample_pool))

    # convenience for tests / scripts
    @property
    def slearners(self):
        return self.ens.slearners

    @property
    def naives(self):
        return self.ens.naives

    # -- scoring ---------------------------------------------------------------------
    def score(self, rows: list[dict], reasons_top: int = REASONS_TOP) -> dict:
        """Columnar scores for validated rows; reasons only for the `reasons_top` best-ranked customers."""
        ids = [r["id"] for r in rows]
        if not rows:
            return {"n_rows": 0, "ids": [], "features": {c: [] for c in PERSONA_FEATURES}, "uplift_raw": [],
                    "uplift_calibrated": [], "uplift_std": [], "baseline": [], "naive_score": [], "persona": [],
                    "out_of_range": {}, "reasons": {}, "reasons_limit": reasons_top}
        df = self.ens.frame(rows)
        s = self.ens.score_arrays(df)
        top = np.argsort(-s["uplift_raw"], kind="stable")[:reasons_top]
        reasons = self.ens.reasons(df.iloc[top].reset_index(drop=True))
        return {
            "n_rows": len(rows),
            "ids": ids,
            "features": {c: [r[c] for r in rows] for c in PERSONA_FEATURES},
            "uplift_raw": _round(s["uplift_raw"]),
            "uplift_calibrated": _round(s["uplift_calibrated"]),
            "uplift_std": _round(s["uplift_std"]),
            "baseline": _round(s["baseline"]),
            "naive_score": _round(s["naive_score"]),
            "persona": s["persona"],
            "out_of_range": {r["id"]: r["out_of_range"] for r in rows if r.get("out_of_range")},
            "reasons": {ids[i]: rs for i, rs in zip(top, reasons)},
            "reasons_limit": reasons_top,
        }

    def reasons_for(self, rows: list[dict]) -> dict[str, list[dict]]:
        if not rows:
            return {}
        return {r["id"]: rs for r, rs in zip(rows, self.ens.reasons(self.ens.frame(rows)))}

    # -- sample + reference ---------------------------------------------------------
    def _sample_pool(self) -> list[dict]:
        """Seed-42 test rows in a fixed shuffled order, outcome/treatment columns dropped."""
        te = load_test_indices(KEY, SAMPLE_SEED)
        order = np.random.default_rng(SAMPLE_SEED).permutation(len(te))
        raw = self.df.iloc[te[order]]
        return [{"id": f"C{int(row_no):05d}", "recency": int(r.recency), "history": round(float(r.history), 2),
                 "mens": int(r.mens), "womens": int(r.womens), "newbie": int(r.newbie),
                 "zip_code": str(r.zip_code), "channel": str(r.channel)}
                for row_no, r in zip(te[order], raw.itertuples(index=False))]

    def _reference(self) -> dict:
        """Ensemble scores on the seed-42 test rows: gauge range (calibrated), persona shares, reason fidelity."""
        te = load_test_indices(KEY, SAMPLE_SEED)
        df = self.ens.frame(self.df.iloc[te][PERSONA_FEATURES])
        U, _, _ = self.ens.per_seed(df)
        s = self.ens.score_arrays(df)
        sur = self.ens.bundle["surrogate"].predict(self.ens.sur_encoder.transform(df))
        labels = pd.Series(s["persona"])
        keys = ["p1", "p5", "p25", "p50", "p75", "p95", "p99"]
        qs = [1, 5, 25, 50, 75, 95, 99]
        return {"n_rows": int(len(df)),
                "uplift_pp_percentiles": dict(zip(keys, (np.percentile(s["uplift_calibrated"], qs) * 100).tolist())),
                "uplift_raw_pp_percentiles": dict(zip(keys, (np.percentile(s["uplift_raw"], qs) * 100).tolist())),
                "uplift_std_pp_mean": float(s["uplift_std"].mean() * 100),
                "surrogate_r2_vs_seed42_model": float(r2_score(U[SEEDS.index(self.ens.bundle["seed"])], sur)),
                "surrogate_r2_vs_30_model_mean": float(r2_score(s["uplift_raw"], sur)),
                "surrogate_spearman_vs_30_model_mean": float(spearmanr(s["uplift_raw"], sur).statistic),
                "persona_shares": {p: float((labels == p).mean()) for p in PERSONAS}}

    # -- /meta ------------------------------------------------------------------------
    def meta(self) -> dict:
        sims = json.loads((T / "sim_assumptions.json").read_text())
        sim = sims["values"][KEY]
        thr = self.ens.thresholds
        defaults = self.sample_pool[0]
        features = []
        for c in PERSONA_FEATURES:
            typ, label, unit, desc = FEATURE_INFO[c]
            f = {"name": c, "type": typ, "label": label, "unit": unit, "description": desc, "allowed": None,
                 "allowed_labels": None, "train_min": None, "train_max": None, "example": defaults[c]}
            if typ == "category":
                f["allowed"] = self.ens.categories[c]
                f["allowed_labels"] = [CATEGORY_LABELS.get(a, a) for a in f["allowed"]]
            elif typ == "binary":
                f["allowed"], f["train_min"], f["train_max"] = ["0", "1"], 0.0, 1.0
            else:
                f["train_min"], f["train_max"] = self.spec.train_min[c], self.spec.train_max[c]
            features.append(f)
        up = thr["uplift_median_nonneg"] * 100
        bm = thr["baseline_median"]
        rules = {"Sleeping dog": "Calibrated uplift below 0",
                 "Persuadable": f"Calibrated uplift ≥ {up:.2f} pp and baseline below {bm:.1%}",
                 "Persuadable (high base)": f"Calibrated uplift ≥ {up:.2f} pp and baseline ≥ {bm:.1%}",
                 "Sure thing": f"Calibrated uplift 0 to {up:.2f} pp and baseline ≥ {bm:.1%}",
                 "Lost cause": f"Calibrated uplift 0 to {up:.2f} pp and baseline below {bm:.1%}"}
        r = self.reference
        cal = json.loads(CALIBRATION_SUMMARY.read_text())
        return {
            "dataset": {"key": KEY, "label": config.DATASETS[KEY]["label"], "outcome": OUTCOME,
                        "n_customers": int(len(self.df)),
                        "source": "Kevin Hillstrom MineThatData e-mail experiment, 2008 (US)"},
            "features": features,
            "id_column": "id",
            "template_columns": TEMPLATE_COLUMNS,
            "defaults": {"value_per_visit_inr": sim["inr"], "value_per_visit_source": sim["source"],
                         "value_per_visit_usd": sim["usd"], "fx_inr_per_usd": sims["fx_inr_per_usd"],
                         "cost_per_email_inr": sim["cost_per_contact_inr"],
                         "cost_min_inr": min(sim["cost_grid"]), "cost_max_inr": max(sim["cost_grid"]),
                         "budget_pct": 20.0},
            "personas": {"thresholds": {"uplift_median_nonneg": thr["uplift_median_nonneg"], "baseline_median": bm},
                         "definitions": [{"name": p, "action": ACTION[p], "meaning": SUGGESTION[p], "rule": rules[p]}
                                         for p in PERSONAS],
                         "shares_reference": r["persona_shares"],
                         "shares_reference_note": f"Shares on the {r['n_rows']:,} seed-42 test customers with the "
                                                  "calibrated 30-model mean (thresholds from persona_thresholds.json)."},
            "model": {"uplift_model": config.MODEL_LABELS["slearner"], "naive_model": config.MODEL_LABELS["naive"],
                      "seeds": SEEDS, "n_seeds": len(SEEDS),
                      "reasons_model": f"LightGBM surrogate of the seed-{self.ens.bundle['seed']} S-learner",
                      "reasons_top": REASONS_TOP,
                      **{k: r[k] for k in ("surrogate_r2_vs_seed42_model", "surrogate_r2_vs_30_model_mean",
                                           "surrogate_spearman_vs_30_model_mean", "uplift_std_pp_mean",
                                           "uplift_pp_percentiles", "uplift_raw_pp_percentiles")},
                      "reference_rows": r["n_rows"]},
            "calibration": {k: cal[k] for k in ("slope", "intercept", "per_seed_slope_p10", "per_seed_slope_p90",
                                                "mean_predicted", "mean_measured", "top_decile_predicted",
                                                "top_decile_measured", "bottom_decile_predicted",
                                                "bottom_decile_measured", "verdict", "note", "n_seeds", "n_bins")},
            "measured_table": self.measured_table,
            "verdicts": self._verdicts(),
            "evidence": self._evidence(sim),
            "limits": {"max_rows": MAX_ROWS, "max_csv_mb": MAX_CSV_BYTES / 1e6, "sample_max": len(self.sample_pool),
                       "max_reasons": MAX_REASONS},
            "sample_label": SAMPLE_LABEL,
            "disclaimers": [
                "Model estimates, not measured results. ₹ values are assumptions.",
                "Trained on the Hillstrom e-mail experiment (US, 2008): valid only for customers similar to those.",
                f"Past-year spend (history) is in US$ as in the training data; the ₹ value per visit is "
                f"${sim['usd']:.2f} × ₹{sims['fx_inr_per_usd']:.0f}/$.",
                f"Expected visits use calibrated uplift: the model's score mapped to the uplift measured on held-out "
                f"test rows ({cal['n_seeds']} splits). The map was learned on single-seed scores and is applied to "
                "the 30-model mean.",
                "The naive ranking is compared only with measured held-out results, never valued with this model.",
                f"Reasons explain the seed-{self.ens.bundle['seed']} model (surrogate R² "
                f"{r['surrogate_r2_vs_seed42_model']:.3f}); they approximate the 30-model mean "
                f"(R² {r['surrogate_r2_vs_30_model_mean']:.3f}).",
                "Spread = standard deviation of the raw uplift across the 30 seed models (trained on overlapping "
                "splits); it shows model disagreement, not a confidence interval.",
                "Sample customers come from the seed-42 test set; most of the other 29 models saw them in training, "
                "so their scores are slightly optimistic.",
            ],
            "footer": "Model estimates. ₹ values are assumptions. Trained on Hillstrom (US) e-mail experiment.",
            "excluded": "Criteo is not offered here: its 12 features are anonymised (f0–f11), so no one can fill in "
                        "a customer form or read the reasons. It stays in the evidence app.",
            "links": {"evidence": "http://localhost:8501/story", "evidence_home": "http://localhost:8501/"},
        }

    def _verdicts(self) -> list[dict]:
        vs = pd.read_csv(T / "vs_naive_30seed.csv")
        vs = vs[vs.dataset == KEY]
        return [{"outcome": r.outcome, "model": r.model, "model_label": config.MODEL_LABELS[r.model],
                 "n_seeds": int(r.n_seeds), "wins": int(r.wins), "mean_diff": float(r.mean_diff),
                 "ci95_low": float(r.ci95_low), "ci95_high": float(r.ci95_high), "p_raw": float(r.p_raw),
                 "p_holm": None if pd.isna(r.p_holm) else float(r.p_holm), "tier": r.tier, "verdict": r.verdict,
                 "confirmatory": r.outcome == "visit"} for r in vs.itertuples()]

    def _evidence(self, sim: dict) -> dict:
        xo = pd.read_csv(T / "cost_crossover.csv").query("dataset == @KEY and rank_outcome == @OUTCOME").iloc[0]
        het = pd.read_csv(T / "segment_heterogeneity.csv").query("dataset == @KEY and outcome == @OUTCOME")
        seg = pd.read_csv(T / "segment_uplift.csv").query("dataset == @KEY and outcome == @OUTCOME")
        bvb = pd.read_csv(T / "blanket_vs_best.csv").query("dataset == @KEY and rank_outcome == @OUTCOME")
        s = bvb[bvb.strategy == "slearner"].iloc[0]
        value = sim["inr"]
        return {
            "crossover": {"cost_from_inr": float(xo.crossover_cost_mean_curve), "cost_to_inr": float(xo.ahead_window_end),
                          "ratio_from": float(xo.crossover_cost_mean_curve) / value,
                          "ratio_to": float(xo.ahead_window_end) / value, "value_per_visit_inr": value,
                          "peak_advantage_inr": float(xo.peak_advantage_mean), "peak_cost_inr": float(xo.peak_advantage_cost),
                          "splits_ahead_at_peak": int(xo.splits_ahead_at_peak), "n_seeds": int(xo.n_seeds),
                          "meaning": "Cost-per-e-mail range in which the best uplift plan (model and budget chosen on "
                                     "validation) beat both sending to everyone and the naive plan on held-out test "
                                     "rows, mean over splits. It depends only on cost ÷ value."},
            "at_default_cost": {"cost_per_email_inr": sim["cost_per_contact_inr"],
                                "slearner_gain_vs_everyone_inr": float(s.gain_vs_everyone_mean),
                                "splits_better_than_everyone": int(s.seeds_better_than_everyone),
                                "n_seeds": int(s.n_seeds), "chosen_budget_median_pct": float(s.val_chosen_budget_median)},
            "segments": [{"variable": h.variable, "p_holm": float(h.p_holm), "differs": bool(h.heterogeneous_holm)}
                         for h in het.itertuples()],
            "segment_uplift": [{"variable": g.variable, "level": str(g.level), "uplift_pp": float(g.uplift * 100),
                                "ci95_low_pp": float(g.ci95_low * 100), "ci95_high_pp": float(g.ci95_high * 100),
                                "n": int(g.n_treated + g.n_control)}
                               for g in seg[seg.variable.isin(["womens", "mens"])].itertuples()],
        }
