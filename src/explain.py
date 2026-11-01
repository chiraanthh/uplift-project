"""Phase 7 explanations: what drives predicted uplift, and what do the raw data say per segment?

Run:  python -m src.explain        (seed-42 models; trains only small surrogate models)

1. SHAP via an uplift SURROGATE (main: S-learner, Hillstrom B / visit).
   The S-learner's uplift is a difference of two predictions, f(x, 1) - f(x, 0), which no
   explainer handles directly. So we fit one LGBMRegressor that imitates the predicted uplift
   (target = the S-learner's uplift on the train rows, early stopping on validation rows),
   report how well it imitates it on the test rows (surrogate R²), and explain the surrogate
   with SHAP TreeExplainer. A high R² means the explanation is about the real model.
   The same is done for Criteo / visit on 100K-row samples (features f0-f11: no meanings invented).
   If shap is unavailable, sklearn permutation importance on the surrogate is used instead.
2. Native causal-forest feature importance (EconML) on Hillstrom B / visit, for comparison.
3. Data-level segment uplift (no model): treated rate - control rate per segment of channel,
   history_segment, newbie, zip_code, mens, womens and recency bins, with 95% normal-approx CIs,
   plus a per-variable heterogeneity test (Cochran's Q, Holm across variables). This is the
   most robust, readable evidence. It uses ALL rows of each experiment (like the EDA): it is
   descriptive and feeds no modelling decision.
4. Persona support: quadrant thresholds from the seed-42 test-set distributions, saved for the app.

Test rows are used only to measure surrogate fidelity (R²), compute SHAP values for plots and
set the persona thresholds. No model is chosen or tuned on them.

Outputs
    models/explain/<dataset>_visit_surrogate.joblib    surrogate + names (+ thresholds for Hillstrom B)
    reports/tables/shap_importance_<dataset>.csv       mean |SHAP| per (grouped) feature
    reports/tables/shap_drivers_hillstrom_b.csv        mean SHAP per feature level (plain-language drivers)
    reports/tables/cf_importance_hillstrom_b.csv       EconML forest importances
    reports/tables/segment_uplift.csv                  segment uplift with 95% CIs
    reports/tables/segment_heterogeneity.csv           Cochran's Q per variable, raw + Holm p
    reports/tables/persona_thresholds.json
    reports/figures/shap_beeswarm_<dataset>.png, shap_bar_<dataset>.png, cf_importance_hillstrom_b.png,
                    segment_uplift_<dataset>_<outcome>.png
    reports/explain_summary.md
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from src import config
from src import metrics as M
from src.data import load_dataset
from src.models import with_treatment
from src.split import load_test_indices, load_train_val
from src.train import artifact_path, encoder_path
from src.utils import ensure_dirs, get_logger, track_run

EXPLAIN_DIR = config.MODELS_DIR / "explain"
T, F = config.TABLES_DIR, config.FIGURES_DIR
CRITEO_SAMPLE = 100_000
SURROGATE_PARAMS = {"n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 50,
                    "subsample": 0.8, "subsample_freq": 1, "random_state": config.SEED, "deterministic": True,
                    "force_row_wise": True, "verbose": -1, "n_jobs": config.N_JOBS}
SEGMENT_VARS = ["channel", "history_segment", "newbie", "zip_code", "mens", "womens", "recency_bin"]
RECENCY_BINS = [0, 3, 6, 9, 12]                 # months since last purchase: 1-3, 4-6, 7-9, 10-12
RECENCY_LABELS = ["1-3 months", "4-6 months", "7-9 months", "10-12 months"]


# ---------------------------------------------------------------------------
# Readable feature names
# ---------------------------------------------------------------------------
def display_names(encoder) -> tuple[list[str], list[str]]:
    """(column display name, original feature) for every encoded column, in encoder order.

    'zip_code_Surburban' -> ('zip_code = Surburban', 'zip_code'); numeric columns keep their name.
    """
    names, groups = list(encoder.numeric), list(encoder.numeric)
    if encoder.ohe is not None:
        for col, cats in zip(encoder.categorical, encoder.ohe.categories_):
            names += [f"{col} = {c}" for c in cats]
            groups += [col] * len(cats)
    return names, groups


def tex_safe(text: str) -> str:
    """Matplotlib reads '$...$' as maths: '$0 - $100' would lose its dollar signs. Escape them."""
    return str(text).replace("$", r"\$")


def group_values(values: np.ndarray, groups: list[str]) -> pd.DataFrame:
    """Sum per-column SHAP values into one column per original feature (one-hot columns add up exactly)."""
    return pd.DataFrame(values, columns=groups).T.groupby(level=0, sort=False).sum().T


# ---------------------------------------------------------------------------
# Surrogate + SHAP
# ---------------------------------------------------------------------------
def slearner_parts(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(uplift, baseline) from a fitted SLearner: f(x,1) - f(x,0) and f(x,0) = P(outcome | not contacted)."""
    p1 = model.model.predict_proba(with_treatment(X, 1))[:, 1]
    p0 = model.model.predict_proba(with_treatment(X, 0))[:, 1]
    return p1 - p0, p0


def fit_surrogate(X_tr, u_tr, X_va, u_va) -> lgb.LGBMRegressor:
    sur = lgb.LGBMRegressor(**SURROGATE_PARAMS)
    sur.fit(X_tr, u_tr, eval_X=(X_va,), eval_y=(u_va,),
            callbacks=[lgb.early_stopping(50, verbose=False)])
    return sur


def shap_values(sur, X: pd.DataFrame) -> tuple[np.ndarray, float, str]:
    """(values n x p, base value, method). Falls back to permutation importance if shap is missing."""
    try:
        import shap
        ex = shap.TreeExplainer(sur)
        return np.asarray(ex.shap_values(X)), float(np.ravel(ex.expected_value)[0]), "shap"
    except ImportError:
        return np.full(X.shape, np.nan), float("nan"), "permutation"


def permutation_fallback(sur, X, u) -> np.ndarray:
    from sklearn.inspection import permutation_importance
    r = permutation_importance(sur, X, u, n_repeats=5, random_state=config.SEED, n_jobs=1)
    return r.importances_mean


def plot_beeswarm(vals, X, names, title, path, max_display=15) -> None:
    import shap
    plt.figure()
    shap.summary_plot(vals, X.to_numpy(), feature_names=[tex_safe(n) for n in names], max_display=max_display, show=False,
                      plot_size=(10, 6.5), color_bar_label="Feature value (red = high, blue = low)")
    ax = plt.gca()
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("SHAP value: effect on predicted uplift (probability points)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")


def plot_bar(imp: pd.Series, title, xlabel, path, color="#6a4c93", label="mean |SHAP|") -> None:
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(imp) + 1.6))
    ax.barh([tex_safe(i) for i in imp.index], imp.to_numpy(), color=color, label=label)
    ax.set(title=title, xlabel=xlabel, ylabel="Feature")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def driver_table(df_raw: pd.DataFrame, gshap: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Mean grouped SHAP (in percentage points) per level of each feature: the plain-language drivers."""
    rows = []
    for f in features:
        col = df_raw[f]
        if f == "recency":
            lev = pd.cut(col, RECENCY_BINS, labels=RECENCY_LABELS)
        elif f == "history":
            lev = pd.qcut(col, 4, labels=["lowest 25%", "25-50%", "50-75%", "highest 25%"])
        else:
            lev = col.astype(str)
        g = pd.DataFrame({"level": np.asarray(lev).astype(str), "shap": gshap[f].to_numpy()}).groupby("level").shap
        for level, m in g.mean().items():
            rows.append({"feature": f, "level": level, "n": int(g.size()[level]), "mean_shap_pp": m * 100})
    return pd.DataFrame(rows)


def explain_slearner(key: str, logger, n_sample: int | None = None) -> dict:
    """Surrogate + SHAP for the seed-42 S-learner on `visit`. Returns facts for the summary."""
    seed = config.SEED
    df = load_dataset(key)
    tr, va = load_train_val(key, seed)
    te = load_test_indices(key, seed)
    rng = np.random.default_rng(seed)
    if n_sample:                                         # Criteo: seeded row samples keep this fast
        tr = rng.choice(tr, n_sample, replace=False)
        va = rng.choice(va, n_sample // 2, replace=False)
        te = rng.choice(te, n_sample, replace=False)
    enc = joblib.load(encoder_path(seed, key))["encoder"]
    model = joblib.load(artifact_path(seed, key, "visit", "slearner"))["model"]
    X_tr, X_va, X_te = (enc.transform(df.iloc[i]) for i in (tr, va, te))
    u_tr, _ = slearner_parts(model, X_tr)
    u_va, _ = slearner_parts(model, X_va)
    u_te, b_te = slearner_parts(model, X_te)
    with track_run(f"surrogate {key}", logger):
        sur = fit_surrogate(X_tr, u_tr, X_va, u_va)
    r2 = float(r2_score(u_te, sur.predict(X_te)))
    names, groups = display_names(enc)
    with track_run(f"shap {key} ({len(X_te):,} test rows)", logger):
        vals, base, method = shap_values(sur, X_te)
    if method == "shap":
        g = group_values(vals, groups)
        imp = g.abs().mean().sort_values(ascending=False)
        col_imp = pd.Series(np.abs(vals).mean(0), index=names).sort_values(ascending=False)
        plot_beeswarm(vals, X_te, names, f"SHAP on uplift surrogate of the S-learner (seed-42 test rows)\n"
                      f"{config.DATASETS[key]['label']} / visit; surrogate R² = {r2:.3f}",
                      F / f"shap_beeswarm_{key}.png")
    else:
        imp = pd.Series(permutation_fallback(sur, X_te, u_te), index=names).groupby(groups, sort=False).sum()
        imp, col_imp = imp.sort_values(ascending=False), imp
    plot_bar(imp * 100, f"What drives predicted uplift: {config.DATASETS[key]['label']} / visit\n"
             f"S-learner uplift surrogate, R² = {r2:.3f} ({method}; one-hot columns summed per feature)",
             "mean |SHAP| (percentage points of visit probability)" if method == "shap" else "permutation importance",
             F / f"shap_bar_{key}.png")
    pd.DataFrame({"feature": imp.index, "mean_abs_shap_pp": imp.to_numpy() * 100, "method": method,
                  "surrogate_r2_test": r2}).to_csv(T / f"shap_importance_{key}.csv", index=False)
    facts = {"key": key, "r2": r2, "method": method, "importance": imp, "col_importance": col_imp,
             "n_fit": len(tr), "n_test": len(te), "uplift_test": u_te, "baseline_test": b_te}
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"surrogate": sur, "names": names, "groups": groups, "r2_test": r2, "base_value": base,
              "dataset": key, "outcome": "visit", "seed": seed, "source_model": "slearner"}
    if method == "shap" and config.DATASETS[key]["family"] == "hillstrom":
        drivers = driver_table(df.iloc[te].reset_index(drop=True), g, list(imp.index[:6]))
        drivers.to_csv(T / f"shap_drivers_{key}.csv", index=False)
        facts["drivers"] = drivers
    joblib.dump(bundle, EXPLAIN_DIR / f"{key}_visit_surrogate.joblib")
    return facts


# ---------------------------------------------------------------------------
# Causal forest importance
# ---------------------------------------------------------------------------
def cf_importance(key: str = "hillstrom_b") -> pd.Series:
    enc = joblib.load(encoder_path(config.SEED, key))["encoder"]
    est = joblib.load(artifact_path(config.SEED, key, "visit", "cf"))["model"].est
    _, groups = display_names(enc)
    imp = pd.Series(np.asarray(est.feature_importances_), index=groups).groupby(level=0, sort=False).sum()
    imp = imp.sort_values(ascending=False)
    pd.DataFrame({"feature": imp.index, "cf_importance": imp.to_numpy()}).to_csv(
        T / f"cf_importance_{key}.csv", index=False)
    plot_bar(imp, f"Causal forest feature importance (EconML, split-based): {config.DATASETS[key]['label']} / visit\n"
             "share of heterogeneity-driven splits, one-hot columns summed per feature",
             "importance (sums to 1)", F / f"cf_importance_{key}.png", color="#2a9d8f", label="forest importance")
    return imp


# ---------------------------------------------------------------------------
# Segment uplift (no model)
# ---------------------------------------------------------------------------
def segment_uplift(df: pd.DataFrame, var: str, outcome: str) -> pd.DataFrame:
    """Treated mean - control mean of `outcome` per level of `var`, with a 95% normal-approximation CI.

    se = sqrt(var_t / n_t + var_c / n_c) (sample variances; for 0/1 outcomes that is p(1-p)).
    """
    rows = []
    for level, g in df.groupby(var, observed=True, sort=True):
        yt, yc = g.loc[g.treatment == 1, outcome], g.loc[g.treatment == 0, outcome]
        u = yt.mean() - yc.mean()
        se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
        rows.append({"variable": var, "level": str(level), "n_treated": len(yt), "n_control": len(yc),
                     "treated_rate": yt.mean(), "control_rate": yc.mean(), "uplift": u, "se": se,
                     "ci95_low": u - 1.96 * se, "ci95_high": u + 1.96 * se})
    return pd.DataFrame(rows)


def heterogeneity_test(seg: pd.DataFrame) -> tuple[float, int, float]:
    """Cochran's Q: are the segment uplifts of one variable all equal? Returns (Q, df, p).

    Q = sum w_i (u_i - u_bar)^2 with w_i = 1 / se_i^2 and u_bar the w-weighted mean; Q ~ chi2(g - 1) if equal.
    """
    s = seg[seg.se > 0]
    w = 1 / s.se.to_numpy() ** 2
    u = s.uplift.to_numpy()
    q = float(np.sum(w * (u - np.sum(w * u) / w.sum()) ** 2))
    dof = len(s) - 1
    return q, dof, float(stats.chi2.sf(q, dof)) if dof > 0 else float("nan")


def segment_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    segs, het = [], []
    for key in ("hillstrom_a", "hillstrom_b"):
        df = load_dataset(key).copy()
        df["recency_bin"] = pd.cut(df.recency, RECENCY_BINS, labels=RECENCY_LABELS)
        for outcome in ("visit", "conversion"):
            block = []
            for var in SEGMENT_VARS:
                seg = segment_uplift(df, var, outcome)
                segs.append(seg.assign(dataset=key, outcome=outcome))
                q, dof, p = heterogeneity_test(seg)
                block.append({"dataset": key, "outcome": outcome, "variable": var, "cochran_q": q, "df": dof,
                              "p_raw": p})
            adj = M.holm_adjust([b["p_raw"] for b in block])
            for b, p in zip(block, adj):
                b["p_holm"] = p
                b["heterogeneous_holm"] = bool(p < 0.05)
            het += block
    seg = pd.concat(segs, ignore_index=True)
    seg = seg[["dataset", "outcome"] + [c for c in seg.columns if c not in ("dataset", "outcome")]]
    seg.to_csv(T / "segment_uplift.csv", index=False)
    het = pd.DataFrame(het)
    het.to_csv(T / "segment_heterogeneity.csv", index=False)
    return seg, het


def plot_segments(seg: pd.DataFrame, het: pd.DataFrame, key: str, outcome: str, path) -> None:
    s = seg[(seg.dataset == key) & (seg.outcome == outcome)].reset_index(drop=True)
    h = het[(het.dataset == key) & (het.outcome == outcome)].set_index("variable")
    overall = load_dataset(key)
    ate = M.overall_ate(overall[outcome].to_numpy(float), overall.treatment.to_numpy())
    fig, ax = plt.subplots(figsize=(10, 0.34 * len(s) + 2))
    ypos = np.arange(len(s))[::-1]
    colors = plt.cm.tab10(np.array([SEGMENT_VARS.index(v) for v in s.variable]) % 10)
    ax.errorbar(s.uplift * 100, ypos, xerr=[(s.uplift - s.ci95_low) * 100, (s.ci95_high - s.uplift) * 100],
                fmt="none", ecolor="grey", capsize=2, lw=1)
    ax.scatter(s.uplift * 100, ypos, c=colors, zorder=3, s=30)
    ax.axvline(ate * 100, color="black", ls="--", lw=1, label=f"overall uplift {ate * 100:.2f} pp")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(ypos, [tex_safe(f"{v}: {l}") for v, l in zip(s.variable, s.level)], fontsize=8)
    for v in SEGMENT_VARS:                        # legend entry per variable with its heterogeneity p (Holm)
        ax.scatter([], [], color=plt.cm.tab10(SEGMENT_VARS.index(v) % 10),
                   label=f"{v} (heterogeneity p Holm {h.loc[v, 'p_holm']:.3f})")
    ax.set(title=f"Observed uplift per segment with 95% CI (all rows, no model)\n"
                 f"{config.DATASETS[key]['label']}, outcome = {outcome}",
           xlabel=f"Uplift: treated {outcome} rate − control {outcome} rate (percentage points)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Persona labels (used by the app; tested)
# ---------------------------------------------------------------------------
def persona_thresholds(uplift: np.ndarray, baseline: np.ndarray) -> dict:
    """Cut-offs from the test-set distributions.

    uplift_median   = median predicted uplift among customers with uplift >= 0
    baseline_median = median baseline P(visit | no e-mail) over all test customers
    """
    uplift, baseline = np.asarray(uplift), np.asarray(baseline)
    return {"uplift_median_nonneg": float(np.median(uplift[uplift >= 0])),
            "baseline_median": float(np.median(baseline)), "n": int(len(uplift))}


PERSONAS = ["Persuadable", "Persuadable (high base)", "Sure thing", "Lost cause", "Sleeping dog"]


def persona_label(uplift: float, baseline: float, thr: dict) -> str:
    """Quadrant label (every customer gets exactly one):

    Sleeping dog:             uplift < 0 (contact makes a visit LESS likely)
    otherwise, with high uplift = uplift >= uplift_median_nonneg and high base = baseline >= baseline_median:
    Persuadable:              high uplift, low base
    Persuadable (high base):  high uplift, high base
    Sure thing:               low uplift,  high base
    Lost cause:               low uplift,  low base
    """
    if uplift < 0:
        return "Sleeping dog"
    high_u = uplift >= thr["uplift_median_nonneg"]
    high_b = baseline >= thr["baseline_median"]
    if high_u:
        return "Persuadable (high base)" if high_b else "Persuadable"
    return "Sure thing" if high_b else "Lost cause"


SUGGESTION = {"Persuadable": "Target: the e-mail is likely to change this customer's behaviour.",
              "Persuadable (high base)": "Target: strong predicted uplift, although this customer also visits fairly "
                                         "often without the e-mail.",
              "Sleeping dog": "Skip: contacting is predicted to make a visit less likely.",
              "Sure thing": "Skip (or low priority): likely to visit anyway, the e-mail adds little.",
              "Lost cause": "Skip unless contacts are very cheap: low predicted uplift and low baseline."}


def reason_items(row_shap: pd.Series, raw: pd.Series, k: int = 3) -> list[tuple[str, object, float]]:
    """Top-k (feature, customer's value, effect on predicted uplift in percentage points) by |SHAP|."""
    return [(f, raw[f], float(row_shap[f] * 100)) for f in row_shap.abs().sort_values(ascending=False).index[:k]]


def top_reasons(row_shap: pd.Series, raw: pd.Series, k: int = 3) -> list[str]:
    """Top-k plain sentences from one customer's grouped SHAP values (probability -> percentage points)."""
    out = []
    for f in row_shap.abs().sort_values(ascending=False).index[:k]:
        v = row_shap[f] * 100
        out.append(f"{f} = {raw[f]} {'raises' if v > 0 else 'lowers'} predicted uplift by {abs(v):.2f} pp")
    return out


HISTORY_SEGMENTS = [(100, "1) $0 - $100"), (200, "2) $100 - $200"), (350, "3) $200 - $350"),
                    (500, "4) $350 - $500"), (750, "5) $500 - $750"), (1000, "6) $750 - $1,000"),
                    (float("inf"), "7) $1,000 +")]
PERSONA_FEATURES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]


def history_segment_for(history: float) -> str:
    """Hillstrom's history_segment is a binning of history ($ spent last year); derive it, don't ask for it."""
    return next(label for upper, label in HISTORY_SEGMENTS if history < upper)


def load_persona_bundle(key: str = "hillstrom_b") -> dict:
    """Everything the persona page needs: seed-42 S-learner, its encoder, the surrogate and thresholds."""
    b = joblib.load(EXPLAIN_DIR / f"{key}_visit_surrogate.joblib")
    b["model"] = joblib.load(artifact_path(config.SEED, key, "visit", "slearner"))["model"]
    b["encoder"] = joblib.load(encoder_path(config.SEED, key))["encoder"]
    return b


def score_customers(raw: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Uplift, baseline, quadrant label, suggestion and top-3 SHAP reasons for raw Hillstrom rows.

    `raw` needs PERSONA_FEATURES; history_segment is derived from history.
    """
    import shap
    missing = [c for c in PERSONA_FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = raw[PERSONA_FEATURES].copy()
    for c in ("recency", "mens", "womens", "newbie"):
        df[c] = df[c].astype(int)
    df["history"] = df["history"].astype(float)
    df["history_segment"] = df["history"].map(history_segment_for)
    X = bundle["encoder"].transform(df)
    uplift, baseline = slearner_parts(bundle["model"], X)
    g = group_values(np.asarray(shap.TreeExplainer(bundle["surrogate"]).shap_values(X)), bundle["groups"])
    thr = bundle["thresholds"]
    out = df.copy()
    out["uplift_pp"] = uplift * 100
    out["baseline_visit_prob"] = baseline
    out["label"] = [persona_label(u, b, thr) for u, b in zip(uplift, baseline)]
    out["suggestion"] = out["label"].map(SUGGESTION)
    out["reasons"] = [" | ".join(top_reasons(g.iloc[i], df.iloc[i])) for i in range(len(df))]
    out["reason_items"] = [reason_items(g.iloc[i], df.iloc[i]) for i in range(len(df))]
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def write_summary(hb: dict, cr: dict, cf: pd.Series, seg: pd.DataFrame, het: pd.DataFrame, thr: dict) -> str:
    L = ["# Explanations summary (Phase 7)", "",
         "_Generated by `python -m src.explain` (seed-42 models). Data is international (US/EU)._", ""]
    w = L.append
    w("## 1. What drives predicted uplift: Hillstrom B / visit (S-learner)")
    w("")
    w(f"- Surrogate fidelity: an LGBMRegressor imitating the S-learner's uplift reaches **R² = {hb['r2']:.3f}** "
      f"on the {hb['n_test']:,} seed-42 test rows, so the SHAP values below describe "
      + ("the real model well." if hb["r2"] >= 0.8 else "the real model only approximately."))
    imp = hb["importance"] * 100
    w("- Feature ranking (mean |SHAP|, percentage points of visit probability, one-hot columns summed): "
      + ", ".join(f"{f} {v:.2f}" for f, v in imp.items()) + ".")
    if "drivers" in hb:
        w("- Plain-language drivers (mean SHAP per level on the test rows; positive = more uplift than average):")
        d = hb["drivers"]
        for f in imp.index[:4]:
            g = d[d.feature == f].sort_values("mean_shap_pp", ascending=False)
            hi, lo = g.iloc[0], g.iloc[-1]
            w(f"  - **{f}**: highest for {hi.level} ({hi.mean_shap_pp:+.2f} pp, n={hi.n}), "
              f"lowest for {lo.level} ({lo.mean_shap_pp:+.2f} pp, n={lo.n}).")
    shared = [f for f in imp.index if f in cf.index]
    rho = spearmanr(imp[shared], cf[shared]).statistic
    w("")
    w("## 2. Causal forest importance (EconML), same dataset/outcome")
    w("")
    w("- Ranking: " + ", ".join(f"{f} {v:.3f}" for f, v in cf.items()) + ".")
    w(f"- Rank agreement with the S-learner SHAP ranking: Spearman ρ = {rho:.2f} over {len(shared)} features. "
      "The forest's importance counts splits that separate different effects; SHAP measures how much each "
      "feature moves the surrogate's prediction. Agreement on the top features is the useful signal.")
    w("")
    w("## 3. Criteo / visit (S-learner, 100K-row samples)")
    w("")
    w(f"- Surrogate R² on {cr['n_test']:,} sampled test rows: **{cr['r2']:.3f}** (fitted on {cr['n_fit']:,} sampled "
      "train rows).")
    w("- Ranking (mean |SHAP|, pp of visit probability): "
      + ", ".join(f"{f} {v * 100:.3f}" for f, v in cr["importance"].items())
      + ". Features are anonymised (f0–f11), so no meaning is attached to them.")
    w("")
    w("## 4. Segment uplift in the raw data (no model, all rows)")
    w("")
    w("Heterogeneity test per variable: Cochran's Q on the segment uplifts; p-values Holm-adjusted over the "
      f"{len(SEGMENT_VARS)} variables of each dataset/outcome.")
    w("")
    w("| dataset | outcome | variable | Q (df) | p raw | p Holm | differs across segments? |")
    w("|---|---|---|---|---|---|---|")
    for _, r in het.iterrows():
        w(f"| {r.dataset} | {r.outcome} | {r.variable} | {r.cochran_q:.1f} ({r.df}) | {r.p_raw:.4f} | "
          f"{r.p_holm:.4f} | {'yes (Holm)' if r.heterogeneous_holm else 'no detectable difference'} |")
    w("")
    for key in ("hillstrom_a", "hillstrom_b"):
        h = het[(het.dataset == key) & (het.outcome == "visit")]
        s = seg[(seg.dataset == key) & (seg.outcome == "visit")]
        top = s.sort_values("uplift", ascending=False).head(3)
        low = s.sort_values("uplift").head(2)
        label = config.DATASETS[key]["label"]
        if h.heterogeneous_holm.any():
            w(f"- **{label} / visit**: uplift differs across segments of "
              + ", ".join(h[h.heterogeneous_holm].variable) + " (Holm p < 0.05).")
        else:
            w(f"- **{label} / visit**: **no detectable heterogeneity** on any of the {len(SEGMENT_VARS)} variables "
              "after Holm: the e-mail's effect looks roughly the same for every segment we can see. This matches "
              "the Phase 5 result that uplift models do not beat naive here.")
        w("  - Highest segments: " + "; ".join(
            f"{r.variable} {r.level}: {r.uplift * 100:+.1f} pp [{r.ci95_low * 100:+.1f}, {r.ci95_high * 100:+.1f}]"
            for _, r in top.iterrows()))
        w("  - Lowest segments: " + "; ".join(
            f"{r.variable} {r.level}: {r.uplift * 100:+.1f} pp [{r.ci95_low * 100:+.1f}, {r.ci95_high * 100:+.1f}]"
            for _, r in low.iterrows()))
    conv = het[(het.outcome == "conversion") & het.heterogeneous_holm]
    w("- Conversion rows rest on few buyers per segment, so treat them with care. Variables whose conversion "
      "uplift differs after Holm: " + (", ".join(f"{r.dataset} {r.variable} (p Holm {r.p_holm:.3f})"
                                                 for _, r in conv.iterrows()) or "none") + ".")
    w("")
    w("## 5. Persona thresholds (Hillstrom B, seed-42 test set)")
    w("")
    w(f"- Sleeping dog: uplift < 0. Otherwise high uplift = uplift ≥ {thr['uplift_median_nonneg'] * 100:.2f} pp "
      f"(median among customers with uplift ≥ 0) and high base = baseline P(visit | no e-mail) ≥ "
      f"{thr['baseline_median']:.1%} (median of all test customers). Persuadable = high uplift, low base; "
      "Persuadable (high base) = high uplift, high base; Sure thing = low uplift, high base; Lost cause = low "
      "uplift, low base.")
    big = max(thr["shares"].values())
    if big > 0.45:
        w(f"- Note: the largest class holds {big:.0%} (> 45%): uplift and baseline are correlated in this data "
          f"(Spearman ρ = {thr['spearman_uplift_baseline']:+.2f}), so the median splits do not give equal quarters.")
    else:
        w(f"- Uplift vs baseline rank correlation: Spearman ρ = {thr['spearman_uplift_baseline']:+.2f}; "
          "no class exceeds 45%.")
    for lab, share in thr["shares"].items():
        w(f"  - {lab}: {share:.1%} of test customers")
    text = "\n".join(L)
    (config.REPORTS_DIR / "explain_summary.md").write_text(text)
    return text


def main() -> None:
    ensure_dirs()
    logger = get_logger("explain")
    with track_run("explanations", logger):
        hb = explain_slearner("hillstrom_b", logger)
        thr = persona_thresholds(hb["uplift_test"], hb["baseline_test"])
        labels = [persona_label(u, b, thr) for u, b in zip(hb["uplift_test"], hb["baseline_test"])]
        thr["shares"] = {k: float(v) for k, v in
                         pd.Series(labels).value_counts(normalize=True).reindex(PERSONAS, fill_value=0).items()}
        thr["spearman_uplift_baseline"] = float(spearmanr(hb["uplift_test"], hb["baseline_test"]).statistic)
        (T / "persona_thresholds.json").write_text(json.dumps(thr, indent=2))
        bundle_path = EXPLAIN_DIR / "hillstrom_b_visit_surrogate.joblib"
        bundle = joblib.load(bundle_path)
        bundle["thresholds"] = thr
        joblib.dump(bundle, bundle_path)
        cr = explain_slearner("criteo", logger, n_sample=CRITEO_SAMPLE)
        cf = cf_importance("hillstrom_b")
        seg, het = segment_tables()
        for key in ("hillstrom_a", "hillstrom_b"):
            for outcome in ("visit", "conversion"):
                plot_segments(seg, het, key, outcome, F / f"segment_uplift_{key}_{outcome}.png")
        write_summary(hb, cr, cf, seg, het, thr)
    logger.info("Surrogate R²: Hillstrom B %.3f, Criteo %.3f. Wrote reports/explain_summary.md", hb["r2"], cr["r2"])


if __name__ == "__main__":
    main()
