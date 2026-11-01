"""Write reports/phase5_summary.md from the Phase 5 tables. No hand-written conclusions.

Run:  python -m src.report        (src.evaluate also calls it at the end)

Every sentence that says "significantly" or "marginal" comes from `vs_naive.csv`, whose
verdict is decided in exactly one place (src.evaluate.verdict) from the 95% CI and the
Holm-adjusted p-value.
tests/test_phase5.py re-derives each verdict from the CSV and checks this file.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config

T = config.TABLES_DIR
OUT = config.REPORTS_DIR / "phase5_summary.md"


def label(model: str) -> str:
    return config.MODEL_LABELS[model]


def ds_label(key: str) -> str:
    return config.DATASETS[key]["label"]


def comparison_line(r: pd.Series) -> str:
    """One bullet per model-vs-naive comparison. The exact format is checked by the tests."""
    holm = "n/a (not in family)" if pd.isna(r.p_holm) else f"{r.p_holm:.3f}"
    return (f"- {label(r.model)}: mean ΔQini {r.mean_diff:+.4f}, 95% CI [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}], "
            f"wins {r.wins}/{r.n_seeds}, p raw {r.p_raw:.3f}, p Holm {holm} → {r.verdict}")


def overlap_level(rho: float) -> str:
    return "high" if rho >= 0.7 else "moderate" if rho >= 0.3 else "low"


def why_sentence(r: pd.Series) -> str:
    """Link the rank overlap to the result. Wording follows the verdict, never the other way round."""
    level = overlap_level(r.spearman_vs_naive)
    # Only Holm-surviving results count as wins/losses here; "marginal" is treated as no reliable gain.
    better = r.tier == "significant" and r.mean_diff_vs_naive > 0
    worse = r.tier == "significant" and r.mean_diff_vs_naive < 0
    if level == "high" and not better:
        why = ("the naive ranking already orders customers almost like the uplift model, so it inherits most "
               "of the uplift signal and there is little left to gain")
    elif level == "high" and better:
        why = "uplift wins even with similar orderings, so the gain comes from re-ordering within the top of the list"
    elif level == "low" and better:
        why = "the uplift model ranks customers very differently from naive, and that different ranking is what wins"
    elif level == "low" and worse:
        why = ("the uplift model ranks customers very differently from naive, but its ranking is worse: "
               "the naive model's 'likely responders' are also the persuadable ones here")
    elif level == "low":
        why = "the rankings differ a lot, but the difference does not turn into a reliable gain (noise dominates)"
    elif better:
        why = "partly different orderings, and the different part pays off"
    elif worse:
        why = "partly different orderings, and the different part costs Qini"
    else:
        why = "partly different orderings, with no reliable gain either way"
    if r.tier == "marginal":
        order = {"high": "similar orderings", "moderate": "partly different orderings",
                 "low": "very different orderings"}[level]
        direction = "gain" if r.mean_diff_vs_naive > 0 else "loss"
        why = (f"{order}; the {direction} has a consistent direction (raw CI excludes 0, p raw {r.p_raw:.3f}) "
               f"but is not proven after correcting for {r.holm_family_size} models (p Holm {r.p_holm:.3f})")
    return (f"- **{ds_label(r.dataset)} / {r.outcome}**: overlap {level} (Spearman ρ = {r.spearman_vs_naive:.2f}, "
            f"top-10% overlap {r.top10_overlap:.0%}); best uplift model ({label(r.model)}) is {r.verdict}: {why}.")


def extended_section(w) -> None:
    """Pre-registered 30-seed Hillstrom verdicts (reports/preregistration.md), placed before the 5-seed history."""
    path = T / "vs_naive_30seed.csv"
    w("## Pre-registered 30-seed extension (Hillstrom A and B)")
    w("")
    if not path.exists():
        w("_Not run yet: see `reports/preregistration.md`._")
        w("")
        return
    v30 = pd.read_csv(path)
    k = int(v30.n_seeds.max())
    w(f"Registered in `reports/preregistration.md` before seeds 47–71 existed. {k} seeds (42–71), corrected resampled "
      f"t-test with {k - 1} df, Holm across the uplift models of each dataset/outcome, α = 0.05. **Visit is the "
      "confirmatory outcome; conversion and spend are exploratory.** Criteo stays at 5 seeds (section 2). The "
      "5-seed Hillstrom results in section 2 are kept as history.")
    w("")
    for (key, outcome), g in v30.groupby(["dataset", "outcome"], sort=False):
        kind = "confirmatory" if outcome == "visit" else "exploratory"
        w(f"**{ds_label(key)} / {outcome}** ({kind}, {k} seeds)")
        w("")
        for _, r in g.iterrows():
            w(comparison_line(r))
        w("")


def write_summary() -> str:
    master = pd.read_csv(T / "master_results.csv")
    vs = pd.read_csv(T / "vs_naive.csv")
    ov = pd.read_csv(T / "overlap.csv")
    boot = pd.read_csv(T / "bootstrap_qini_s42.csv")
    n_seeds = int(master.n_seeds.max())
    L: list[str] = []
    w = L.append

    w("# Phase 5 summary: repeated-split evaluation of uplift models")
    w("")
    w("_Generated by `src/report.py` from `reports/tables/*.csv`. Do not edit by hand: rerun "
      "`python -m src.evaluate` (or `python -m src.report`)._")
    w("")
    w("## How to read this")
    w("")
    seeds_used = [x for x in sorted(pd.read_csv(T / "seed_results.csv").seed.unique()) if x in config.EVAL_SEEDS]
    w(f"- **{n_seeds} seed{'s' if n_seeds != 1 else ''} ({', '.join(map(str, seeds_used))})**. Each seed is a fresh stratified 60/20/20 split. "
      "Every model is re-tuned on that split's validation rows, retrained on its train rows, and scored once on its "
      "test rows.")
    w("- **Significance.** \"Significantly better/worse than naive\" is used **only** when the 95% CI of the mean "
      "Qini difference (model − naive) excludes 0. The CI is a Nadeau–Bengio corrected resampled t-interval "
      f"(variance × (1/k + n_test/n_train), t with {n_seeds - 1} df). The splits overlap, so a plain t-interval "
      "would be too narrow.")
    w("- **Multiple comparisons (Holm).** Each dataset/outcome compares 3–5 uplift models with naive, so the "
      "chance of at least one false \"win\" is higher than 5%. The p-values are therefore Holm–Bonferroni "
      "adjusted across the uplift models of that dataset/outcome (random is left out of the family). "
      "Three tiers: **significant** = raw CI excludes 0 *and* Holm p < 0.05; **marginal** = raw CI excludes 0 "
      "but Holm p ≥ 0.05; **noise** = raw CI includes 0.")
    w("- **Power.** With 5 seeds the test has 4 degrees of freedom and the corrected variance is about 2.7× a "
      "plain one, so even a model that wins on every seed can miss the Holm threshold. Holm stays valid under "
      "any dependence, but it is conservative when the tests are strongly correlated (the uplift models rank "
      "customers similarly). \"Marginal\" therefore means \"consistent direction, not proven after "
      "correction\", not \"no effect\".")
    w("- **Bootstrap bands.** The seed-42 bands (200 resamples) show test-set sampling noise on one split only. "
      "They are not used for any verdict.")
    w("- **\"Best model\"** is the highest *mean test* Qini. It is picked by looking at test results, so it is "
      "descriptive, not a validated model choice.")
    w("- **Random** is an actual seeded random score. Its mean ± std shows the noise floor.")
    w("")
    extended_section(w)

    # 1. best model per dataset/outcome
    w(f"## 1. Best model per dataset/outcome (mean test Qini, {n_seeds}-seed history)")
    w("")
    w("_For Hillstrom the pre-registered 30-seed verdicts above supersede the verdict column here._")
    w("")
    w("| dataset | outcome | best model | Qini (mean ± std) | naive Qini | random Qini | best vs naive |")
    w("|---|---|---|---|---|---|---|")
    for (key, outcome), g in master.groupby(["dataset", "outcome"], sort=False):
        g = g.set_index("model")
        cand = g.drop(index=["random"])
        best = cand.qini_coef_mean.idxmax()
        if best == "naive":
            rel = "naive is the best model"
        else:
            rel = vs[(vs.dataset == key) & (vs.outcome == outcome) & (vs.model == best)].verdict.iloc[0]
        w(f"| {ds_label(key)} | {outcome} | {label(best)} | {g.loc[best, 'qini_coef']} | "
          f"{g.loc['naive', 'qini_coef']} | {g.loc['random', 'qini_coef']} | {rel} |")
    w("")

    # 2. every comparison vs naive
    w(f"## 2. Does uplift modelling beat the naive response model? ({n_seeds}-seed history, all datasets)")
    w("")
    real = vs[vs.model != "random"]
    up, down = real.mean_diff > 0, real.mean_diff < 0
    sig, marg = real.tier == "significant", real.tier == "marginal"
    w(f"Of {len(real)} model-vs-naive comparisons (random excluded): "
      f"**{int((sig & up).sum())} significantly better** and **{int((sig & down).sum())} significantly worse** "
      f"after Holm; **{int((marg & up).sum())} marginal better** and **{int((marg & down).sum())} marginal worse** "
      f"(raw CI excludes 0, Holm does not); {int((real.tier == 'noise').sum())} noise (raw CI includes 0). "
      f"Before correction, {int(real.significant_raw.sum())} of {len(real)} had a CI excluding 0.")
    w("")
    flagged = real[real.tier != "noise"]
    if len(flagged):
        w("Every comparison whose raw CI excludes 0, with its Holm outcome:")
        w("")
        for _, r in flagged.iterrows():
            w(f"- {ds_label(r.dataset)} / {r.outcome} / {label(r.model)}: wins {r.wins}/{r.n_seeds}, "
              f"p raw {r.p_raw:.3f}, p Holm {r.p_holm:.3f} (family of {r.holm_family_size}) → **{r.tier}**")
        w("")
    for (key, outcome), g in vs.groupby(["dataset", "outcome"], sort=False):
        w(f"**{ds_label(key)} / {outcome}**")
        w("")
        for _, r in g.iterrows():
            w(comparison_line(r))
        w("")

    # 3. why: overlap
    w(f"## 3. Where uplift beats naive, and why (rank overlap; {n_seeds}-seed verdicts)")
    w("")
    v30 = pd.read_csv(T / "vs_naive_30seed.csv") if (T / "vs_naive_30seed.csv").exists() else None
    if v30 is not None:
        w("_The verdicts in this section are the 5-seed history. The last column gives the pre-registered 30-seed tier "
          "for the Hillstrom pairs, which supersedes it._")
        w("")
    w("Spearman ρ compares the naive score with the best uplift model's score, per customer, on the seed-42 test "
      "set. High ρ means both models put the same customers on top. When that happens, the naive model "
      "\"accidentally\" targets the persuadable customers too. Low ρ means the uplift model is picking different "
      "people. Overlap levels: high ρ ≥ 0.7, moderate 0.3–0.7, low < 0.3.")
    w("")
    best_ov = ov[ov.is_best_uplift_model].copy()
    w("| dataset | outcome | best uplift model | Spearman ρ vs naive | top-10% overlap | mean ΔQini [95% CI] | "
      "p raw / p Holm | verdict (5 seeds) | 30-seed tier |")
    w("|---|---|---|---|---|---|---|---|---|")
    for _, r in best_ov.iterrows():
        t30 = "n/a (5 seeds only)"
        if v30 is not None:
            m = v30[(v30.dataset == r.dataset) & (v30.outcome == r.outcome) & (v30.model == r.model)]
            if len(m):
                t30 = f"{m.tier.iloc[0]} (p Holm {m.p_holm.iloc[0]:.3g})"
        w(f"| {ds_label(r.dataset)} | {r.outcome} | {label(r.model)} | {r.spearman_vs_naive:.2f} | "
          f"{r.top10_overlap:.0%} | {r.mean_diff_vs_naive:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | "
          f"{r.p_raw:.3f} / {r.p_holm:.3f} | {r.verdict} | {t30} |")
    w("")
    for _, r in best_ov.iterrows():
        w(why_sentence(r))
    if len(best_ov) >= 3:
        rho = spearmanr(best_ov.spearman_vs_naive, best_ov.mean_diff_vs_naive).statistic
        w("")
        w(f"Across the {len(best_ov)} dataset/outcome pairs, the rank correlation between overlap (ρ) and the "
          f"uplift model's Qini advantage is {rho:+.2f}. That is a descriptive number from only "
          f"{len(best_ov)} points, with no significance claimed. A negative value fits \"the lower the overlap, "
          "the more uplift modelling gains\".")
    w("")

    # 4. honest notes: overlapping bands
    w("## 4. Honest notes: where the bands overlap")
    w("")
    for (key, outcome), g in boot.groupby(["dataset", "outcome"], sort=False):
        g = g.set_index("model")
        nlo, nhi = g.loc["naive", "boot_ci95_low"], g.loc["naive", "boot_ci95_high"]
        over = [label(m) for m in g.index if m not in ("naive", "random")
                and g.loc[m, "boot_ci95_low"] <= nhi and g.loc[m, "boot_ci95_high"] >= nlo]
        rand_over = g.loc["naive", "boot_ci95_low"] <= g.loc["random", "boot_ci95_high"]
        txt = (f"bands overlap with naive's for {', '.join(over)}" if over
               else "no uplift model's band overlaps naive's")
        w(f"- **{ds_label(key)} / {outcome}** (seed 42): naive Qini {g.loc['naive', 'qini_coef']:.4f} "
          f"[{nlo:.4f}, {nhi:.4f}]; {txt}." + (" Naive's own band reaches down to random's." if rand_over else ""))
    buyers = []
    for key in [k for k in config.DATASETS if config.DATASETS[k]["family"] == "hillstrom"]:
        for seed in config.EVAL_SEEDS:
            p = config.PREDICTIONS_DIR / f"s{seed}" / f"{key}.parquet"
            if p.exists():
                buyers += list(pd.read_parquet(p, columns=["treatment", "conversion"])
                               .groupby("treatment").conversion.sum())
    if buyers:
        w(f"- Hillstrom conversion and spend rest on only {min(buyers):.0f}–{max(buyers):.0f} buyers per arm per "
          "test set, so their stds are large. Read their rankings as noise unless the CI says otherwise.")
    w("")

    # 5. model notes
    w("## 5. Model-specific notes")
    w("")
    ct = master[master.model.isin(["ct", "ct_standard"])]
    if len(ct):
        w("**Class transformation: transformed outcome vs standard 50/50 (Hillstrom only)**")
        w("")
        for (key, outcome), g in ct[ct.dataset != "criteo"].groupby(["dataset", "outcome"], sort=False):
            g = g.set_index("model")
            w(f"- {ds_label(key)} / {outcome}: transformed outcome {g.loc['ct', 'qini_coef']} vs standard "
              f"{g.loc['ct_standard', 'qini_coef']}")
        w("- Criteo has a treatment share of about 0.85, where the standard version is biased, so only the "
          "transformed outcome was run there.")
        w("")
    w("**Causal forest**")
    w("")
    if config.CF_SIZE_FILE.exists():
        size = json.loads(config.CF_SIZE_FILE.read_text())
        frac = size["rows"] / size["train_rows_available"]
        w(f"- Criteo forest size: **{size['rows']:,} rows** ({frac:.0%} of the {size['train_rows_available']:,} "
          f"train rows), from the scaling ladder (`cf_scaling.csv`). Settings: {size['params']}."
          + ("" if frac >= 0.999 else " **The forest saw fewer rows than the other Criteo models.**"))
    sc_path = T / "cf_scaling.csv"
    if sc_path.exists():
        sc = pd.read_csv(sc_path)
        for _, r in sc.iterrows():
            extra = "" if pd.isna(r.get("note")) or not r.get("note") else f" ({r.note})"
            if r.status == "ok":
                w(f"  - {int(r.rows):,} rows: {r.seconds:.0f} s, peak {r.peak_gb:.1f} GB, val Qini {r.val_qini:.4f}{extra}")
            else:
                w(f"  - {int(r.rows):,} rows: {r.status}{extra}")
    tun = [pd.read_csv(T / f"tuning_{k}.csv") for k in config.DATASETS if (T / f"tuning_{k}.csv").exists()]
    tun = pd.concat(tun, ignore_index=True) if tun else pd.DataFrame()
    if len(tun) and "model_t" in tun.columns:
        cf = tun[tun.model == "cf"].dropna(subset=["model_t"])
        piv = cf.pivot_table(index=["dataset", "outcome", "seed", "min_samples_leaf"], columns="model_t",
                             values="val_qini")
        if {"constant", "lgbm"} <= set(piv.columns):
            d = (piv["lgbm"] - piv["constant"]).groupby(level=["dataset", "outcome"]).agg(["mean", "min", "max", "size"])
            w("- Propensity model (validation Qini, LGBM minus constant, over all seeds and leaf sizes):")
            for (key, outcome), r in d.iterrows():
                w(f"  - {ds_label(key)} / {outcome}: mean {r['mean']:+.4f} (range {r['min']:+.4f} to "
                  f"{r['max']:+.4f}, {int(r['size'])} pairs)")
            w("  Treatment is randomised, so a constant propensity is correct by design. An LGBM propensity "
              "can only add estimation noise.")
    pred42 = config.PREDICTIONS_DIR / f"s{config.SEED}"
    zero_rows = []
    for key in config.DATASETS:
        p = pred42 / f"{key}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            for outcome in config.DATASETS[key]["outcomes"]:
                col = f"slearner__{outcome}"
                if col in df:
                    zero_rows.append(f"{ds_label(key)}/{outcome} {np.mean(df[col] == 0):.0%}")
    if zero_rows:
        w("")
        w("**S-learner ties.** Share of seed-42 test customers whose predicted uplift is exactly 0, because the "
          "trees never split on `treatment` for them: " + "; ".join(zero_rows) + ".")
    w("")

    # 6. runtime and memory
    runs_path = config.RUNS_CSV
    if runs_path.exists():
        runs = pd.read_csv(runs_path)
        tr = runs[runs.stage == "train"]
        w("## 6. Runtime and memory (`logs/runs.csv`)")
        w("")
        w("| dataset | model | runs | total time (min) | max peak RAM (GB) |")
        w("|---|---|---|---|---|")
        for (key, m), g in tr.groupby(["dataset", "model"], sort=False):
            w(f"| {key} | {label(m)} | {len(g)} | {g.seconds.sum() / 60:.1f} | {g.peak_gb.max():.2f} |")
        w("")
        w(f"Total logged compute: {runs.seconds.sum() / 3600:.2f} h. Highest peak RAM: {runs.peak_gb.max():.2f} GB "
          f"(limit {config.MEMORY_BUDGET_GB:.0f} GB).")
        w("")
    text = "\n".join(L)
    OUT.write_text(text)
    return text




# ---------------------------------------------------------------------------
# README results, generated from the tables (between the AUTO markers)
# ---------------------------------------------------------------------------
README = config.ROOT / "README.md"
START, END = "<!-- AUTO:START -->", "<!-- AUTO:END -->"
PRIMARY = [("hillstrom_a", "visit"), ("hillstrom_b", "visit"), ("criteo", "visit")]


def _short(key: str) -> str:
    return ds_label(key).split(":")[0].replace(" Uplift v2.1", "")


def _pp(x: float) -> str:
    return f"{x * 100:+.1f} pp"


def _rs(x: float) -> str:
    return "n/a" if pd.isna(x) else f"₹{x:,.0f}"


def _cost(x: float) -> str:
    return "none in grid" if pd.isna(x) else f"₹{x:g}"


def readme_block() -> str:
    """All README result numbers, rendered from reports/tables/*.csv. Deterministic: same tables -> same text."""
    from scipy.stats import spearmanr as _sp
    stats = json.loads((T / "dataset_stats.json").read_text())
    vs5 = pd.read_csv(T / "vs_naive.csv")
    m5 = pd.read_csv(T / "master_results.csv")
    v30 = pd.read_csv(T / "vs_naive_30seed.csv") if (T / "vs_naive_30seed.csv").exists() else None
    m30 = pd.read_csv(T / "master_results_30seed.csv") if (T / "master_results_30seed.csv").exists() else None
    ov = pd.read_csv(T / "overlap.csv")
    seg = pd.read_csv(T / "segment_uplift.csv")
    het = pd.read_csv(T / "segment_heterogeneity.csv")
    shap_b = pd.read_csv(T / "shap_importance_hillstrom_b.csv")
    shap_c = pd.read_csv(T / "shap_importance_criteo.csv")
    cf = pd.read_csv(T / "cf_importance_hillstrom_b.csv")
    ps = pd.read_csv(T / "profit_summary.csv")
    bl = pd.read_csv(T / "blanket_vs_best.csv")
    xo = pd.read_csv(T / "cost_crossover.csv")
    be = pd.read_csv(T / "break_even_cost.csv")
    sim = json.loads((T / "sim_assumptions.json").read_text())
    per = json.loads((T / "persona_thresholds.json").read_text())
    runs = pd.read_csv(config.RUNS_CSV)
    L: list[str] = [START, "", "<!-- Generated by `python -m src.report` from reports/tables/*.csv. "
                    "Do not edit by hand: edits are overwritten. -->", ""]
    w = L.append

    # ----- headline -----
    w("### Headline")
    w("")
    sb = seg[(seg.dataset == "hillstrom_b") & (seg.outcome == "visit") & (seg.variable == "womens")].set_index("level")
    hb = het[(het.dataset == "hillstrom_b") & (het.outcome == "visit")].set_index("variable")
    ha = het[(het.dataset == "hillstrom_a") & (het.outcome == "visit")]
    yes, no = sb.loc["1"], sb.loc["0"]
    w(f"1. **Segment finding (raw randomised data, no model).** The Womens e-mail lifts visits by "
      f"**{_pp(yes.uplift)}** [{_pp(yes.ci95_low)}, {_pp(yes.ci95_high)}] for customers who bought womens "
      f"merchandise last year vs **{_pp(no.uplift)}** [{_pp(no.ci95_low)}, {_pp(no.ci95_high)}] for those who did not "
      f"(Cochran's Q {hb.loc['womens', 'cochran_q']:.1f}, p Holm {hb.loc['womens', 'p_holm']:.2g} across "
      f"{len(hb)} variables). Hillstrom A (Mens e-mail): "
      + ("no variable shows a different effect after Holm." if not ha.heterogeneous_holm.any() else
         "heterogeneous on " + ", ".join(ha[ha.heterogeneous_holm].variable) + "."))
    shared = [f for f in shap_b.feature if f in set(cf.feature)]
    rho = _sp(shap_b.set_index("feature").loc[shared, "mean_abs_shap_pp"],
              cf.set_index("feature").loc[shared, "cf_importance"]).statistic
    w(f"2. **Model corroboration.** SHAP on the S-learner's uplift (surrogate R² {shap_b.surrogate_r2_test.iloc[0]:.3f}) "
      f"ranks **{shap_b.feature.iloc[0]}** first ({shap_b.mean_abs_shap_pp.iloc[0]:.2f} pp vs ≤ "
      f"{shap_b.mean_abs_shap_pp.iloc[1]:.2f} pp for every other feature); the causal forest's own importance also "
      f"ranks **{cf.feature.iloc[0]}** first ({cf.cf_importance.iloc[0]:.2f}); rank agreement ρ = {rho:.2f} over "
      f"{len(shared)} features.")
    if v30 is not None:
        parts = []
        for key in ("hillstrom_b", "hillstrom_a"):
            g = v30[(v30.dataset == key) & (v30.outcome == "visit") & (v30.model != "random")]
            tiers = g.tier + np.where(g.mean_diff > 0, " better", " worse")
            counts = ", ".join(f"{n} {t}" for t, n in tiers.value_counts().sort_index().items())
            best = g.loc[g.mean_diff.idxmax()]
            parts.append(f"{_short(key)} / visit: {counts}; best {label(best.model)} ΔQini {best.mean_diff:+.4f} "
                         f"[{best.ci95_low:+.4f}, {best.ci95_high:+.4f}], wins {best.wins}/{best.n_seeds}, "
                         f"p raw {best.p_raw:.3g}, p Holm {best.p_holm:.3g} → **{best.tier}**")
        w(f"3. **Model vs naive (pre-registered, {int(v30.n_seeds.max())} seeds, Holm over 5 models).** "
          + "; ".join(parts) + ".")
    cc = vs5[(vs5.dataset == "criteo") & (vs5.model != "random")]
    w("   Criteo (5 seeds only): " + "; ".join(
        f"{o}: best {label(g.loc[g.mean_diff.idxmax(), 'model'])} ΔQini {g.mean_diff.max():+.4f} → "
        f"{g.loc[g.mean_diff.idxmax(), 'tier']}" + (f" (naive best; {int((g.tier == 'significant').sum())} model(s) "
                                                     "significantly worse)" if g.mean_diff.max() < 0 else "")
        for o, g in cc.groupby("outcome", sort=False)) + ".")
    xs = xo[xo.primary]
    ps0 = pd.read_csv(T / "profit_summary.csv")

    def _xo(r) -> str:
        unit = sim["values"][r.dataset]["cost_channel"]
        base = ps0[(ps0.dataset == r.dataset) & (ps0.rank_outcome == r.rank_outcome)].cost_per_contact_inr.iloc[0]
        if pd.isna(r.crossover_cost_mean_curve):
            return (f"{_short(r.dataset)}: the best uplift plan never beats both blanket send and naive on the "
                    f"₹{r.grid_min:g}–₹{r.grid_max:g} grid (naive stays ahead; default ₹{base:g} per {unit})")
        return (f"{_short(r.dataset)}: the best uplift plan beats both between **₹{r.crossover_cost_mean_curve:g} and "
                f"₹{r.ahead_window_end:g} per {unit}**, peaking at {_rs(r.peak_advantage_mean)} per split at "
                f"₹{r.peak_advantage_cost:g} ({r.splits_ahead_at_peak}/{r.n_seeds} splits ahead there); at the default "
                f"₹{base:g} contacting everyone or naive is better")

    w("4. **Business crossover** (plans chosen on validation, test profit; contact costs are assumptions): "
      + "; ".join(_xo(r) for _, r in xs.iterrows()) + ".")
    w("")

    # ----- data -----
    w("### Data")
    w("")
    w("| dataset | rows | treatment share | visit rate treated / control | conversion rate treated / control |")
    w("|---|---|---|---|---|")
    for key in config.DATASETS:
        s_ = stats[key]
        v, c = s_["outcomes"]["visit"], s_["outcomes"]["conversion"]
        w(f"| {ds_label(key)} | {s_['rows']:,} | {s_['treatment_share']:.1%} | {v['treated']:.2%} / {v['control']:.2%} "
          f"| {c['treated']:.3%} / {c['control']:.3%} |")
    w("")

    # ----- model vs naive -----
    w("### Model vs naive (Qini coefficient)")
    w("")
    if v30 is not None:
        w(f"**Pre-registered {int(v30.n_seeds.max())}-seed result, Hillstrom (visit confirmatory; conversion/spend "
          "exploratory).**")
        w("")
        w("| dataset | outcome | model | Qini mean ± std | naive Qini | ΔQini [95% CI] | wins | p raw | p Holm | tier |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in v30[v30.model != "random"].iterrows():
            if r.outcome != "visit":
                continue
            mq = m30[(m30.dataset == r.dataset) & (m30.outcome == r.outcome)].set_index("model")
            w(f"| {_short(r.dataset)} | {r.outcome} | {label(r.model)} | {mq.loc[r.model, 'qini_coef']} | "
              f"{mq.loc['naive', 'qini_coef']} | {r.mean_diff:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | "
              f"{r.wins}/{r.n_seeds} | {r.p_raw:.3g} | {r.p_holm:.3g} | {r.tier} |")
        w("")
        ex = v30[(v30.model != "random") & (v30.outcome != "visit")]
        w("Exploratory outcomes (30 seeds): " + "; ".join(
            f"{_short(k)} / {o}: " + ", ".join(f"{n} {t}" for t, n in g.tier.value_counts().sort_index().items())
            for (k, o), g in ex.groupby(["dataset", "outcome"], sort=False)) + ".")
        w("")
    w(f"**5-seed history (seeds {', '.join(map(str, config.EVAL_SEEDS))}), every dataset: best uplift model per pair.**")
    w("")
    w("| dataset | outcome | naive Qini | best uplift model | ΔQini [95% CI] | wins | p raw | p Holm | tier |")
    w("|---|---|---|---|---|---|---|---|---|")
    for (key, outcome), g in m5.groupby(["dataset", "outcome"], sort=False):
        g = g.set_index("model")
        up = g.drop(index=["random", "naive"])
        b = up.qini_coef_mean.idxmax()
        r = vs5[(vs5.dataset == key) & (vs5.outcome == outcome) & (vs5.model == b)].iloc[0]
        naive_best = " (naive best)" if g.loc["naive", "qini_coef_mean"] > up.qini_coef_mean.max() else ""
        w(f"| {_short(key)} | {outcome} | {g.loc['naive', 'qini_coef']}{naive_best} | {label(b)} {g.loc[b, 'qini_coef']} | "
          f"{r.mean_diff:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | {r.wins}/{r.n_seeds} | {r.p_raw:.3g} | "
          f"{r.p_holm:.3g} | {r.tier} |")
    real = vs5[vs5.model != "random"]
    w("")
    w(f"5-seed tally over {len(real)} comparisons: " + ", ".join(
        f"{n} {t}" for t, n in (real.tier + np.where(real.mean_diff > 0, " better", " worse")).value_counts()
        .sort_index().items()) + ".")
    w("")

    # ----- overlap -----
    w("### Rank overlap: naive vs the best uplift model (seed 42)")
    w("")
    w("| dataset | outcome | best uplift model | Spearman ρ | top-10% overlap |")
    w("|---|---|---|---|---|")
    for _, r in ov[ov.is_best_uplift_model].iterrows():
        w(f"| {_short(r.dataset)} | {r.outcome} | {label(r.model)} | {r.spearman_vs_naive:.2f} | {r.top10_overlap:.0%} |")
    w("")

    # ----- profit -----
    w("### Business simulation (validation-chosen budgets, test profit per split)")
    w("")
    for key, rank in PRIMARY:
        v = sim["values"][key]
        g = ps[(ps.dataset == key) & (ps.rank_outcome == rank)]
        w(f"**{ds_label(key)}**, ranked by {rank} models, {g.n_seeds.iloc[0]} splits: ₹{v['inr']:,.0f} per incremental "
          f"{v['priced_outcome']}, ₹{v['cost_per_contact_inr']:g} per {v['cost_channel']} (assumptions).")
        w("")
        w("| strategy | ₹ at 10% | ₹ at 20% | ₹ at 30% | ₹ everyone | validation-chosen budget: median (min–max) | "
          "stability | test ₹ at that budget [p10, p90] |")
        w("|---|---|---|---|---|---|---|---|")
        for _, r in g.iterrows():
            w(f"| {label(r.strategy)} | {_rs(r.profit_10pct_mean)} | {_rs(r.profit_20pct_mean)} | "
              f"{_rs(r.profit_30pct_mean)} | {_rs(r.profit_100pct_mean)} | {r.val_chosen_budget_median:.0f}% "
              f"({r.val_chosen_budget_min:.0f}–{r.val_chosen_budget_max:.0f}) | {r.val_chosen_stability} | "
              f"{_rs(r.test_profit_at_val_choice_mean)} [{_rs(r.test_profit_at_val_choice_p10)}, "
              f"{_rs(r.test_profit_at_val_choice_p90)}] |")
        b = bl[(bl.dataset == key) & (bl.rank_outcome == rank)].set_index("strategy")
        top = b.gain_vs_everyone_mean.idxmax()
        w("")
        w(f"Best vs contacting everyone: {label(top)} {_rs(b.loc[top, 'gain_vs_everyone_mean'])} on average "
          f"[p10 {_rs(b.loc[top, 'gain_p10'])}, p90 {_rs(b.loc[top, 'gain_p90'])}], ahead in "
          f"{b.loc[top, 'seeds_better_than_everyone']}/{b.loc[top, 'n_seeds']} splits"
          + (" → **contacting everyone is the best plan**." if b.loc[top, "gain_vs_everyone_mean"] <= 0 else "."))
        w("")
    w("**Cost crossover** (cost per contact at which the best uplift plan, model and budget chosen on validation, "
      "beats both blanket send and naive's validation-chosen plan on test):")
    w("")
    w("| dataset | ranking | cost grid | uplift ahead of both (mean curve) | peak advantage (cost, splits ahead) | "
      "per-split crossover median [p10, p90] | splits with crossover | vs blanket only | vs naive only |")
    w("|---|---|---|---|---|---|---|---|---|")
    for _, r in xo.iterrows():
        win = ("never" if pd.isna(r.crossover_cost_mean_curve) else
               f"₹{r.crossover_cost_mean_curve:g}–₹{r.ahead_window_end:g}")
        pk = (f"{_rs(r.peak_advantage_mean)} at ₹{r.peak_advantage_cost:g} ({r.splits_ahead_at_peak}/{r.n_seeds})"
              if r.peak_advantage_mean > 0 else "never ahead")
        w(f"| {_short(r.dataset)} | {r.rank_outcome} | ₹{r.grid_min:g}–₹{r.grid_max:g} | {win} | {pk} | "
          f"{_cost(r.per_seed_crossover_median)} "
          f"[{_cost(r.per_seed_crossover_p10)}, {_cost(r.per_seed_crossover_p90)}] | {r.seeds_with_crossover}/{r.n_seeds} | "
          f"{_cost(r.crossover_vs_blanket_only)} | {_cost(r.crossover_vs_naive_only)} |")
    w("")
    cb = be[(be.dataset == "criteo") & (be.rank_outcome == "visit")].set_index("strategy")
    w("At the top of each grid every plan shrinks to ~₹0, so small advantages there are noise.")
    w("")
    w("**Criteo break-even cost per impression** (test; a plan loses money above this): contacting everyone "
      f"₹{cb.loc['random', 'break_even_cost_100pct_mean']:.2f}; "
      + "; ".join(f"{label(s)} at 10% ₹{cb.loc[s, 'break_even_cost_10pct_mean']:.2f}, best slice "
                  f"(top {cb.loc[s, 'val_chosen_budget_median']:.0f}%, highest uplift rate on validation) "
                  f"₹{cb.loc[s, 'break_even_cost_val_chosen_mean']:.2f}" for s in cb.index if s != "random")
      + ". The best-slice number is a different selection from the profit table's validation-chosen budget.")
    w("")

    # ----- explanations, persona -----
    w("### Explanations, segments and personas")
    w("")
    w("- SHAP (S-learner surrogate) Hillstrom B / visit: " + ", ".join(
        f"{r.feature} {r.mean_abs_shap_pp:.2f}" for _, r in shap_b.iterrows()) + " (mean |SHAP|, pp).")
    w("- Causal forest importance Hillstrom B / visit: " + ", ".join(
        f"{r.feature} {r.cf_importance:.2f}" for _, r in cf.iterrows()) + ".")
    w(f"- Criteo / visit SHAP surrogate R² {shap_c.surrogate_r2_test.iloc[0]:.3f}; top features "
      + ", ".join(shap_c.feature.head(4)) + " (anonymised: no meaning claimed).")
    w("- Variables whose segment uplift differs after Holm: " + "; ".join(
        f"{_short(k)} / {o}: " + (", ".join(g[g.heterogeneous_holm].variable) or "none")
        for (k, o), g in het.groupby(["dataset", "outcome"], sort=False)) + ".")
    w(f"- Persona classes (Hillstrom B, seed-42 test set; high uplift ≥ {per['uplift_median_nonneg'] * 100:.2f} pp, "
      f"high base ≥ {per['baseline_median']:.1%}): " + ", ".join(f"{k} {v:.1%}" for k, v in per["shares"].items())
      + f". Largest class {max(per['shares'].values()):.1%}.")
    w("")
    w(f"Measured compute in `logs/runs.csv`: {runs.seconds.sum() / 3600:.1f} h in total, highest peak RAM "
      f"{runs.peak_gb.max():.1f} GB.")
    w("")
    w(END)
    return "\n".join(L)


RT_START, RT_END = "<!-- AUTO-RUNTIMES:START -->", "<!-- AUTO-RUNTIMES:END -->"


def last_run_seconds(log_name: str, gap_s: int = 120) -> tuple[float, str] | None:
    """Wall-clock length of the most recent run in logs/<log_name>.log, from its line timestamps.

    A run = consecutive timestamped lines less than `gap_s` apart. Returns (seconds, end time) or None.
    """
    import re
    path = config.LOGS_DIR / f"{log_name}.log"
    if not path.exists():
        return None
    ts = [pd.Timestamp(m.group(1)) for m in
          (re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line) for line in path.read_text().splitlines()) if m]
    if not ts:
        return None
    start = len(ts) - 1
    while start > 0 and (ts[start] - ts[start - 1]).total_seconds() < gap_s:
        start -= 1
    return max((ts[-1] - ts[start]).total_seconds(), 1.0), str(ts[-1])


def _dur(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 90 else (f"{sec / 60:.1f} min" if sec < 5400 else f"{sec / 3600:.1f} h")


def readme_runtimes_block() -> str:
    """§2 runtimes, generated from logs/runs.csv (per-model fits) and the stage logs' timestamps."""
    runs = pd.read_csv(config.RUNS_CSV)
    tr = runs[runs.stage == "train"]
    base = tr[tr.seed.isin(config.EVAL_SEEDS)]
    ext = tr[~tr.seed.isin(config.EVAL_SEEDS)]
    ev = runs[runs.stage == "evaluate"]
    cf = runs[runs.stage.isin(["cf_scaling", "cf_tuning"])]
    rows = []
    for name, log in (("1 · data", "data"), ("2 · eda", "eda"), ("3 · split", "split")):
        r = last_run_seconds(log)
        if r:
            rows.append((name, _dur(r[0]), "—", f"wall clock of the last run in logs/{log}.log (ended {r[1]})"))
    rows.append(("4 · cf_scaling", _dur(cf.seconds.sum()), f"{cf.peak_gb.max():.1f}",
                 f"logs/runs.csv: {len(cf)} rows (ladder rungs + tuning)"))
    for name, g in (("5 · train, seeds 42–46, every dataset", base),
                    ("5b · train, seeds 47–71, Hillstrom", ext)):
        if len(g):
            rows.append((name, _dur(g.seconds.sum()), f"{g.peak_gb.max():.1f}",
                         f"logs/runs.csv: sum of {len(g)} logged model fits"))
    rows.append(("6–7 · evaluate (scoring + metrics)", _dur(ev.seconds.sum()), f"{ev.peak_gb.max():.1f}",
                 f"logs/runs.csv: sum of {len(ev)} seed × dataset evaluations (bootstrap not included)"))
    for name, log in (("8 · simulate", "simulate"), ("9 · explain", "explain")):
        r = last_run_seconds(log)
        if r:
            rows.append((name, _dur(r[0]), "—", f"wall clock of the last run in logs/{log}.log (ended {r[1]})"))
    L = [RT_START, "", "<!-- Generated by `python -m src.report` from logs/runs.csv and logs/*.log. -->", "",
         "Measured on this M4 (generated, not typed):", "",
         "| stage | measured time | peak RAM (GB) | source |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    L += ["", f"Total logged compute in `logs/runs.csv`: {_dur(runs.seconds.sum())}; highest peak RAM "
              f"{runs.peak_gb.max():.1f} GB (limit {config.MEMORY_BUDGET_GB:.0f} GB).", "", RT_END]
    return "\n".join(L)


def _replace_block(text: str, start: str, end: str, block: str) -> str:
    if start not in text or end not in text:
        raise SystemExit(f"README.md needs the markers {start} and {end}")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return head + block + tail


def write_readme() -> bool:
    """Replace the README text between both AUTO marker pairs. Returns True if the README changed."""
    text = README.read_text()
    new = _replace_block(text, START, END, readme_block())
    new = _replace_block(new, RT_START, RT_END, readme_runtimes_block())
    changed = new != text
    README.write_text(new)
    return changed


if __name__ == "__main__":
    write_summary()
    print(f"Wrote {OUT}")
    print("README.md results " + ("updated" if write_readme() else "unchanged (already up to date)"))
