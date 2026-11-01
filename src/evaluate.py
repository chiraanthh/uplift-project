"""Phase 5 evaluation on the held-out TEST sets. This is the only module that touches them.

Run:  python -m src.evaluate                        (all 5 seeds, all datasets)
      python -m src.evaluate --seeds 42 --datasets hillstrom_a

For every seed (42..46) and dataset it scores the test rows with every trained model
(+ a seeded random score) and computes Qini coef, AUUC, uplift@10/20/30% and uplift
by decile. Then it aggregates:

    reports/tables/seed_results.csv     one row per seed x dataset x outcome x model
    reports/tables/deciles_all.csv      decile tables for every seed/model
    reports/tables/master_results.csv   mean +- std over the 5 seeds
    reports/tables/vs_naive.csv         per model: wins over naive (of 5 seeds), mean Qini difference,
                                        95% CI + p_raw (Nadeau-Bengio corrected resampled t), p_holm
                                        (Holm across the uplift models of a dataset/outcome), verdict, tier
    reports/tables/qini_bands_<ds>_<outcome>.csv + reports/figures/qini_bands_<ds>_<outcome>.png
                                        seed-42 Qini curves with 200-resample bootstrap 95% bands
    reports/tables/bootstrap_qini_s42.csv   seed-42 Qini coefficient + bootstrap 95% interval per model
    reports/figures/deciles_<ds>_<outcome>.png   seed-42 uplift by decile per model, negative deciles highlighted
    reports/tables/overlap.csv          Spearman rank correlation naive score vs uplift scores (seed 42)
    reports/phase5_summary.md           written by src.report from the tables above
    data/processed/predictions/s<seed>/<dataset>.parquet   test scores (read by the app)

No cherry-picking: every model, seed and outcome is reported, wins and losses alike.
"""
from __future__ import annotations

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")   # draw to files only; no GUI window (must come before importing pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from src import config
from src import metrics as M
from src.data import load_dataset
from src.split import load_test_indices, load_train_val, split_fingerprint
from src.train import artifact_path, encoder_path
from src.utils import append_run, check_disk, ensure_dirs, get_logger, track_run

COLORS = {"random": "#8d8d8d", "naive": "#d1495b", "tlearner": "#00798c", "slearner": "#6a4c93",
          "ct": "#edae49", "ct_standard": "#8c564b", "cf": "#2a9d8f"}
NEG_COLOR = "#1b1b1b"      # negative deciles: black, distinct from every model colour
METRIC_COLS = ["qini_coef", "auuc"] + [f"uplift@{int(k * 100)}%" for k in config.UPLIFT_AT_K]
UPLIFT_MODELS = ["tlearner", "slearner", "ct", "ct_standard", "cf"]


def predictions_path(seed: int, key: str, part: str = "test"):
    """test scores: s<seed>/<key>.parquet; validation scores: s<seed>/<key>_val.parquet."""
    return config.PREDICTIONS_DIR / f"s{seed}" / (f"{key}.parquet" if part == "test" else f"{key}_{part}.parquet")


def eval_models(key: str, outcome: str) -> list[str]:
    """Strategies evaluated for a dataset/outcome: random + every trained model that applies."""
    return ["random"] + config.models_for(key, outcome)


def _guarded_load(path, fp: str) -> dict:
    """Load an artifact and refuse it if it was trained on a different split (leakage guard)."""
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(config.ROOT)} missing: run `python -m src.train` "
                                "for this seed/dataset first")
    art = joblib.load(path)
    if art.get("split_fingerprint") != fp:
        raise RuntimeError(f"{path.relative_to(config.ROOT)} was trained on a different split than the current "
                           "one; retrain it (leakage guard)")
    return art


# ---------------------------------------------------------------------------
# Step 1: test-set scores per seed
# ---------------------------------------------------------------------------
def predict_split(seed: int, key: str, part: str = "test") -> pd.DataFrame:
    """Score one seed's test (or validation) rows with every model and save them (columns <model>__<outcome>).

    part="val" scores the VALIDATION rows. They were already used for tuning/early stopping, so choosing a
    campaign budget on them (src.simulate) never looks at the test rows.
    """
    spec = config.DATASETS[key]
    df = load_dataset(key)
    tr_idx, va_idx = load_train_val(key, seed)
    test_idx = load_test_indices(key, seed) if part == "test" else va_idx
    test = df.iloc[test_idx]
    del df
    fp = split_fingerprint(tr_idx, va_idx)
    encoder = _guarded_load(encoder_path(seed, key), fp)["encoder"]
    X = encoder.transform(test)                     # encoder was fitted on that split's TRAIN rows only
    out = test[["treatment"] + spec["outcomes"]].reset_index(drop=True)
    out.insert(0, "row", test_idx)
    # Random targeting as an actual seeded score, so it goes through the same metrics as the models.
    rng_seed = seed if part == "test" else seed + 10_000          # independent draw for the validation rows
    out["random"] = np.random.default_rng(rng_seed).random(len(out)).astype(np.float32)
    for outcome in spec["outcomes"]:
        for name in config.models_for(key, outcome):
            art = _guarded_load(artifact_path(seed, key, outcome, name), fp)
            out[f"{name}__{outcome}"] = np.asarray(art["model"].score(X), dtype=np.float32)
            del art                                 # forests are big: free each one before the next
    path = predictions_path(seed, key, part)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def score_col(model: str, outcome: str) -> str:
    return "random" if model == "random" else f"{model}__{outcome}"


def seed_metrics(seed: int, key: str, preds: pd.DataFrame) -> tuple[list[dict], list[pd.DataFrame]]:
    """Metric rows and decile tables for every outcome x model of one seed's test set."""
    rows, deciles = [], []
    t = preds["treatment"].to_numpy()
    for outcome in config.DATASETS[key]["outcomes"]:
        y = preds[outcome].to_numpy(np.float64)
        for name in eval_models(key, outcome):
            s = preds[score_col(name, outcome)].to_numpy()
            rows.append({"seed": seed, "dataset": key, "outcome": outcome, "model": name,
                         "qini_coef": M.qini_coef(y, s, t), "auuc": M.auuc(y, s, t),
                         **{f"uplift@{int(k * 100)}%": M.uplift_at_k(y, s, t, k) for k in config.UPLIFT_AT_K},
                         "n_test": len(y)})
            deciles.append(M.uplift_by_decile(y, s, t, config.N_DECILES)
                           .assign(seed=seed, dataset=key, outcome=outcome, model=name))
    return rows, deciles


# ---------------------------------------------------------------------------
# Step 2: aggregate over seeds
# ---------------------------------------------------------------------------
def master_table(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds of every metric, plus readable 'mean ± std' columns."""
    g = seed_df.groupby(["dataset", "outcome", "model"], sort=False)
    out = g[METRIC_COLS].agg(["mean", "std"])
    # Flatten the two-level column names: ("qini_coef", "mean") -> "qini_coef_mean".
    out.columns = [f"{m}_{stat}" for m, stat in out.columns]
    out["n_seeds"] = g.size()
    for m in METRIC_COLS:
        out[m] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(out[f"{m}_mean"], out[f"{m}_std"])]
    return out.reset_index()


ALPHA = 0.05


def verdict(lo: float, hi: float, p_holm: float = float("nan")) -> str:
    """The ONLY place a significance word is chosen.

    Raw significance comes from the 95% CI (equivalently p_raw < 0.05). A raw result
    is called "significantly ..." only if it also survives the Holm correction across
    the uplift models of its dataset/outcome; otherwise it is "marginal".
    p_holm = NaN means the row is outside the Holm family (the random baseline).
    """
    if np.isnan(lo) or np.isnan(hi):
        return "not testable (needs at least 2 seeds)"
    if lo <= 0 <= hi:
        return "not significantly different from naive (CI includes 0)"
    direction = "better" if lo > 0 else "worse"
    if np.isnan(p_holm):
        return f"significantly {direction} than naive (uncorrected: random is outside the Holm family)"
    if p_holm < ALPHA:
        return f"significantly {direction} than naive (survives Holm)"
    return f"marginal: {direction} than naive before correction, not after Holm"


def tier(verdict_text: str) -> str:
    """Badge for the app and tables: significant / marginal / noise / not testable / baseline.

    'baseline' = the random sanity check: outside the Holm family, so never called 'significant'.
    """
    if "uncorrected" in verdict_text:
        return "baseline"
    if verdict_text.startswith("significantly"):
        return "significant"
    if verdict_text.startswith("marginal"):
        return "marginal"
    if verdict_text.startswith("not testable"):
        return "not testable"
    return "noise"


def vs_naive_table(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Paired comparison with the naive model across seeds.

    For each seed: diff = Qini(model) - Qini(naive) on that seed's test set.
    wins = number of seeds with diff > 0. The 95% CI and p_raw use the Nadeau-Bengio
    corrected resampled t-test, because the 5 splits overlap (a plain t-interval would
    be too narrow). p_holm = Holm-Bonferroni adjustment across the uplift models of the
    same dataset/outcome (the "family"; random is a sanity check and is left out).
    """
    n_train, n_test = config.SPLIT_RATIOS[0], config.SPLIT_RATIOS[2]   # only the ratio matters
    rows = []
    for (key, outcome), g in seed_df.groupby(["dataset", "outcome"], sort=False):
        q = g.pivot(index="seed", columns="model", values="qini_coef")
        # Fixed, readable order: the uplift models first, random last.
        order = [m for m in config.models_for(key, outcome) if m != "naive"] + ["random"]
        block = []
        for name in [m for m in order if m in q.columns]:
            d = (q[name] - q["naive"]).dropna().to_numpy()
            mean, lo, hi = M.corrected_resampled_ci(d, n_train, n_test)
            block.append({"dataset": key, "outcome": outcome, "model": name, "n_seeds": len(d),
                          "wins": int((d > 0).sum()), "qini_model_mean": q[name].mean(),
                          "qini_naive_mean": q["naive"].mean(), "mean_diff": mean,
                          "ci95_low": lo, "ci95_high": hi, "p_raw": M.corrected_resampled_p(d, n_train, n_test)})
        family = [i for i, r in enumerate(block) if r["model"] != "random"]
        adj = M.holm_adjust([block[i]["p_raw"] for i in family])
        for r in block:
            r["holm_family_size"], r["p_holm"] = len(family), float("nan")
        for i, p in zip(family, adj):
            block[i]["p_holm"] = p
        for r in block:
            r["significant_raw"] = bool(r["p_raw"] < ALPHA)
            r["significant_holm"] = bool(r["p_holm"] < ALPHA)      # NaN (random) -> False
            r["verdict"] = verdict(r["ci95_low"], r["ci95_high"], r["p_holm"])
            r["tier"] = tier(r["verdict"])
        rows += block
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 3: seed-42 bootstrap bands, decile charts, overlap
# ---------------------------------------------------------------------------
def plot_bands(bands: pd.DataFrame, key: str, outcome: str, path) -> None:
    """Qini curves (seed-42 test set) with shaded bootstrap 95% bands; random = dashed diagonal."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, b in bands.groupby("model", sort=False):
        if name == "random":
            continue
        ax.plot(b.pct, b.qini, color=COLORS[name], lw=2, label=config.MODEL_LABELS[name])
        ax.fill_between(b.pct, b.band_low, b.band_high, color=COLORS[name], alpha=0.12)
    end = bands[bands.model != "random"].groupby("model").qini.last().iloc[0]
    ax.plot([0, 100], [0, end], "--", color=COLORS["random"], label="Random (expected)")
    unit = "spend ($)" if outcome in config.DATASETS[key]["regression"] else f"{outcome}s"
    ax.set(title=f"Qini curves with bootstrap 95% bands (seed-42 test set)\n"
                 f"{config.DATASETS[key]['label']}, outcome = {outcome}",
           xlabel="Customers targeted (% of test set, best-scored first)", ylabel=f"Incremental {unit}")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, title="Model (shaded = 95% band)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_deciles(dec: pd.DataFrame, key: str, outcome: str, path) -> None:
    """One panel per model: observed uplift per decile with 95% CI.

    Black bars = negative observed uplift (possible "sleeping dogs": customers the
    contact puts off); hatched black = negative with the whole CI below 0.
    Positive bars keep the model's own colour.
    """
    models = [m for m in dec.model.unique() if m != "random"]
    ncols = 3
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows), squeeze=False, sharey=True)
    for ax, name in zip(axes.flat, models):
        d = dec[dec.model == name]
        neg = d.observed_uplift < 0
        sig_neg = d.ci95_high < 0
        colors = np.where(neg, NEG_COLOR, COLORS[name])
        bars = ax.bar(d.decile, d.observed_uplift, color=colors,
                      yerr=[d.observed_uplift - d.ci95_low, d.ci95_high - d.observed_uplift],
                      capsize=2, error_kw={"lw": 0.8})
        for bar, s in zip(bars, sig_neg):
            if s:
                bar.set_hatch("///")
                bar.set_edgecolor("white")
        ax.axhline(0, color="black", lw=0.8)
        ax.set(title=config.MODEL_LABELS[name], xlabel="Score decile (1 = highest)", xticks=range(1, 11))
        ax.grid(axis="y", alpha=0.3)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    unit = "mean spend ($)" if outcome in config.DATASETS[key]["regression"] else f"{outcome} rate"
    for row in axes:
        row[0].set_ylabel(f"Observed uplift in {unit}")
    handles = [Patch(color="#bbbbbb", label="positive observed uplift (bar in model colour)"),
               Patch(color=NEG_COLOR, label="negative observed uplift (possible sleeping dogs)"),
               Patch(facecolor=NEG_COLOR, edgecolor="white", hatch="///", label="negative, whole 95% CI below 0")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(f"Uplift by decile with 95% CI (seed-42 test set): {config.DATASETS[key]['label']}, "
                 f"outcome = {outcome}")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def overlap_rows(preds: pd.DataFrame, key: str, outcome: str, master: pd.DataFrame,
                 vs: pd.DataFrame) -> list[dict]:
    """How similarly does each uplift model rank customers compared with the naive model?

    Spearman rho near 1 = the same ordering (naive gets the uplift ranking "for free");
    near 0 or negative = very different orderings. Also: share of the naive model's
    top 10% / 30% that the uplift model also puts in its top 10% / 30%.
    `best` = uplift model with the highest MEAN test Qini over the seeds (descriptive only).
    """
    naive = preds[f"naive__{outcome}"].to_numpy()
    m = master[(master.dataset == key) & (master.outcome == outcome)].set_index("model")
    uplift = [u for u in UPLIFT_MODELS if u in m.index]
    best = max(uplift, key=lambda u: m.loc[u, "qini_coef_mean"])
    v = vs[(vs.dataset == key) & (vs.outcome == outcome)].set_index("model")
    n = len(naive)
    rows = []
    for u in uplift:
        s = preds[f"{u}__{outcome}"].to_numpy()
        rho = spearmanr(naive, s).statistic
        tops = {}
        for k in (0.1, 0.3):
            c = int(n * k)
            a = set(np.argsort(-naive, kind="mergesort")[:c])
            b = set(np.argsort(-s, kind="mergesort")[:c])
            tops[k] = len(a & b) / c
        rows.append({"dataset": key, "outcome": outcome, "model": u, "is_best_uplift_model": u == best,
                     "spearman_vs_naive": rho, "top10_overlap": tops[0.1], "top30_overlap": tops[0.3],
                     "qini_mean_model": m.loc[u, "qini_coef_mean"], "qini_mean_naive": m.loc["naive", "qini_coef_mean"],
                     "mean_diff_vs_naive": v.loc[u, "mean_diff"], "ci95_low": v.loc[u, "ci95_low"],
                     "ci95_high": v.loc[u, "ci95_high"], "p_raw": v.loc[u, "p_raw"],
                     "p_holm": v.loc[u, "p_holm"], "holm_family_size": v.loc[u, "holm_family_size"], "verdict": v.loc[u, "verdict"], "tier": v.loc[u, "tier"]})
    return rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _merge_save(new: pd.DataFrame, path, keys: list[str]) -> pd.DataFrame:
    """Write `new`, keeping old rows whose key combination was not recomputed this time."""
    if path.exists():
        old = pd.read_csv(path)
        done = set(map(tuple, new[keys].drop_duplicates().to_numpy()))
        old = old[[tuple(r) not in done for r in old[keys].to_numpy()]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 evaluation on the test sets")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.EVAL_SEEDS)
    parser.add_argument("--datasets", nargs="+", default=list(config.DATASETS), choices=list(config.DATASETS))
    parser.add_argument("--n-boot", type=int, default=config.N_BOOTSTRAP)
    parser.add_argument("--score-val", action="store_true",
                        help="only score the VALIDATION rows (for budget selection in src.simulate) and exit")
    parser.add_argument("--reuse-predictions", action="store_true",
                        help="read the saved test scores instead of re-scoring with the models (same numbers, faster)")
    args = parser.parse_args()
    ensure_dirs()
    logger = get_logger("evaluate")
    T = config.TABLES_DIR
    if args.score_val:
        for seed in args.seeds:
            for key in args.datasets:
                check_disk(logger, what=f"scoring validation rows seed {seed} {key}")
                with track_run(f"score validation seed {seed} {key}", logger):
                    predict_split(seed, key, part="val")
        return

    # 1. per-seed scores + metrics
    rows, decs = [], []
    for seed in args.seeds:
        for key in args.datasets:
            check_disk(logger, what=f"evaluating seed {seed} {key}")
            with track_run(f"evaluate seed {seed} {key}", logger) as st:
                saved = predictions_path(seed, key)
                preds = pd.read_parquet(saved) if args.reuse_predictions and saved.exists() else predict_split(seed, key)
                r, d = seed_metrics(seed, key, preds)
            rows += r
            decs += d
            append_run({"stage": "evaluate", "seed": seed, "dataset": key, "rows": len(preds),
                        "seconds": st.seconds, "peak_gb": st.peak_gb})
    seed_df = _merge_save(pd.DataFrame(rows), T / "seed_results.csv", ["seed", "dataset"])
    dec_df = _merge_save(pd.concat(decs, ignore_index=True), T / "deciles_all.csv", ["seed", "dataset"])

    # 2. aggregates. The 5-seed tables (seeds 42-46, every dataset) stay exactly as before.
    five = seed_df[seed_df.seed.isin(config.EVAL_SEEDS)]
    master = master_table(five)
    master.to_csv(T / "master_results.csv", index=False)
    vs = vs_naive_table(five)
    vs.to_csv(T / "vs_naive.csv", index=False)
    # Pre-registered 30-seed extension (reports/preregistration.md): Hillstrom only, written once all 30 exist.
    ext = seed_df[seed_df.seed.isin(config.EXTENDED_SEEDS) & seed_df.dataset.isin(config.EXTENDED_DATASETS)]
    complete = ext.groupby("dataset").seed.nunique()
    if len(complete) == len(config.EXTENDED_DATASETS) and (complete == len(config.EXTENDED_SEEDS)).all():
        master_table(ext).to_csv(T / "master_results_30seed.csv", index=False)
        vs_naive_table(ext).to_csv(T / "vs_naive_30seed.csv", index=False)
        logger.info("Wrote the 30-seed Hillstrom tables (vs_naive_30seed.csv, master_results_30seed.csv)")
    else:
        logger.info("30-seed Hillstrom tables not written: seeds per dataset = %s", complete.to_dict())

    # 3. seed-42 bootstrap bands, deciles, overlap
    boot_rows, overlap = [], []
    for key in args.datasets:
        preds = pd.read_parquet(predictions_path(config.SEED, key))
        t = preds["treatment"].to_numpy()
        for outcome in config.DATASETS[key]["outcomes"]:
            y = preds[outcome].to_numpy(np.float64)
            scores = {m: preds[score_col(m, outcome)].to_numpy() for m in eval_models(key, outcome)}
            with track_run(f"bootstrap {key}/{outcome} ({args.n_boot} resamples)", logger):
                bands, coefs = M.bootstrap_qini_bands(y, t, scores, args.n_boot, config.SEED)
            bands.to_csv(T / f"qini_bands_{key}_{outcome}.csv", index=False)
            plot_bands(bands, key, outcome, config.FIGURES_DIR / f"qini_bands_{key}_{outcome}.png")
            ci = coefs.groupby("model", sort=False).qini_coef.quantile([0.025, 0.975]).unstack()
            for name in scores:
                boot_rows.append({"dataset": key, "outcome": outcome, "model": name,
                                  "qini_coef": M.qini_coef(y, scores[name], t),
                                  "boot_ci95_low": ci.loc[name, 0.025], "boot_ci95_high": ci.loc[name, 0.975]})
            d42 = dec_df[(dec_df.seed == config.SEED) & (dec_df.dataset == key) & (dec_df.outcome == outcome)]
            plot_deciles(d42, key, outcome, config.FIGURES_DIR / f"deciles_{key}_{outcome}.png")
            overlap += overlap_rows(preds, key, outcome, master, vs)
    _merge_save(pd.DataFrame(boot_rows), T / "bootstrap_qini_s42.csv", ["dataset"])
    ov = _merge_save(pd.DataFrame(overlap), T / "overlap.csv", ["dataset"])

    # 4. human-readable summary
    from src.report import write_summary
    write_summary()

    cols = ["dataset", "outcome", "model", "qini_coef", "auuc", "uplift@10%", "n_seeds"]
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 200):
        print(master[cols].to_string(index=False))
        print(vs[["dataset", "outcome", "model", "wins", "mean_diff", "ci95_low", "ci95_high", "p_raw", "p_holm",
                  "tier"]]
              .to_string(index=False, float_format="{:+.4f}".format))
        print(ov[ov.is_best_uplift_model][["dataset", "outcome", "model", "spearman_vs_naive", "top10_overlap",
                                           "verdict"]].to_string(index=False, float_format="{:.3f}".format))
    logger.info("Tables in %s, figures in %s, summary in reports/phase5_summary.md", T, config.FIGURES_DIR)


if __name__ == "__main__":
    main()
