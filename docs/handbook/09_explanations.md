# 09. Explanations: who responds to the e-mail, and why the models think so

[Chapter 8](08_results.md) showed *that* uplift models beat naive on Hillstrom B / visit. This chapter shows *why*, using three independent lines of evidence, and then explains how the same machinery produces the "persona" labels in the apps.

1. **Model-free segment uplift** in the raw randomised data, with a heterogeneity test (the strongest evidence, because no model is involved).
2. **SHAP on a surrogate of the S-learner** (what the main model has learned).
3. **Causal forest feature importance** (what a completely different model has learned).

If all three point at the same feature, you have a story you can defend. They do: **womens** (whether the customer bought women's merchandise in the past year).

```mermaid
flowchart TD
    D[Hillstrom rows, all of them<br/>randomised treatment] --> SEG[Segment uplift per level<br/>treated rate - control rate, 95% CI<br/>src/explain.py:segment_uplift]
    SEG --> Q[Cochran's Q per variable, Holm over 7<br/>src/explain.py:heterogeneity_test]
    M[Seed-42 S-learner<br/>uplift = f x,1 - f x,0] --> SUR[LGBM surrogate fitted to that uplift<br/>src/explain.py:fit_surrogate]
    SUR --> R2[Fidelity: R² on test rows]
    SUR --> SH[TreeSHAP values<br/>src/explain.py:shap_values]
    SH --> IMP[mean abs SHAP per feature<br/>shap_importance_*.csv]
    CF[Seed-42 causal forest] --> CFI[split-based importance<br/>src/explain.py:cf_importance]
    IMP --> AG[Spearman rank agreement]
    CFI --> AG
    M --> P[Persona thresholds<br/>src/explain.py:persona_thresholds]
    P --> API[Product personas on calibrated 30-seed uplift<br/>api/scoring.py:Ensemble.score_arrays]
```

The whole module is `src/explain.py` (run with `python -m src.explain`). It trains only small surrogate models and chooses or tunes nothing on test rows: test rows are used to measure surrogate fidelity, compute SHAP values and set persona thresholds (source: `src/explain.py` module docstring).

---

## 1. Model-free segment uplift

**Intuition.** Hillstrom is a randomised experiment: within *any* group of customers you define by their pre-campaign features, the e-mailed and non-e-mailed halves are comparable. So "e-mailed visit rate minus non-e-mailed visit rate" inside a group is an honest estimate of the e-mail's effect *for that group*. No model, no assumptions beyond randomisation.

**Definition.** For a variable (say `womens`) and each of its levels, the segment uplift is

```
u = mean(y | treated, level) - mean(y | control, level)
se = sqrt( var_t / n_t + var_c / n_c )        (sample variances, ddof = 1)
95% CI = u ± 1.96 * se                        (normal approximation)
```

For a 0/1 outcome the sample variance is p(1 - p) x n/(n - 1), so var/n = p(1 - p)/(n - 1).

Variables tested: channel, history_segment, newbie, zip_code, mens, womens, and recency in four bins (1-3, 4-6, 7-9, 10-12 months) (source: `src/explain.py`, `SEGMENT_VARS`, `RECENCY_BINS`). It uses **all rows** of each experiment, like the EDA, because it is descriptive and feeds no modelling decision (source: `src/explain.py` docstring).

### Worked example 1: Hillstrom B / visit, customers with womens = 1

From reports/tables/segment_uplift.csv:

| group | n | visit rate | visitors (n x rate) |
|---|---|---|---|
| treated (Womens e-mail) | 11,765 | 0.184530 | 2,171 |
| control (no e-mail) | 11,668 | 0.111416 | 1,300 |

1. Uplift: 0.184530 - 0.111416 = **0.073114**, i.e. +7.31 pp.
2. Treated variance term: 0.184530 x 0.815470 = 0.150479; divided by (11,765 - 1) = 0.0000127915.
3. Control variance term: 0.111416 x 0.888584 = 0.099003; divided by (11,668 - 1) = 0.0000084858.
4. se = sqrt(0.0000127915 + 0.0000084858) = sqrt(0.0000212773) = **0.0046127**.
5. Half-width: 1.96 x 0.0046127 = 0.0090409.
6. CI: 0.073114 ± 0.009041 = **[0.06407, 0.08216]**, i.e. +6.4 pp to +8.2 pp.

The table says uplift 0.07311455, se 0.00461272, CI [0.06407363, 0.08215547]. Match.

The same calculation for womens = 0 gives +1.11 pp [+0.24, +1.97] (source: segment_uplift.csv). So the Womens e-mail moves past women's-merchandise buyers about six times more than everyone else, and both CIs are tight enough that this is not noise.

**Our results, the highlights.**

| dataset / outcome | highest segments | lowest segments | source |
|---|---|---|---|
| Hillstrom B / visit | mens 0: +7.4 pp [+6.4, +8.4]; womens 1: +7.3 pp [+6.4, +8.2] | womens 0: +1.1 pp [+0.2, +2.0]; mens 1: +2.2 pp [+1.3, +3.0] | reports/explain_summary.md section 4 |
| Hillstrom A / visit | history_segment $500-$750: +9.9 pp [+7.4, +12.4]; $1,000+: +9.7 pp [+4.3, +15.1] | history_segment $750-$1,000: +6.1 pp [+1.9, +10.4]; $0-$100: +6.9 pp [+5.8, +7.9] | reports/explain_summary.md section 4 |

![Segment uplift, Hillstrom B / visit](../../reports/figures/segment_uplift_hillstrom_b_visit.png)

![Segment uplift, Hillstrom A / visit](../../reports/figures/segment_uplift_hillstrom_a_visit.png)

The conversion versions are reports/figures/segment_uplift_hillstrom_a_conversion.png and segment_uplift_hillstrom_b_conversion.png.

**Why mens and womens both light up on B (and are really one finding).** In the Hillstrom B data every customer bought from at least one of the two lines: 19,166 bought women's only, 19,260 men's only, 4,267 both, and nobody neither (computed for this handbook from the Hillstrom B rows loaded with `src/data.py:load_dataset`). So "mens = 0" *is* "women's only". The visit uplift is +7.4 pp for women's-only, +7.1 pp for both, and +1.1 pp for men's-only (same computation). The driver is having bought women's items; the `mens` signal is its mirror image.

---

## 2. Cochran's Q: does the effect really differ across segments?

**Intuition.** Seven segments will never have *exactly* equal uplifts. The question is whether the spread is bigger than their error bars would produce by chance. Cochran's Q is a weighted "how far apart are these estimates, in units of their own uncertainty".

**Definition.** For the g levels of one variable with uplifts u_i and standard errors se_i:

```
w_i  = 1 / se_i^2                      (precise segments count more)
ū    = Σ w_i u_i / Σ w_i               (weighted mean uplift)
Q    = Σ w_i (u_i - ū)^2
Under H0 (all segment uplifts equal), Q ~ chi-square with g - 1 degrees of freedom.
```

For exactly two levels this simplifies to Q = (u_1 - u_0)² / (se_0² + se_1²), the square of a z statistic for the difference.

### Worked example 2: Cochran's Q for womens, Hillstrom B / visit

From segment_uplift.csv: womens 0: u = 0.011078, se = 0.0044240; womens 1: u = 0.073115, se = 0.0046127.

1. Weights: w_0 = 1 / 0.0044240² = 51,095; w_1 = 1 / 0.0046127² = 46,999.
2. Weighted mean: ū = (51,095 x 0.011078 + 46,999 x 0.073115) / 98,094 = **0.040801**.
3. Q = 51,095 x (0.011078 - 0.040801)² + 46,999 x (0.073115 - 0.040801)² = 51,095 x 0.00088346 + 46,999 x 0.00104419 = 45.14 + 49.08 = **94.2**.
4. Shortcut check: (0.073115 - 0.011078)² / (0.0044240² + 0.0046127²) = 0.0038486 / 0.000040848 = 94.2.
5. df = 2 - 1 = 1. P(chi-square_1 > 94.2) = **2.8e-22**.

Repo: cochran_q 94.213, df 1, p_raw 2.83e-22 (source: reports/tables/segment_heterogeneity.csv). Match.

**Holm across the 7 variables.** Testing 7 variables is 7 chances for a false alarm, so the p-values are Holm-adjusted within each dataset/outcome (same `src/metrics.py:holm_adjust` as [Chapter 7](07_statistics.md)).

Hillstrom B / visit: womens is smallest, so 2.83e-22 x 7 = 1.98e-21; mens next, 1.00e-15 x 6 = 6.02e-15. Both survive. Everything else has Holm p ≥ 0.55 (source: segment_heterogeneity.csv).

Hillstrom A / visit shows why Holm matters. The smallest raw p is womens, **0.0477**, which on its own would be "significant at 5%". Holm multiplies it by 7: 0.0477 x 7 = **0.334**. Nothing survives. The project's conclusion for A: "no detectable heterogeneity on any of the 7 variables after Holm: the e-mail's effect looks roughly the same for every segment we can see" (source: reports/explain_summary.md section 4).

**Conversion.** Only Hillstrom B / womens survives (raw p 0.0055, Holm 0.0386). B / newbie misses by a hair (Holm 0.0502). Conversion rests on few buyers per segment, so treat these with care (source: reports/explain_summary.md).

**Where in code.** `src/explain.py:segment_uplift`, `src/explain.py:heterogeneity_test` (segments with se = 0 are dropped), `src/explain.py:segment_tables`, `src/explain.py:plot_segments` (the legend shows each variable's Holm p). Tested on toy data in `tests/test_phase6.py` (`test_segment_uplift_on_toy_data`).

**Limits.** These are *marginal* analyses: one variable at a time. They cannot see interactions (for example, "women's buyers in rural areas"), and correlated variables (mens and womens) can both light up for the same underlying reason, as shown above.

---

## 3. SHAP basics

**Intuition.** A team of three wins a bonus. How do you split it fairly? Try every order in which the players could have joined, see how much the team's score went up when each player arrived, and average. That average is the player's Shapley value. SHAP does the same with features: the "bonus" is the gap between this customer's prediction and the average prediction.

**Definition.** For a model f, a customer x and a feature j, the Shapley value is the average, over all orderings of the features, of the change in the expected prediction when j is added to the features already "known". The values have one crucial property, **efficiency**:

```
f(x) = base value + Σ_j φ_j(x)          (base value = average prediction over the background data)
```

So every customer's prediction is split exactly into one contribution per feature. Positive φ pushes the prediction up, negative pushes it down.

**Formula (for M features).**

```
φ_j = Σ over subsets S not containing j of  |S|! (M - |S| - 1)! / M!  x  [ v(S ∪ {j}) - v(S) ]
```

where v(S) is the expected prediction when only the features in S are known. For tree models, TreeSHAP computes this exactly and fast (`shap.TreeExplainer`), so there is no sampling noise.

### Worked example 3 (toy example, made-up numbers)

A tiny uplift model with two features, womens (w) and recency (r). For one customer, suppose the expected predicted uplift is:

| features known | expected uplift (toy) |
|---|---|
| none (base value) | 4.0 pp |
| w only | 6.5 pp |
| r only | 4.4 pp |
| both (the actual prediction) | 7.3 pp |

Two orderings are possible:

- w first, then r: w adds 6.5 - 4.0 = 2.5; r adds 7.3 - 6.5 = 0.8.
- r first, then w: r adds 4.4 - 4.0 = 0.4; w adds 7.3 - 4.4 = 2.9.

Average: φ_w = (2.5 + 2.9) / 2 = **2.7 pp**; φ_r = (0.8 + 0.4) / 2 = **0.6 pp**.

Check efficiency: 4.0 + 2.7 + 0.6 = 7.3 pp, the actual prediction. With two features the subset weights are both 1/2, which is why a plain average of the two orderings is the formula above.

**Global importance.** Average |φ_j| over many customers gives one number per feature: "how much, on average, this feature moves predictions". That is what the bar charts and shap_importance_*.csv show. Because SHAP is additive, the one-hot columns of a categorical feature (zip_code = Rural, zip_code = Surburban, ...) can be summed per customer into one value per original feature without losing anything (`src/explain.py:group_values`).

---

## 4. The surrogate idea and its R²

**The problem.** The S-learner's uplift for a customer is not one model output. It is a *difference* of two predictions of the same model: f(x, treatment = 1) - f(x, treatment = 0) (`src/explain.py:slearner_parts`, using `src/models.py:with_treatment`). TreeExplainer explains a single model output, not a difference of two calls.

**The fix: a surrogate.** Train a second, ordinary regression model whose *target* is the S-learner's predicted uplift:

1. Compute the S-learner's uplift on the seed-42 train rows (target) and validation rows (for early stopping).
2. Fit an LGBMRegressor (up to 2,000 trees, learning rate 0.05, 15 leaves, early stopping after 50 rounds without improvement) to imitate it (`src/explain.py:fit_surrogate`, parameters in `SURROGATE_PARAMS`).
3. Measure on the seed-42 **test** rows how well the surrogate reproduces the S-learner's uplift: R².
4. Explain the surrogate with TreeSHAP. If R² is high, explaining the surrogate *is* explaining the S-learner.

If shap were not installed, the code would fall back to permutation importance on the surrogate (`src/explain.py:permutation_fallback`). It was installed: the method column in the tables says "shap".

**R², briefly.** R² = 1 - Σ(target - prediction)² / Σ(target - mean target)². Toy example: if the S-learner's uplifts on four customers are 2, 4, 6, 8 pp (mean 5) and the surrogate predicts 2.1, 3.9, 6.2, 7.8, the residual sum is 0.01 + 0.01 + 0.04 + 0.04 = 0.10 and the total sum is 9 + 1 + 1 + 9 = 20, so R² = 1 - 0.10/20 = 0.995.

**Our numbers.**

| dataset / outcome | surrogate fitted on | R² measured on | R² | source |
|---|---|---|---|---|
| Hillstrom B / visit | seed-42 train rows (early stopping on validation) | 8,539 seed-42 test rows | **0.998** | reports/tables/shap_importance_hillstrom_b.csv |
| Criteo / visit | 100,000 sampled train rows (50,000 sampled validation rows) | 100,000 sampled test rows | **0.972** | reports/tables/shap_importance_criteo.csv, reports/explain_summary.md |

The summary's rule is that R² ≥ 0.8 means "the SHAP values below describe the real model well" (source: `src/explain.py:write_summary`).

**What R² does and does not tell you.** It measures fidelity *to the model*, not truth about customers. A surrogate with R² 0.998 of a wrong model explains the wrong model perfectly. That is why section 1 (no model at all) is the causal evidence, and SHAP is corroboration.

### Our SHAP results, Hillstrom B / visit

Mean |SHAP|, in percentage points of visit probability (source: reports/tables/shap_importance_hillstrom_b.csv):

| feature | mean abs SHAP (pp) |
|---|---|
| womens | 2.52 |
| recency | 0.38 |
| zip_code | 0.29 |
| history | 0.26 |
| newbie | 0.18 |
| mens | 0.16 |
| channel | 0.15 |
| history_segment | 0.11 |

womens is more than six times more important than any other feature.

![SHAP importance, Hillstrom B / visit](../../reports/figures/shap_bar_hillstrom_b.png)

![SHAP beeswarm, Hillstrom B / visit](../../reports/figures/shap_beeswarm_hillstrom_b.png)

**Drivers by level** (mean SHAP per level on the test rows; source: reports/tables/shap_drivers_hillstrom_b.csv, `src/explain.py:driver_table`):

| feature | level, n | mean SHAP (pp) |
|---|---|---|
| womens | 1, n = 4,767 | +2.25 |
| womens | 0, n = 3,772 | -2.86 |
| recency | 1-3 months, n = 2,968 | +0.23 |
| recency | 4-6 months, n = 1,932 | -0.34 |
| zip_code | Surburban, n = 3,779 | +0.31 |
| zip_code | Rural, n = 1,289 | -0.50 |
| mens | 1, n = 4,646 | +0.18 |
| mens | 0, n = 3,893 | -0.11 |

("Surburban" is the dataset's own spelling, kept on purpose; see [Chapter 3](03_data.md).)

**Cross-check with the raw data.** The model's womens gap is +2.25 - (-2.86) = 5.12 pp. The raw-data gap is 7.31 - 1.11 = 6.20 pp (section 1). Same direction and similar size; a fitted model usually shrinks extremes a little. Another sanity check: SHAP values average to about zero over the test rows, and indeed (4,767 x 2.2547 + 3,772 x (-2.8625)) / 8,539 = -0.006 pp.

**A subtle point worth knowing: mens.** In the raw segment table `mens` = 1 has *lower* uplift (+2.2 pp against +7.4 pp), but SHAP gives mens = 1 a small *positive* contribution (+0.18 pp). There is no contradiction. The segment table looks at mens alone, and "mens = 0" means "women's only" (section 1). SHAP asks what mens adds *once womens is already known*, and among women's buyers, also buying men's items changes little. Marginal and conditional views answer different questions.

### Criteo / visit: anonymised features

Ranking by mean |SHAP| (pp of visit probability): f8 0.425, f3 0.356, f6 0.336, f9 0.214, f0 0.139, f2 0.135, then f7, f10, f4, f5, f11 and f1, all at or below 0.028 (source: reports/tables/shap_importance_criteo.csv).

Criteo publishes features f0 to f11 as anonymised, so **no meaning is claimed** for any of them: "Features are anonymised (f0-f11), so no meaning is attached to them" (source: reports/explain_summary.md section 3). You can say "four of twelve features carry most of the model's uplift signal"; you cannot say what they are.

![SHAP importance, Criteo / visit](../../reports/figures/shap_bar_criteo.png)

The beeswarm is reports/figures/shap_beeswarm_criteo.png.

---

## 5. Causal forest importance and its agreement with SHAP

**Intuition.** A causal forest grows trees whose splits are chosen to separate customers with *different treatment effects*. A feature that is used for many such splits is one along which the effect varies.

**Definition.** EconML's `feature_importances_` for the forest: a split-based importance, weighted by how much each split separates effects, normalised to sum to 1. One-hot columns are summed per original feature (`src/explain.py:cf_importance`, seed-42 Hillstrom B / visit forest).

**Our numbers** (source: reports/tables/cf_importance_hillstrom_b.csv): womens 0.534, history 0.148, mens 0.147, recency 0.059, zip_code 0.051, history_segment 0.029, channel 0.020, newbie 0.013.

![Causal forest importance, Hillstrom B / visit](../../reports/figures/cf_importance_hillstrom_b.png)

### Worked example 4: rank agreement (Spearman ρ) between SHAP and the forest

| feature | SHAP rank | forest rank | d | d² |
|---|---|---|---|---|
| womens | 1 | 1 | 0 | 0 |
| recency | 2 | 4 | -2 | 4 |
| zip_code | 3 | 5 | -2 | 4 |
| history | 4 | 2 | 2 | 4 |
| newbie | 5 | 8 | -3 | 9 |
| mens | 6 | 3 | 3 | 9 |
| channel | 7 | 7 | 0 | 0 |
| history_segment | 8 | 6 | 2 | 4 |

Σd² = 34, n = 8. Spearman ρ = 1 - 6 x 34 / (8 x (64 - 1)) = 1 - 204/504 = **0.595**.

Repo: "Spearman ρ = 0.60 over 8 features" (source: reports/explain_summary.md section 2). Match.

**Reading it.** Both models put womens first by a wide margin (more than half of the forest's importance, more than six times the next SHAP value). Below that they disagree, most on mens (forest 3rd, SHAP 6th) and newbie. A plausible reason (not tested): because mens = 0 implies womens = 1 in this data, a tree can separate the same customers by splitting on either feature, so the forest gives mens credit that SHAP, which sees the S-learner's smooth function, assigns to womens. The two importances also measure different things: the forest counts effect-separating splits, SHAP measures how much a feature moves predictions. "Agreement on the top features is the useful signal" (source: reports/explain_summary.md).

---

## 6. Personas: thresholds and shares

**Intuition.** The textbook uplift quadrants: Persuadables (move only if contacted), Sure things (buy anyway), Lost causes (never buy), Sleeping dogs (contact puts them off). The project builds them from two model outputs: predicted uplift and predicted baseline P(visit | no e-mail).

**Rules** (`src/explain.py:persona_label`; every customer gets exactly one label):

| label | rule | suggested action |
|---|---|---|
| Sleeping dog | uplift < 0 | skip |
| Persuadable | uplift ≥ threshold, baseline < median | target |
| Persuadable (high base) | uplift ≥ threshold, baseline ≥ median | target |
| Sure thing | 0 ≤ uplift < threshold, baseline ≥ median | skip or low priority |
| Lost cause | 0 ≤ uplift < threshold, baseline < median | skip unless contacts are very cheap |

(actions: `src/explain.py`, `SUGGESTION`; `api/scoring.py`, `ACTION`)

**Thresholds** (`src/explain.py:persona_thresholds`, on the seed-42 S-learner's test-set predictions; source: reports/tables/persona_thresholds.json):

- uplift threshold = median uplift among customers with uplift ≥ 0 = **0.05107** (5.11 pp);
- baseline threshold = median baseline over all test customers = **0.10651** (10.7%);
- n = 8,539.

**Shares on those 8,539 customers** (source: persona_thresholds.json): Persuadable 21.8%, Persuadable (high base) 28.0%, Sure thing 21.6%, Lost cause 28.2%, Sleeping dog 0.4%. The Spearman correlation between uplift and baseline is +0.15, so the median splits give nearly equal quarters; no class exceeds 45% (the summary warns if one does).

These "median 2x2" rules replaced an earlier rule set during Phase 8 (planning note from the author; reports/explain_summary.md shows the current rules). Tests: `tests/test_phase8.py` (`test_persona_rules_and_thresholds`, `test_persona_shares_reported_and_balanced`).

**Honest reading of "Sleeping dog".** On the seed-42 model only 0.4% of test customers get a negative predicted uplift, and the decile calibration (next section) shows that the lowest-predicted customers actually measured a small *positive* uplift. Hillstrom gives no reliable evidence of sleeping dogs; the label is there because the framework needs it.

---

## 7. The product's calibrated personas (api/scoring.py)

The product (FastAPI + Next.js, [Chapter 12](12_product_ui.md)) and the Streamlit persona pages use one scoring source, `api/scoring.py`, so both apps give the same customer the same label (tests: `tests/test_app.py`, parity tests). It differs from section 6 in three ways.

**1. A 30-model mean instead of one model.** `api/scoring.py:Ensemble.score_arrays` loads the 30 Hillstrom B / visit S-learners (seeds 42 to 71) and averages their uplifts (`uplift_raw`) and baselines. It also reports `uplift_std`, the standard deviation across the 30 models, described in the code as "model disagreement, not a CI".

**2. Calibration.** `uplift_raw` is passed through an isotonic map from predicted to measured uplift (`api/calibration.py:apply_map`, built by `api/calibration.py:decile_bins` on each seed's own test rows, 30 seeds x 10 deciles pooled). Its summary (source: reports/tables/uplift_calibration_summary.json): weighted slope 0.996, intercept +0.36 pp; mean predicted 4.20 pp against measured 4.54 pp; top decile predicted 8.70 pp against measured 8.23 pp; bottom decile predicted 0.08 pp against measured 1.21 pp. The saved map sends raw scores of about -0.25 pp and below to -0.07 pp, and raw -0.24 pp already to +1.11 pp (source: `kind = curve` rows of reports/tables/uplift_calibration.csv). The map is linear between knots but has flat stretches, so the planner *ranks* by the raw score and *values* with the calibrated one.

**3. Personas use the calibrated uplift with the unchanged thresholds.** `api/scoring.py:Ensemble.label` calls `src/explain.py:persona_label` with the calibrated uplift, the baseline and the thresholds from persona_thresholds.json. So a product "Sleeping dog" needs a calibrated uplift below 0, which in practice means a raw 30-model mean below about -0.25 pp.

**Product shares on the same 8,539 seed-42 test customers** (computed for this handbook by running `api/scoring.py:Ensemble` read-only; this is the same calculation as `api/engine.py:Engine._reference`, which the API serves at run time as `shares_reference` and does not save to a file): Persuadable 25.6%, Persuadable (high base) 29.2%, Sure thing 19.6%, Lost cause 24.5%, Sleeping dog 1.1%.

**Reasons in the product.** The top-3 reasons per customer are the SHAP values of the *seed-42* surrogate (`api/scoring.py:Ensemble.contributions`, LightGBM's built-in TreeSHAP via `pred_contrib`), turned into plain English (`api/scoring.py:reason_text`). That surrogate imitates the seed-42 model with R² 0.998, but the product's uplift is the 30-model mean, which it imitates with R² 0.865 (same read-only computation; the report build quotes "0.86 against the 30-model mean", reports/report_build/build.js). So reasons are a good, not perfect, explanation of the product's number.

**A design choice to be ready to defend.** The thresholds (5.11 pp, 10.7%) were derived from one model's *raw* scores, but the product applies them to the 30-model *calibrated* scores, whose median on the test rows is 7.30 pp, against 5.50 pp for the uncalibrated 30-model mean (same computation). This shifts customers toward the "high uplift" labels (54.8% in the product against 49.8% on the seed-42 raw scores). It is deliberate (raw negatives were misleading as "sleeping dogs", since they measured about +1 pp), but the thresholds were not re-derived on the calibrated scale.

---

## In 3 sentences

The raw randomised data show the Womens e-mail lifts visits by +7.3 pp for past women's-merchandise buyers and +1.1 pp for everyone else (Cochran's Q 94.2, Holm p 2e-21), while on Hillstrom A no variable shows a different effect after Holm. SHAP on a surrogate that reproduces the S-learner's uplift with R² 0.998 ranks womens first (2.52 pp, more than six times any other feature), and the causal forest's own importance also ranks it first (0.534), with rank agreement ρ = 0.60 over 8 features. Personas split customers by predicted uplift and baseline at medians from the seed-42 test set (5.11 pp and 10.7%), and the product applies the same thresholds to a calibrated 30-model mean, with reasons taken from the seed-42 surrogate's SHAP values.

## Viva traps

**Q: SHAP says womens is the top feature. Does that prove buying women's clothes causes the e-mail to work better?**
A: No. The treatment (the e-mail) is randomised, so each segment's uplift is a valid causal estimate *for that segment*, but the feature itself is not randomised. Past women's purchases may stand in for other things (who the customer is, what they like). The safe claim is "the e-mail's effect is much larger among past women's-merchandise buyers", not "women's purchases cause a larger effect".

**Q: Why not run SHAP directly on the S-learner?**
A: The S-learner's uplift is a difference of two predictions, f(x, 1) - f(x, 0), and TreeExplainer explains a single model output. So the project fits an LGBM surrogate to that uplift and explains the surrogate. Its fidelity is measured on test rows (R² 0.998), so the explanation describes the real model.

**Q: Hillstrom A womens has p = 0.048. Why do you say A has no heterogeneity?**
A: Because seven variables were tested, and Holm multiplies the smallest p by 7, giving 0.334. One raw p just under 0.05 out of seven tests is what chance alone would often produce.

**Q: Your product shows 1.1% sleeping dogs. Are they real?**
A: Probably not as a group. The calibration shows the customers with the lowest predicted uplift actually measured about +1.2 pp in held-out data (bottom decile 1.21 pp), so the label marks "least likely to benefit", not proven harm.

## Self-test

1. Hillstrom B / visit, womens = 0: treated n = 9,622, rate 0.110892; control n = 9,638, rate 0.099813. Compute the uplift, its standard error and its 95% CI by hand.
2. Why can both `mens` and `womens` be flagged by Cochran's Q on Hillstrom B, while SHAP gives mens only a small importance?
3. What does a surrogate R² of 0.998 guarantee, and what does it not guarantee?
