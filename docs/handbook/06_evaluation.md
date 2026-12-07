# 06. Evaluation

[Chapter 5](05_models.md) built six ways to score customers. This chapter is about judging those scores. It covers why the usual metrics (accuracy, AUC) cannot do the job, what the project uses instead (Qini curve and coefficient, AUUC, uplift@k, decile tables, bootstrap bands), and how tied scores are handled. It also covers the one real metric bug the project had: the tie-break bug in the top-k metrics, how it was found and fixed, and why the main verdicts did not change.

The statistics that turn many seeds into a verdict (corrected t-test, Holm) are in [Chapter 7](07_statistics.md). The rupee profit curves built on top of these metrics are in [Chapter 10](10_business.md).

---

## 1. Why accuracy and AUC fail for uplift

**Intuition.** To grade a "who will buy" model you compare each prediction with what the customer did. To grade an uplift model you would need to know, for each customer, what they did with the e-mail **and** what they would have done without it. Nobody can see both. A customer is either in the treated group or the control group, never both.

**Precise statement.** For customer i the uplift is τ_i = Y_i(1) - Y_i(0) (the potential outcomes of [Chapter 2](02_causal_basics.md)). We observe only one of the two terms. So there is **no per-customer ground truth label** for uplift, and therefore no confusion matrix, no accuracy, no per-row AUC.

**What goes wrong if you use AUC anyway.** AUC on the visit label measures how well a model predicts **who visits**. That rewards the naive model for finding "sure things" (people who visit anyway), which is exactly what uplift modelling tries to avoid.

**Tiny example (the toy customers of [Chapter 5](05_models.md)).** The naive model gave group R (recent buyers) score 1.0 and group L score 0.33. All three R customers visited, so on the visit label the naive model looks excellent. But R's uplift is 0: contacting them changed nothing. A high visit-AUC here means "good at finding people we did not need to e-mail".

**What we can do instead.** Uplift can be measured for a **group**, because randomisation makes the treated and control parts of any group comparable. Every metric below has the same shape: sort customers by the model's score, take a group (the top n, or a decile), and compare the treated rows' outcomes with the control rows' outcomes inside that group.

**In code.** The project never computes accuracy or AUC for uplift models (there is no `roc_auc` call in `src/`). All metrics are written from scratch in `src/metrics.py` and cross-checked against scikit-uplift (section 10).

---

## 2. The toy data set for this chapter

**Toy example (made-up numbers).** Ten customers, already sorted by a model's score (highest first). Rows 7 and 8 have the **same score** on purpose, to show how ties work.

| Rank | Score | Treated t | Visited y |
|---|---|---|---|
| 1 | 0.9 | 1 | 1 |
| 2 | 0.8 | 0 | 0 |
| 3 | 0.7 | 1 | 1 |
| 4 | 0.6 | 1 | 0 |
| 5 | 0.5 | 0 | 1 |
| 6 | 0.4 | 0 | 0 |
| 7 | 0.3 | 1 | 1 |
| 8 | 0.3 | 0 | 1 |
| 9 | 0.2 | 1 | 0 |
| 10 | 0.1 | 0 | 0 |

Totals: 5 treated (ranks 1, 3, 4, 7, 9) with 3 visits; 5 control (2, 5, 6, 8, 10) with 2 visits. Overall treated rate 0.6, control rate 0.4, ATE = 0.2.

Every number computed by hand below was checked against `src/metrics.py` in the project venv.

---

## 3. The Qini curve

**Intuition.** Walk down the ranked list. After each customer, ask: "if I had e-mailed only the people so far, how many **extra** visits would I have caused?" Plot that against how many people you have e-mailed. A good model rises steeply at first (it finds the persuadables early) and flattens later.

**Definition.** After targeting the top n customers, let N_t(n) and N_c(n) be the numbers of treated and control rows among them, and Y_t(n), Y_c(n) the sums of their outcomes. Then

Qini(n) = Y_t(n) - Y_c(n) · N_t(n) / N_c(n)

Read it as: treated visits, minus the visits the treated rows **would have had anyway**. The second term scales the control group's visits up to the size of the treated group. (Formula as in the docstring of `src/metrics.py`, following scikit-uplift 0.5.1.)

**Hand computation on the toy.** Ties are grouped (section 6), so ranks 7 and 8 produce one point at n = 8, not two.

| n | N_t | N_c | Y_t | Y_c | Qini(n) = Y_t - Y_c · N_t / N_c |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 (start at the origin) |
| 1 | 1 | 0 | 1 | 0 | 1 - 0 = 1 (N_c = 0, so the ratio is taken as 0) |
| 2 | 1 | 1 | 1 | 0 | 1 - 0 × 1/1 = 1 |
| 3 | 2 | 1 | 2 | 0 | 2 - 0 = 2 |
| 4 | 3 | 1 | 2 | 0 | 2 - 0 = 2 |
| 5 | 3 | 2 | 2 | 1 | 2 - 1 × 3/2 = 0.5 |
| 6 | 3 | 3 | 2 | 1 | 2 - 1 × 3/3 = 1 |
| 8 | 4 | 4 | 3 | 2 | 3 - 2 × 4/4 = 1 |
| 9 | 5 | 4 | 3 | 2 | 3 - 2 × 5/4 = 0.5 |
| 10 | 5 | 5 | 3 | 2 | 3 - 2 × 5/5 = 1 |

The curve's points are (0, 0), (1, 1), (2, 1), (3, 2), (4, 2), (5, 0.5), (6, 1), (8, 1), (9, 0.5), (10, 1). This is exactly what `src/metrics.py:qini_curve` returns for these inputs.

**The random line.** Targeting at random gains, on average, the same fraction of the final total as the fraction of people contacted. So random is the straight line from (0, 0) to the curve's end point (10, 1) (`src/metrics.py:random_curve`). Every model's curve ends at the same point, because at n = 10 everybody is targeted whatever the order (tested in `tests/test_metrics.py:test_curves_share_end_point`).

**Where it shows in our results.** On the seed-42 Hillstrom B / visit test set (8,539 customers) every curve ends at 194.2 incremental visits. At 30% of customers targeted the curves stand at 125.1 (causal forest), 120.4 (transformed outcome), 108.0 (T-learner), 107.3 (standard CT), 95.7 (S-learner) and 67.0 (naive) (source: reports/tables/qini_bands_hillstrom_b_visit.csv).

![Qini curves with bootstrap bands, Hillstrom B visit](../../reports/figures/qini_bands_hillstrom_b_visit.png)

The red naive curve hugs the dashed random line, while all five uplift curves bow well above it. The shaded areas are the bootstrap bands of section 9.

Note that the S-learner, the main result, is the **lowest** uplift curve at 30%. Its lead in area comes from the back half: at 60%, 70%, 80% and 90% it is the highest curve (189.3, 203.5, 207.6, 209.3 incremental visits) (source: reports/tables/qini_bands_hillstrom_b_visit.csv). The Qini coefficient rewards the whole curve, not one budget, which is why the profit chapter picks budgets separately.

---

## 4. The Qini coefficient

**Intuition.** One number for the whole curve: how much area the model gains over random, as a share of the most any model could gain.

**Definition.**

Qini coefficient = (area under model curve - area under random line) / (area under perfect curve - area under random line)

- 0 = no better than random, 1 = perfect, negative = worse than random.
- Areas use the trapezoid rule (join the points with straight lines): `src/metrics.py:_area_above_random` computes `np.trapezoid(v, x) - 0.5 * x[-1] * v[-1]`.
- The **perfect curve** comes from an "oracle" ordering that knows the answers: treated visitors first, everybody who did not visit next, control visitors last (`src/metrics.py:_oracle_score` gives scores +1, 0, -1; `src/metrics.py:perfect_qini_curve`). This is scikit-uplift's `negative_effect=True` definition.

**Hand computation on the toy.**

*Model area.* Trapezoids between consecutive points, width × (left + right) / 2:

| From to | Width | Heights | Area |
|---|---|---|---|
| 0 to 1 | 1 | 0, 1 | 0.5 |
| 1 to 2 | 1 | 1, 1 | 1.0 |
| 2 to 3 | 1 | 1, 2 | 1.5 |
| 3 to 4 | 1 | 2, 2 | 2.0 |
| 4 to 5 | 1 | 2, 0.5 | 1.25 |
| 5 to 6 | 1 | 0.5, 1 | 0.75 |
| 6 to 8 | 2 | 1, 1 | 2.0 |
| 8 to 9 | 1 | 1, 0.5 | 0.75 |
| 9 to 10 | 1 | 0.5, 1 | 0.75 |
| **Total** | | | **10.5** |

Random triangle: 0.5 × 10 × 1 = 5. Model area above random = 10.5 - 5 = **5.5**.

*Perfect area.* The oracle puts the three treated visitors (ranks 1, 3, 7) first with score +1, the five non-visitors (2, 4, 6, 9, 10) next with score 0, and the two control visitors (5, 8) last with score -1. With ties grouped:
- after the +1 block (n = 3): N_t 3, N_c 0, Y_t 3, Y_c 0, so Qini = 3;
- after the 0 block (n = 8): N_t 5, N_c 3, Y_t 3, Y_c 0, so Qini = 3;
- after the -1 block (n = 10): N_t 5, N_c 5, Y_t 3, Y_c 2, so Qini = 3 - 2 = 1.

Points (0, 0), (3, 3), (8, 3), (10, 1). Area = 3 × 3/2 + 5 × 3 + 2 × (3 + 1)/2 = 4.5 + 15 + 4 = 23.5. Above random: 23.5 - 5 = **18.5**.

*Coefficient.* 5.5 / 18.5 = **0.297**. `src/metrics.py:qini_coef` returns 0.29730, and scikit-uplift's `qini_auc_score` gives the same.

**Why the real numbers look small.** The perfect curve assumes we know every outcome, which no model can. In this project the uplift models' visit coefficients run from about 0.06 to 0.09 on Hillstrom B and Criteo (table below). What matters is the comparison with naive and random on the same rows.

**In our results.**

| Dataset / outcome | Seeds | Random | Naive | T | S | CT transformed | CT standard | Causal forest |
|---|---|---|---|---|---|---|---|---|
| Hillstrom B / visit | 30 | -0.0001 | 0.0171 | 0.0606 | **0.0661** | 0.0607 | 0.0575 | 0.0593 |
| Hillstrom A / visit | 30 | 0.0024 | **0.0277** | 0.0077 | 0.0151 | 0.0049 | -0.0020 | 0.0090 |
| Criteo / visit | 5 | 0.0011 | 0.0821 | 0.0821 | **0.0880** | 0.0819 | not run | 0.0868 |
| Criteo / conversion | 5 | 0.0158 | **0.1950** | 0.1453 | 0.1926 | 0.1484 | not run | 0.1822 |

(sources: reports/tables/master_results_30seed.csv for Hillstrom, reports/tables/master_results.csv for Criteo; means over seeds, best per row in bold)

The Qini coefficient is the **only** metric the verdicts use: the pre-registered test compares each model's Qini with naive's, seed by seed (`src/evaluate.py:vs_naive_table`; [Chapter 7](07_statistics.md)).

---

## 5. AUUC and uplift@k

### AUUC (area under the uplift curve)

**Intuition.** Same idea as Qini, but the curve measures "difference in response **rates** times number targeted", which counts the effect over everyone targeted, not just the treated ones.

**Definition.**

Uplift(n) = (Y_t(n) / N_t(n) - Y_c(n) / N_c(n)) · n

AUUC = (area under uplift curve - random) / (area under perfect uplift curve - random), the same scaling as the Qini coefficient (`src/metrics.py:uplift_curve`, `src/metrics.py:auuc`, `src/metrics.py:perfect_uplift_curve`).

**Toy.** The uplift curve points are (1, 1), (2, 2), (3, 3), (4, 2.67), (5, 0.83), (6, 2), (8, 2), (9, 0.9), (10, 2). Check one: at n = 4, (2/3 - 0/1) × 4 = 2.67. It ends at 2 = ATE 0.2 × 10 customers. The perfect uplift curve uses scikit-uplift's construction, so it is not worked by hand here; the code gives AUUC = 0.289.

**In our results.** Hillstrom B / visit, 30 seeds: S-learner 0.0304, naive 0.0081 (source: reports/tables/master_results_30seed.csv). Criteo / visit, 5 seeds: S-learner 0.0345, naive 0.0323 (source: reports/tables/master_results.csv). The ordering of models by AUUC matches the ordering by Qini in these rows; AUUC is reported, not tested.

### uplift@k

**Intuition.** "If I e-mail only my top k%, how much higher is the visit rate among the treated than among the control people in that slice?"

**Definition.** Take the top n = floor(k × N) rows. uplift@k = Y_t / N_t - Y_c / N_c among them (scikit-uplift's `strategy="overall"`). The project reports k = 10%, 20% and 30% (`src/config.py:UPLIFT_AT_K`, `src/metrics.py:uplift_at_k`).

**Toy, k = 30%.** n = 3: ranks 1, 2, 3. Treated rows 1 and 3, both visited: rate 2/2 = 1. Control row 2, did not visit: rate 0/1 = 0. uplift@30% = **1.0**.

**Toy, k = 70%.** n = 7, which cuts **through** the tie at ranks 7 and 8. That case needs section 6.

**In our results.**
- Hillstrom B / visit, 30 seeds, uplift@10%: S-learner 0.0822, naive 0.0578, random 0.0410 (source: reports/tables/master_results_30seed.csv). The S-learner's top 10% gain about 8.2 points of visit rate from the e-mail.
- Criteo / visit, 5 seeds, uplift@10%: causal forest 0.0621, S-learner 0.0617, naive 0.0511, random 0.0101 (source: reports/tables/master_results.csv).

---

## 6. Ties: how they are handled

**Why ties matter.** Rows with the same score have no meaningful order. Any metric that depends on "which of the tied rows came first" depends on an accident, usually the order of rows in the file.

**Rule 1: the Qini and uplift curves group ties.** `src/metrics.py:_cumulative` with `group_ties=True` emits a curve point only at the **end** of each block of tied scores (it finds them with `np.diff(score) != 0`). Inside a block the curve is a straight line from the block's start point to its end point, and the trapezoid area uses that line. In the toy, the point at n = 7 is skipped and the curve goes straight from (6, 1) to (8, 1).

Without grouping, n = 7 would depend on order:
- if rank 7 (treated visitor) came first: N_t 4, N_c 3, Y_t 3, Y_c 1, so Qini = 3 - 1 × 4/3 = 1.67;
- if rank 8 (control visitor) came first: N_t 3, N_c 4, Y_t 2, Y_c 2, so Qini = 2 - 2 × 3/4 = 0.5.

Grouping removes that arbitrary choice.

**Rule 2: top-k metrics use expected cumulative sums.** For uplift@k, decile tables and the profit curve, a cut at n rows may land inside a tie block. Since the order inside the block is arbitrary, the project takes the **expected** running totals if the block were in random order. If a block has B rows of which T are treated and you take j of them, you expect j × T / B treated rows, and likewise for the outcome sums. That is a straight line between the totals at the block's start and end, so `src/metrics.py:_expected_cumsums` computes it exactly with `np.interp` between the block boundaries. It returns fractional counts (for example 3.5 treated rows).

**Toy, k = 70% (n = 7).** The top 6 rows hold N_t 3, Y_t 2, N_c 3, Y_c 1. We need 1 more row from the 2-row tie block {rank 7: treated visitor, rank 8: control visitor}. Expected contribution: half of each.
- N_t = 3.5, Y_t = 2.5, N_c = 3.5, Y_c = 1.5.
- uplift@70% = 2.5/3.5 - 1.5/3.5 = 1/3.5 = **0.286**.

What file-order tie-breaking gives instead: the sort used (`src/metrics.py:_desc_order`, a stable ascending sort, reversed, identical to scikit-uplift) puts the **later** of two tied rows first. So rank 8, the control visitor, is taken whole:
- N_t 3, Y_t 2, N_c 4, Y_c 2, so uplift@70% = 2/3 - 2/4 = **0.167**.

scikit-uplift's `src/metrics.py:uplift_at_k` on these ten rows returns exactly 0.167; the project's fixed `src/metrics.py:uplift_at_k` returns 0.286.

One nuance for the viva: the fix averages the **sums** and then divides. The average of the two possible ratios would be (0.417 + 0.167)/2 = 0.292, slightly different. The sums are what can be computed exactly; the test below checks that the result is within 3% of a simulated random-order average.

---

## 7. The tie-break bug in the top-k metrics

### What it was

Before the fix, uplift@k, the decile tables and the profit curve took "the first n rows" after sorting by score. Rows with equal scores stayed in the order given by `src/metrics.py:_desc_order`, which is fixed by **file order**. When a tie block crossed the cut, which rows ended up inside the top n depended on where they sat in the data file (source: reports/preregistration_deviations.md; README.md section 4).

### Why it mattered for Criteo

Two things had to be true at once, and on Criteo both were.

1. **The file is not in random order.** The Criteo test rows, read in file order, start with long all-treated stretches and then a mostly-control one. Treated share by tenth of the seed-42 test set in file order: 1.000, 1.000, 1.000, 0.990, then 0.129, then 0.878, 0.909, 0.797, 0.973, 0.827. Visit rate also drifts, from 0.025 in the first tenths to 0.082 in the seventh (recomputed for this handbook from data/processed/predictions/s42/criteo.parquet, ordered by the `row` column). README.md describes it as "sorted by treatment and outcome". So taking part of a tie block in file order gave a heavily skewed treated/control mix.
2. **Some models produced huge tie blocks.** The transformed-outcome model gave one identical score to 37.3% of Criteo test customers for visit and 89.4% for conversion; for conversion the block starts right after the top 10.5% (same recomputation). Any budget from about 10% upward cut through that block.

The effect, re-created by re-running the old "first n rows" rule against the fixed `src/metrics.py:incremental_at_counts` on the seed-42 Criteo test set (recomputed for this handbook; the old rule is rebuilt as "sort with `src/metrics.py:_desc_order`, take the first n rows"):

| Ranking by `ct` conversion score, outcome conversion | Old rule | Fixed (expected sums) |
|---|---|---|
| Incremental conversions, top 30% | 395 | 940 |
| Incremental conversions, top 50% | 849 | 987 |
| Incremental conversions, top 70% | 1,487 | 1,023 |
| Incremental conversions, top 90% | 1,183 | 1,055 |

Under the old rule the estimate first falls far short (395 against 940 at 30%), then overshoots (1,487 at 70%) and drops again (1,183 at 90%), depending on which arm the file happened to put next inside the tie block. The fixed numbers rise smoothly. For models without big tie blocks the two rules agree: S-learner uplift@10% on Criteo / visit is 0.05864 both ways, naive 0.04909 both ways (same recomputation).

**Money impact.** Profit curves are built from `src/metrics.py:incremental_at_counts`. After the fix, the Criteo transformed-outcome model's validation-chosen plan is worth ₹363,437 on the test sets (5-seed mean, source: reports/tables/profit_summary.csv, ranked on visit, valued on conversion). The session transcript (Claude Code, 29 Oct 2026) records the pre-fix value as a spurious ₹599K. That old number is not stored in any repo file, so treat it as UNKNOWN in the repo (it would have come from an earlier version of reports/tables/profit_summary.csv).

### The fix

- New helper `src/metrics.py:_expected_cumsums` (section 6, rule 2). It finds the last row of each tie block, puts knots at the block boundaries, and interpolates the running sums of treated count, treated outcome, control outcome, their squares and the score.
- Changed to use it: `src/metrics.py:uplift_at_k`, `src/metrics.py:uplift_by_decile`, `src/metrics.py:incremental_at_counts` (and so `src/metrics.py:profit_curve`).
- Timing: `src/metrics.py` was changed at 17:44:24 on 29 Oct 2026, after the pre-registration at 17:30:14. It is listed as a deviation with its new sha256 (source: reports/preregistration_deviations.md).

### Why the Qini-based verdicts survived

The confirmatory test uses `src/metrics.py:qini_coef`, which calls `src/metrics.py:qini_curve` and `src/metrics.py:_cumulative` with tie grouping. Grouping already emitted points only at block ends, so file order inside a block never entered the Qini coefficient. None of the test functions (`src/metrics.py:qini_coef`, `src/metrics.py:qini_curve`, `src/metrics.py:_cumulative`, `src/metrics.py:corrected_resampled_ci`, `src/metrics.py:corrected_resampled_p`, `src/metrics.py:holm_adjust`, `src/evaluate.py:verdict`) was edited.

Evidence: after the edit, the 5-seed Hillstrom B / visit results recomputed from the saved predictions are identical to those reported before registration: S-learner ΔQini +0.0658, p raw 0.0104, p Holm 0.0519; the other four models p Holm 0.0542 (source: reports/preregistration_deviations.md). reports/tables/vs_naive.csv today shows the same values (S-learner mean_diff 0.065824, p_raw 0.010389, p_holm 0.051945; T-learner, both CTs and the forest p_holm 0.054152).

README.md section 8 sums it up: "uplift@k, deciles and profit numbers changed slightly on Hillstrom and materially for the Criteo transformed-outcome model. The Qini-based verdicts did not change."

### The test that guards it

`tests/test_metrics.py:test_ties_count_at_expected_value_under_random_order` (in test_metrics.py, not in the phase-8 tests):
- builds 600 rows **sorted by treatment** (300 treated then 300 control, like Criteo) with one tie block of 500 rows;
- checks that `src/metrics.py:incremental_at_counts` at k = 50, 200, 400, 600 matches the average over 3,000 random within-block orders (relative tolerance 3%);
- checks that **reversing the file** gives the same answer for `src/metrics.py:incremental_at_counts`, `uplift_at_k(0.5)` and every decile's observed uplift.

---

## 8. Decile tables

**Intuition.** Cut the ranked list into ten equal slices and measure the real uplift in each slice. A good uplift model shows a staircase: big uplift in decile 1, falling towards decile 10. It is the most readable check of whether the ranking means anything.

**Definition.** For each decile b (1 = highest scores): treated mean, control mean, observed uplift = treated mean - control mean, and a 95% interval ± 1.96 × SE, where

SE = sqrt(var_t / n_t + var_c / n_c), with each sample variance computed from sums as (Σy² - n · mean²) / (n - 1).

Bin edges are ceil(b × N / 10), so bins differ by at most one row. Ties across an edge use expected sums (section 6). Code: `src/metrics.py:uplift_by_decile`; plotted by `src/evaluate.py:plot_deciles`. Black bars mark negative observed uplift (possible sleeping dogs); hatched black means the whole interval is below 0.

**Toy (5 bins of 2, so it fits).** With `n_bins=5` the toy's top bin (ranks 1, 2) has one treated visitor and one control non-visitor, so observed uplift 1 - 0 = 1.0. Bins 2 and 3 contain only one arm each, so their uplift is undefined (NaN). That is why tiny groups are useless and why real decile tables need thousands of rows.

**In our results: Hillstrom B / visit, seed 42** (source: reports/tables/deciles_all.csv; about 854 customers per decile):

| Decile | S-learner observed uplift [95% CI] | Naive observed uplift [95% CI] |
|---|---|---|
| 1 | 0.081 [0.030, 0.132] | 0.051 [-0.004, 0.106] |
| 2 | 0.076 [0.026, 0.126] | 0.073 [0.021, 0.125] |
| 3 | 0.073 [0.027, 0.119] | 0.034 [-0.015, 0.084] |
| 4 | 0.081 [0.038, 0.125] | 0.029 [-0.019, 0.078] |
| 5 | 0.115 [0.069, 0.161] | 0.022 [-0.023, 0.068] |
| 6 | 0.024 [-0.017, 0.065] | 0.017 [-0.025, 0.059] |
| 7 | 0.033 [-0.004, 0.071] | 0.018 [-0.024, 0.060] |
| 8 | 0.010 [-0.030, 0.050] | 0.084 [0.045, 0.124] |
| 9 | 0.003 [-0.035, 0.041] | 0.075 [0.040, 0.111] |
| 10 | -0.035 [-0.085, 0.015] | 0.050 [0.023, 0.078] |

The S-learner puts the clear uplift in its top five deciles and near zero below. The naive model's ranking is close to useless for uplift: some of its biggest uplifts sit in deciles 8 to 10, among customers it thought least likely to visit.

Fractional counts appear where a decile edge cut a tie block: S-learner decile 4 has 436.33 treated rows (same file).

**Criteo / visit, seed 42.**

![Uplift by decile, Criteo visit](../../reports/figures/deciles_criteo_visit.png)

Every model has nearly all its uplift in decile 1 (S-learner 0.0586, transformed outcome 0.0594) and almost nothing below decile 2 (source: reports/tables/deciles_all.csv). For the transformed-outcome model, deciles 8 and 9 have **identical** numbers (71,202.59 treated rows, uplift 0.0002 each): both sit inside its 37% tie block, and expected sums give every part of a tie block the same mix. That identical pair is what the fix looks like in a table.

The Hillstrom B panels are in [deciles_hillstrom_b_visit.png](../../reports/figures/deciles_hillstrom_b_visit.png).

---

## 9. Bootstrap bands (seed 42)

**Intuition.** The test set is one sample. If we had drawn a slightly different test set, how much would the curve wobble?

**Definition.** `src/metrics.py:bootstrap_qini_bands` draws 200 resamples (`src/config.py:N_BOOTSTRAP`) of the test rows with replacement, recomputes every model's Qini curve and coefficient on the **same** resamples, and takes the 2.5th and 97.5th percentiles. Curves are put on a common grid of 0-100% with `src/metrics.py:qini_on_grid`. Models are **not** refitted, so this measures test-set noise only; seed-to-seed variation is handled in [Chapter 7](07_statistics.md).

**In our results** (source: reports/tables/bootstrap_qini_s42.csv):
- Hillstrom B / visit: S-learner 0.0865 [0.0517, 0.1249]; naive -0.0082 [-0.0334, 0.0269]. The intervals do not overlap.
- Criteo / visit: causal forest 0.0958 [0.0837, 0.1064]; S-learner 0.0862 [0.0734, 0.0994]; naive 0.0795 [0.0676, 0.0924]. These overlap.
- reports/phase5_summary.md lists, per dataset, which uplift models' bands overlap naive's.

Figures: [qini_bands_criteo_visit.png](../../reports/figures/qini_bands_criteo_visit.png), [qini_bands_hillstrom_a_visit.png](../../reports/figures/qini_bands_hillstrom_a_visit.png), and the others named `qini_bands_<dataset>_<outcome>.png` in reports/figures/.

---

## 10. Cross-check against scikit-uplift

The metrics are home-made (so they also work on continuous spend), and the tests prove they match the standard library on binary outcomes (`tests/test_metrics.py`):

| Test | What it checks |
|---|---|
| `tests/test_metrics.py:test_matches_sklift` | On 4,000 synthetic rows (3 seeds) with untied scores: `src/metrics.py:qini_coef` and `src/metrics.py:auuc` equal sklift's to 1e-9, `src/metrics.py:uplift_at_k` at 10/20/30% equal to 1e-12, Qini curve points identical |
| `tests/test_metrics.py:test_ties_match_sklift` | Scores rounded to 1 decimal (many ties): `src/metrics.py:qini_coef` still equals sklift's. Only the Qini coefficient is compared, because uplift@k now **deliberately** differs from sklift on ties (toy section 6: 0.286 vs 0.167) |
| `tests/test_metrics.py:test_perfect_and_random` | The oracle score gives Qini 1.0; a constant score (one big tie) gives exactly 0 |
| `tests/test_metrics.py:test_curves_share_end_point` | All orderings end at the same point, binary and continuous |
| `tests/test_metrics.py:test_profit_equal_at_full_budget` | At 100% budget every strategy's profit equals ATE × N × value - N × cost |
| `tests/test_metrics.py:test_decile_table_shape` | 10 rows, sizes add up, decile 1 uplift above decile 10 for an informative score |
| `tests/test_metrics.py:test_ties_count_at_expected_value_under_random_order` | The tie fix (section 7) |

The bootstrap bands have their own check in `tests/test_phase5.py:test_bootstrap_band_width_positive`.

---

## 11. Code walkthrough

```mermaid
flowchart LR
    A["trained artifacts models/s seed"] --> B["predict_split: score TEST rows + seeded random score"]
    B --> C["data/processed/predictions/s seed/dataset.parquet"]
    C --> D["seed_metrics: qini_coef, auuc, uplift_at_k, uplift_by_decile"]
    D --> E["seed_results.csv, deciles_all.csv"]
    E --> F["master_table: mean and std over seeds"]
    E --> G["vs_naive_table: paired Qini diffs, corrected t, Holm"]
    C --> H["seed 42: bootstrap_qini_bands, plot_bands, plot_deciles, overlap_rows"]
    F --> I["master_results.csv / _30seed.csv"]
    G --> J["vs_naive.csv / _30seed.csv"]
    H --> K["qini_bands_*.csv/png, bootstrap_qini_s42.csv, deciles_*.png, overlap.csv"]
```

**`src/metrics.py` (all functions take y, score, treatment).**
- `src/metrics.py:_as_arrays` validates lengths and that treatment is 0/1.
- `src/metrics.py:_desc_order` is the stable-sort-reversed ordering shared with sklift.
- `src/metrics.py:_cumulative` gives running counts, grouped at tie-block ends; `src/metrics.py:_expected_cumsums` gives tie-safe running sums at any cut.
- `src/metrics.py:_safe_div` returns 0 where the denominator is 0 (sklift's convention, used at n = 1 in the toy); `src/metrics.py:_start_at_origin` prepends (0, 0).
- Curves: `src/metrics.py:qini_curve`, `src/metrics.py:uplift_curve`, `src/metrics.py:perfect_qini_curve`, `src/metrics.py:perfect_uplift_curve`, `src/metrics.py:random_curve`.
- Scalars: `src/metrics.py:qini_coef`, `src/metrics.py:auuc`, `src/metrics.py:uplift_at_k`, `src/metrics.py:overall_ate`.
- Tables and bands: `src/metrics.py:uplift_by_decile`, `src/metrics.py:qini_on_grid`, `src/metrics.py:bootstrap_qini_bands`.
- Statistics (used by [Chapter 7](07_statistics.md)): `src/metrics.py:corrected_resampled_ci`, `src/metrics.py:corrected_resampled_p`, `src/metrics.py:holm_adjust`.
- Profit (used by [Chapter 10](10_business.md)): `src/metrics.py:incremental_at_counts`, `src/metrics.py:profit_curve`.

**`src/evaluate.py`, the only module that reads test rows.**
- `src/evaluate.py:predict_split` loads one seed's test (or, with `--score-val`, validation) rows, refuses artifacts trained on another split (`src/evaluate.py:_guarded_load`), encodes with that split's train-fitted encoder, adds a seeded **random** score so random targeting goes through the same metrics, and saves `<model>__<outcome>` columns to parquet.
- `src/evaluate.py:eval_models` is "random" plus `src/config.py:models_for`.
- `src/evaluate.py:seed_metrics` computes one row of metrics and one decile table per seed, dataset, outcome and model.
- `src/evaluate.py:master_table` gives mean ± std over seeds; `src/evaluate.py:main` writes the 5-seed tables from seeds 42-46 for every dataset, and the 30-seed tables only for Hillstrom once all 30 seeds exist.
- `src/evaluate.py:vs_naive_table`, `src/evaluate.py:verdict` and `src/evaluate.py:tier` turn Qini differences into words (explained in [Chapter 7](07_statistics.md)).
- `src/evaluate.py:plot_bands`, `src/evaluate.py:plot_deciles` and `src/evaluate.py:overlap_rows` produce the seed-42 figures and the Spearman overlap table.

## In 3 sentences

Uplift cannot be graded customer by customer, because each person is seen either treated or untreated, never both, so accuracy and AUC are replaced by group comparisons along the model's ranking: the Qini curve, its normalised area (the Qini coefficient, which drives every verdict), AUUC, uplift@k and decile tables. Tied scores have no real order, so the Qini curve emits points only at the end of each tie block, and since the Phase 8 fix the top-k metrics use expected cumulative sums (`src/metrics.py:_expected_cumsums`) instead of file order. The fix mattered because the Criteo file is grouped by treatment and the transformed-outcome model tied 37% to 89% of customers, which had distorted uplift@k, deciles and profit; the Qini-based verdicts were never affected and the recomputed numbers match those reported before registration.

## Viva traps

**Q: Your Qini coefficients are around 0.06 to 0.09. Isn't that terrible?**
A: No. The coefficient is scaled by a perfect curve that knows every customer's outcome, which no model can reach. What matters is the comparison on the same rows: on Hillstrom B / visit the S-learner's 30-seed mean is 0.0661 against naive's 0.0171 and random's -0.0001.

**Q: Your metric code disagrees with scikit-uplift. Doesn't that mean it's wrong?**
A: It agrees to 1e-9 (Qini, AUUC) and 1e-12 (uplift@k) on untied scores, and on the Qini coefficient even with ties. It differs only for uplift@k cuts inside a tie block, on purpose: sklift takes tied rows in file order, the project takes their expected value. On the 10-customer toy that is 0.167 (sklift) vs 0.286 (project).

**Q: You changed metrics.py after pre-registering. Why should anyone trust the 30-seed result?**
A: The change touched only uplift@k, deciles and the profit helper. The registered test uses `src/metrics.py:qini_coef`, the corrected t-test, Holm and `src/evaluate.py:verdict`, none of which was edited. The 5-seed Hillstrom B / visit numbers recomputed after the edit are identical to the ones reported before registration (S-learner p Holm 0.0519). The change and its sha256 are disclosed in reports/preregistration_deviations.md.

**Q: Why not just add a tiny random number to break ties?**
A: That makes the result depend on a random seed, and different seeds give different uplift@k values. The project's rule computes the exact expected running totals under a random order inside the tie block, then computes the metric from those totals. It needs no seed and does not depend on file order (the reversal test proves that).

## Self-test

1. On the 10-customer toy, compute Qini(5) and Qini(9) by hand and explain why the curve has no point at n = 7.
2. Explain in two sentences why the tie-break bug distorted Criteo's transformed-outcome numbers much more than its S-learner numbers.
3. What does a decile table show that a single Qini coefficient hides? Use the Hillstrom B naive deciles in your answer.
