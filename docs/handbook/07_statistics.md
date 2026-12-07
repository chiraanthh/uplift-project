# 07. Statistics: how a "win" becomes a claim

This chapter explains every statistical step between "the S-learner got a higher Qini than naive" and "the S-learner is significantly better than naive". It is the chapter an examiner will probe hardest, because it decides which results you are allowed to call real.

The Qini coefficient itself (what it measures, how it is computed) is in [Chapter 6](06_evaluation.md). Here we take it as given: one number per model per test set, higher is better, 0 means no better than random.

The pipeline, start to finish:

```mermaid
flowchart TD
    A[Seed s: stratified 60/20/20 split<br/>src/split.py:make_split] --> B[Tune on validation, train on train<br/>src/train.py]
    B --> C[Score the test rows once<br/>src/evaluate.py:predict_split]
    C --> D[Qini per model on that test set<br/>src/metrics.py:qini_coef]
    D --> E[Paired difference per seed<br/>d_s = Qini model - Qini naive]
    E --> F{Repeat for k seeds<br/>k = 5, later 30}
    F --> G[Corrected resampled t-test<br/>src/metrics.py:corrected_resampled_ci and corrected_resampled_p]
    G --> H[Holm across the uplift models of one dataset/outcome<br/>src/metrics.py:holm_adjust]
    H --> I[Verdict and tier<br/>src/evaluate.py:verdict, src/evaluate.py:tier]
    I --> J[reports/tables/vs_naive.csv and vs_naive_30seed.csv]
```

---

## 1. Why one split is not enough

**Intuition.** Judging a model on one test set is like judging a batsman on one innings. A great player can score 5, a weak one can score 80. You need many innings, and you need to compare players on the same pitches.

**Definition.** A *repeated random split* evaluation draws a fresh train/validation/test partition for each *seed*, redoes the whole modelling pipeline on it, and records the test metric. The seeds here are 42 to 46 (5 splits) for every dataset, and 42 to 71 (30 splits) for Hillstrom only (source: src/config.py, `EVAL_SEEDS` and `EXTENDED_SEEDS`). Each split is 60% train, 20% validation, 20% test (source: src/config.py, `SPLIT_RATIOS = (0.6, 0.2, 0.2)`), stratified on treatment x outcome so every test set has the same mix of treated/control and visitors/non-visitors (`src/split.py:strat_key`, `src/split.py:make_split`).

For every seed, every model is re-tuned on that seed's validation rows, retrained on its train rows and scored once on its test rows (source: reports/phase5_summary.md, "How to read this").

**How noisy is one split? Our real numbers.** Hillstrom B / visit, the per-seed Qini coefficients (source: reports/tables/seed_results.csv):

| quantity over the 30 seeds | smallest | largest |
|---|---|---|
| S-learner Qini | 0.0291 (seed 60) | 0.0966 (seed 55) |
| Naive Qini | -0.0095 (seed 52) | 0.0466 (seed 54) |
| S-learner minus naive | 0.0131 (seed 61) | 0.0947 (seed 42) |

So if you had only run seed 42 you would report a gap of 0.095. If you had only run seed 61 you would report 0.013, seven times smaller. Neither is "the" answer. The mean over 30 seeds is 0.0490 (source: reports/tables/vs_naive_30seed.csv).

**Why paired differences.** On each seed the S-learner and the naive model are scored on the *same* test rows. Some test sets are just "easy" (both models score high) and some are "hard". Subtracting cancels that shared difficulty. In the table above, the S-learner Qini moves over a range of about 0.068, but the *difference* is always positive. That is why the test below works on the differences d_s, not on the two Qini columns separately.

**Where in code.** `src/evaluate.py:vs_naive_table` pivots `seed_results.csv` to one row per seed and one column per model, then computes `d = q[name] - q["naive"]` for each uplift model.

---

## 2. The ordinary t-test, and why it is wrong here

**The tempting approach.** You have k differences d_1 ... d_k. Compute their mean d̄ and sample standard deviation s. Then

- standard error (naive) = s / sqrt(k)
- t = d̄ / SE, compared with a t distribution with k - 1 degrees of freedom.

This assumes the k differences are *independent* draws. They are not.

**Why they are not independent: overlapping training sets.** Each split puts a random 60% of customers in train. Pick any customer who is in seed 42's train set: the chance they are also in seed 43's train set is 60%. So any two training sets share roughly 60% of their rows, and any two test sets share roughly 20% of theirs. Two models trained on mostly the same rows make mostly the same mistakes, so their Qini results move together. The k numbers are positively correlated.

**Analogy.** If you ask 30 people their opinion, but 18 of every 30 are the same people asked again, you do not really have 30 independent opinions. The plain t-test counts every repeat as fresh evidence and becomes overconfident: the interval is too narrow and the p-value too small.

---

## 3. The Nadeau-Bengio corrected resampled t-test

**Definition.** Nadeau and Bengio (2003) proposed inflating the variance to account for the overlap. With k splits, n_train training rows and n_test test rows per split:

```
SE_corrected = sqrt( s^2 * (1/k + n_test/n_train) )
t            = d̄ / SE_corrected,   with k - 1 degrees of freedom
95% CI       = d̄ ± t_crit(0.975, k - 1) * SE_corrected
p (two-sided) = 2 * P(T_{k-1} > |t|)
```

Compare with the plain version, where the bracket is just `1/k`. The correction adds `n_test/n_train`.

**Where the extra term comes from (one paragraph, worth knowing for the viva).** If k results each have variance σ² and every pair has correlation ρ, the variance of their mean is σ²(ρ + (1 - ρ)/k). The sample variance s² of correlated results does not estimate σ², it estimates σ²(1 - ρ) (the shared part is invisible inside one batch of splits). Substituting gives Var(d̄) ≈ s² (1/k + ρ/(1 - ρ)). Nadeau and Bengio's heuristic is to set ρ ≈ n_test / (n_test + n_train), which makes ρ/(1 - ρ) = n_test/n_train. That is the whole formula. It is a heuristic, not an exact result, and it is widely used because it is simple and errs on the safe side.

**For our splits.** n_test/n_train = 0.2/0.6 = 1/3. The code passes the ratios, not the row counts, because only the ratio matters (source: `src/evaluate.py:vs_naive_table`, `n_train, n_test = config.SPLIT_RATIOS[0], config.SPLIT_RATIOS[2]`). The 20% validation rows are in neither term.

**The key consequence: more seeds help less than you would think.** The `1/3` does not shrink as k grows.

| k | bracket (1/k + 1/3) | plain bracket 1/k | corrected / plain variance | t_crit (95%) |
|---|---|---|---|---|
| 5 | 0.5333 | 0.2000 | 2.67x | 2.776 (4 df) |
| 30 | 0.3667 | 0.0333 | 11x | 2.045 (29 df) |
| infinite | 0.3333 | 0 | no limit | 1.960 |

Going from 5 to 30 seeds shrinks the corrected SE by only about 17% (sqrt(0.5333) = 0.730 to sqrt(0.3667) = 0.606). Most of the gain comes from the critical value dropping from 2.776 to 2.045. The pre-registration stated this in advance, so a non-significant 30-seed result was a real possibility (source: reports/preregistration.md, "Known limitation"). Even with infinitely many seeds, SE can never fall below s x sqrt(1/3) = 0.577 s.

### Worked example 1: Hillstrom B / visit, S-learner, 5 seeds (fully by hand)

The five differences, S-learner Qini minus naive Qini (source: reports/tables/seed_results.csv, seeds 42 to 46):

| seed | S-learner | naive | d |
|---|---|---|---|
| 42 | 0.08651 | -0.00822 | 0.09473 |
| 43 | 0.05642 | 0.01478 | 0.04164 |
| 44 | 0.09280 | 0.02636 | 0.06644 |
| 45 | 0.09304 | 0.02175 | 0.07130 |
| 46 | 0.06874 | 0.01373 | 0.05501 |

Step by step:

1. Mean: (0.09473 + 0.04164 + 0.06644 + 0.07130 + 0.05501) / 5 = 0.32912 / 5 = **0.065824**.
2. Deviations from the mean: +0.028906, -0.024184, +0.000616, +0.005476, -0.010814.
3. Squares: 0.00083556, 0.00058487, 0.00000038, 0.00002999, 0.00011694. Sum = 0.00156773.
4. Sample variance s² = 0.00156773 / (5 - 1) = **0.00039193** (s = 0.01980).
5. Corrected bracket: 1/5 + 1/3 = 0.53333.
6. Corrected variance: 0.00039193 x 0.53333 = 0.00020903. SE_corrected = sqrt(0.00020903) = **0.014458**.
7. t = 0.065824 / 0.014458 = **4.553**, with 4 degrees of freedom.
8. t_crit(0.975, 4) = 2.776. Half-width = 2.776 x 0.014458 = 0.04014. CI = 0.065824 ± 0.04014 = **[0.0257, 0.1060]**.
9. p = 2 x P(T_4 > 4.553) = **0.0104** (from a t table or `scipy.stats.t.sf`).

The repo says: mean ΔQini +0.0658, CI [+0.0257, +0.1060], p raw 0.0104 (source: reports/tables/vs_naive.csv, row hillstrom_b / visit / slearner, p_raw 0.010389). Our hand result matches to the rounding of the five inputs.

For comparison, the *uncorrected* test would give SE = sqrt(0.00039193 / 5) = 0.008854, t = 7.43, p ≈ 0.0017. The overlap correction moves p from about 0.002 to 0.010. That matters a lot once Holm multiplies it (section 5).

### Worked example 2: the same comparison with 30 seeds

From the 30 differences in reports/tables/seed_results.csv (seeds 42 to 71):

1. Mean d̄ = **0.049034**; sample standard deviation s = 0.019584, so s² = 0.00038355.
2. Corrected bracket: 1/30 + 1/3 = 0.36667.
3. Corrected variance: 0.00038355 x 0.36667 = 0.00014064. SE_corrected = **0.011859**.
4. t = 0.049034 / 0.011859 = **4.135**, with 29 degrees of freedom.
5. t_crit(0.975, 29) = 2.045. Half-width = 2.045 x 0.011859 = 0.02425. CI = **[0.0248, 0.0733]**.
6. p = 2 x P(T_29 > 4.135) = **0.000277**.

The repo says: +0.0490 [+0.0248, +0.0733], p raw 0.000277 (source: reports/tables/vs_naive_30seed.csv). Match.

Two things to notice:

- The 30-seed t (4.135) is actually *smaller* than the 5-seed t (4.553), because the mean gap shrank from 0.0658 to 0.0490. The p-value still fell from 0.010 to 0.0003, because 29 degrees of freedom make a t of 4.1 far more surprising than 4 degrees of freedom make a t of 4.6.
- The uncorrected 30-seed test would give SE = 0.003576 and t = 13.7, a ridiculous p of about 3e-14. This is the over-confidence the correction exists to prevent.

**Equivalence of CI and p.** Because both use the same SE and the same t distribution, p < 0.05 exactly when the 95% CI excludes 0. The code relies on this, and a test checks it (`tests/test_phase6.py`, `test_corrected_p_agrees_with_ci`). Another test checks the corrected CI is wider than the plain one (`tests/test_phase5.py`, `test_corrected_ci_is_wider_than_naive_t`).

**Where in code.** `src/metrics.py:corrected_resampled_ci` returns (mean, low, high). `src/metrics.py:corrected_resampled_p` returns the two-sided p. Both use `d.var(ddof=1)` (sample variance) and `scipy.stats.t` with `df = k - 1`. With k < 2 they return NaN, and `src/evaluate.py:verdict` then says "not testable".

---

## 4. Bootstrap bands: what they are and what they are not

**Intuition.** You have one test set of 8,539 customers. If you had drawn a different 8,539 from the same population, the Qini curve would wiggle. The bootstrap fakes "a different draw" by resampling the rows you have.

**Definition.** For seed 42 only, the code draws 200 resamples of the test rows *with replacement* (source: src/config.py, `N_BOOTSTRAP = 200`). On each resample it recomputes every model's Qini curve and Qini coefficient, with the models held fixed (no refitting). The 2.5th and 97.5th percentiles across the 200 resamples give the band. All models use the *same* resamples.

**Where in code.** `src/metrics.py:bootstrap_qini_bands` (curves on a 0 to 100% grid plus coefficients), called from `src/evaluate.py:main`; drawn by `src/evaluate.py:plot_bands`. Outputs: reports/tables/qini_bands_<dataset>_<outcome>.csv, reports/tables/bootstrap_qini_s42.csv, reports/figures/qini_bands_<dataset>_<outcome>.png.

**Our numbers (Hillstrom B / visit, seed 42).** S-learner Qini 0.0865 with bootstrap interval [0.0517, 0.1249]; naive -0.0082 with [-0.0334, 0.0269] (source: reports/tables/bootstrap_qini_s42.csv). The two intervals do not overlap, and reports/phase5_summary.md section 4 says "no uplift model's band overlaps naive's" for this pair.

![Qini curves with bootstrap bands, Hillstrom B / visit](../../reports/figures/qini_bands_hillstrom_b_visit.png)

**Why the bands are not confidence intervals over splits.**

| | Bootstrap band | Corrected resampled CI |
|---|---|---|
| Data used | one split (seed 42) | all k splits |
| What varies | which test rows are drawn | the whole split: train rows, tuning, model, test rows |
| Models refitted? | no | yes, per seed |
| Quantity | each model's own Qini (or curve point) | the paired difference model minus naive |
| Used for a verdict? | never | yes |

Three reasons this matters:

1. **It ignores training noise.** A different training set gives a different model. The bootstrap keeps the seed-42 model fixed, so it cannot see that source of variation at all.
2. **It is one split.** Seed 42 happened to be the S-learner's best gap of all 30 (0.0947, see section 1). A band drawn around a lucky split is still centred on a lucky split.
3. **Overlap of two bands is not a test.** Two separate 95% bands can overlap while the paired difference is clearly non-zero, and the reverse. The right object is the distribution of the difference, which is what the corrected t-test uses.

The project states this rule explicitly: "The seed-42 bands (200 resamples) show test-set sampling noise on one split only. They are not used for any verdict" (source: reports/phase5_summary.md), and README section 6 limitation 6 says "Bands are not CIs".

---

## 5. Multiple comparisons and Holm-Bonferroni

**Intuition.** Roll a die once: a 6 is a 1-in-6 surprise. Roll five dice and "at least one 6" is not surprising at all. Testing five models against naive is five dice rolls. If each has a 5% false-alarm rate, the chance that at least one gives a false "win" is much higher than 5%.

**The arithmetic (toy example, independent tests).** With 5 independent tests at α = 0.05 and no real effect anywhere, P(at least one false positive) = 1 - 0.95^5 = 1 - 0.774 = 22.6%. This is the *family-wise error rate* (FWER). Our five models are not independent (they rank customers similarly) so the true number is lower, but the direction of the problem is the same.

**Bonferroni.** Multiply every p by m (the number of tests) and compare with 0.05. Simple, always valid, but harsh.

**Holm-Bonferroni (step-down).** Same guarantee (FWER ≤ α under any dependence between tests), never less powerful than Bonferroni:

1. Sort the m raw p-values from smallest to largest: p(1) ≤ p(2) ≤ ... ≤ p(m).
2. Multiply the i-th smallest by (m - i + 1): the smallest by m, the next by m - 1, ..., the largest by 1.
3. Cap at 1, and make the sequence non-decreasing (each adjusted p is the running maximum of the ones before it). This keeps the order consistent: a model with a smaller raw p never ends up with a larger adjusted p.
4. Reject where adjusted p < α.

**The family.** In this project a family is "the uplift models of one dataset/outcome". Random is a sanity check, not a candidate, so it is left out. Family sizes therefore differ (source: `holm_family_size` column, reports/tables/vs_naive.csv):

| dataset / outcome | family members | m |
|---|---|---|
| Hillstrom A or B / visit or conversion | T, S, CT transformed outcome, CT standard 50/50, causal forest | 5 |
| Hillstrom A or B / spend | T, S, causal forest (class transformation needs a binary outcome) | 3 |
| Criteo / visit or conversion | T, S, CT transformed outcome, causal forest (standard CT assumes a 50/50 split, Criteo is 85/15) | 4 |

The rules for which models apply are in `src/config.py:models_for`.

### Worked example 3: Holm on our five Hillstrom B / visit p-values, 5 seeds

Raw p-values (source: reports/tables/vs_naive.csv):

| rank i | model | raw p | multiplier (5 - i + 1) | product | running max = Holm p |
|---|---|---|---|---|---|
| 1 | S-learner | 0.010389 | 5 | 0.051945 | **0.051945** |
| 2 | CT standard 50/50 | 0.013538 | 4 | 0.054152 | **0.054152** |
| 3 | T-learner | 0.013791 | 3 | 0.041373 | 0.054152 (running max) |
| 4 | CT transformed outcome | 0.023656 | 2 | 0.047312 | 0.054152 (running max) |
| 5 | causal forest | 0.024748 | 1 | 0.024748 | 0.054152 (running max) |

Repo values: p Holm 0.051945 for the S-learner and 0.054152 for the other four (source: reports/tables/vs_naive.csv). Match.

Look at rows 3 to 5. Their products (0.041, 0.047, 0.025) are all below 0.05, but the running maximum lifts them to 0.054. Holm stops at the first failure: once the smallest p (S-learner) fails at 0.052, nothing below it in the queue may pass. This is why all five were "marginal" at 5 seeds even though all five won on 5 of 5 seeds.

### Worked example 4: the same family with 30 seeds

Raw p-values (source: reports/tables/vs_naive_30seed.csv):

| rank i | model | raw p | multiplier | product | Holm p |
|---|---|---|---|---|---|
| 1 | S-learner | 0.0002771 | 5 | 0.0013856 | **0.0013856** |
| 2 | T-learner | 0.0007020 | 4 | 0.0028079 | **0.0028079** |
| 3 | causal forest | 0.0010986 | 3 | 0.0032958 | **0.0032958** |
| 4 | CT transformed outcome | 0.0013779 | 2 | 0.0027558 | 0.0032958 (running max) |
| 5 | CT standard 50/50 | 0.0026045 | 1 | 0.0026045 | 0.0032958 (running max) |

All five are below 0.05, so all five survive Holm. Repo: 0.001386, 0.002808, 0.003296, 0.003296, 0.003296. Match.

**Where in code.** `src/metrics.py:holm_adjust` (stable sort, running maximum, NaN entries ignored and not counted in m). It is tested against known values and against statsmodels (`tests/test_phase6.py`, `test_holm_on_known_p_values`, `test_holm_matches_statsmodels`).

**Honest caveat.** Holm is valid under any dependence but conservative when the tests are strongly correlated, as here (the five uplift models largely agree). That is why reports/phase5_summary.md says "marginal" means "consistent direction, not proven after correction", not "no effect".

---

## 6. Three tiers: significant, marginal, noise

**Intuition.** A traffic light. Green only if the result survives both the per-test check and the family check. Amber if it passes alone but not in company. Red (grey, really) if it does not even pass alone.

**Definition.** `src/evaluate.py:verdict` is "the ONLY place a significance word is chosen" (its docstring). `src/evaluate.py:tier` turns the sentence into a badge.

| raw 95% CI | Holm p | verdict text (start) | tier |
|---|---|---|---|
| fewer than 2 seeds | | "not testable" | not testable |
| includes 0 | any | "not significantly different from naive" | noise |
| excludes 0 | < 0.05 | "significantly better/worse than naive (survives Holm)" | significant |
| excludes 0 | ≥ 0.05 | "marginal: better/worse than naive before correction, not after Holm" | marginal |
| excludes 0 | NaN (random) | "significantly ... (uncorrected: random is outside the Holm family)" | baseline |

Direction comes from the sign of the CI: "better" if the lower bound is above 0, "worse" if the upper bound is below 0. A Holm p can never be smaller than its raw p, so "CI includes 0 but Holm p < 0.05" cannot happen.

**Examples from our tables.**

| tier | example | numbers | source |
|---|---|---|---|
| significant (better) | Hillstrom B / visit / S-learner, 30 seeds | +0.0490 [+0.0248, +0.0733], p Holm 0.00139 | vs_naive_30seed.csv |
| significant (worse) | Criteo / conversion / T-learner, 5 seeds | -0.0498 [-0.0689, -0.0306], p Holm 0.0079 | vs_naive.csv |
| marginal (better) | Hillstrom B / visit / S-learner, 5 seeds | +0.0658 [+0.0257, +0.1060], p Holm 0.0519 | vs_naive.csv |
| marginal (worse) | Hillstrom A / visit / CT standard 50/50, 30 seeds | -0.0297 [-0.0574, -0.0019], p Holm 0.185 | vs_naive_30seed.csv |
| noise | Hillstrom A / visit / S-learner, 30 seeds | -0.0127 [-0.0294, +0.0041] | vs_naive_30seed.csv |
| baseline | Hillstrom B / visit / random, 5 seeds | -0.0207 [-0.0412, -0.0001] | vs_naive.csv |

The tiers were fixed before the 30-seed run and were not changed after (source: reports/preregistration.md, "Tiers (unchanged)"). The rule is tested in `tests/test_phase5.py` (`test_verdict_rule`).

---

## 7. Pre-registration

**Intuition.** In pool you "call your shot": you name the pocket before you hit. If you only announce the pocket after the ball drops, nobody is impressed. Pre-registration is calling the shot for a statistical test.

**Definition.** A pre-registration is a written, time-stamped plan that fixes the hypotheses, data, test, multiple-comparison rule, α and decision rule *before* the data that will be tested exist.

**What ours fixed** (source: reports/preregistration.md):

- Registered 2026-10-29T17:30:14+0530, "before any split, model or result for seeds 47-71 existed".
- Pairs: Hillstrom B / visit (primary) and Hillstrom A / visit (secondary). Five uplift models each.
- H0: mean ΔQini over splits = 0; H1 two-sided.
- Seeds 42 to 71 (30), unchanged pipeline, each test set scored once.
- Statistic: corrected resampled t with se = sqrt(s² (1/30 + 0.2/0.6)), 29 df.
- Holm across the 5 uplift models per pair; random not in the family; α = 0.05; tiers unchanged.
- Conversion and spend: exploratory only. Criteo: stays at 5 seeds.
- Commitment: report the result "significant or not, including any model that becomes significantly *worse*", and "No further seeds will be added".
- Frozen code: sha256 of src/models.py, train.py, metrics.py, features.py, split.py, config.py, evaluate.py.

**How we prove it was written first.** There was no git repository at the time, so integrity rests on hashes. logs/preregistration.sha256 holds `ebb998a5f8079e3dba460deb477118ce41c7b6c58dcd6406b6c3e0a239d83b2b  reports/preregistration.md` and "registered 2026-10-29T17:30:14+0530". Re-hashing reports/preregistration.md while writing this handbook gives the same value, so the file is unchanged. A test also checks the order of events (`tests/test_phase8.py`, `test_preregistration_precedes_30_seed_results`). Training of seeds 47 to 71 started at 17:30:39, 25 seconds after registration (source: reports/preregistration_deviations.md).

Be honest in the viva: a hash in a log file you control proves the file has not changed since the hash was written, not *when* it was written. The time ordering rests on the log timestamps. A public timestamp (for example a git commit pushed at the time, or OSF) would be stronger. The only commit (f4598c1) is from 2026-11-01, after the fact.

---

## 8. The interim look and optional stopping

**Intuition.** Toss a fair coin, check after every toss whether heads are "significantly" ahead, and stop as soon as they are. If you are allowed to keep peeking, you will eventually see a "significant" run by chance. Peeking and stopping when you like the answer inflates the false-positive rate above 5%.

**What happened here.** The 5-seed result on Hillstrom B / visit was marginal: every uplift model won on 5 of 5 seeds, raw p 0.010 to 0.025, Holm p 0.052 to 0.054 (source: reports/preregistration.md, disclosure). *After* seeing that, the 30-seed extension was decided. That is a second look at the same question, and the pre-registration names it: "Adding seeds after seeing a marginal result is a form of optional stopping."

**What limits the damage** (all from reports/preregistration.md):

1. The new sample size (30) was fixed once, in advance. There is no "keep adding until it works".
2. The test, the family and α were fixed in advance.
3. The result had to be reported whatever it was.
4. No third look: "No further seeds will be added."

The first five seeds (42 to 46) are part of the 30, so the two looks share data. That is exactly why a correction for two looks is appropriate.

**The Bonferroni robustness check.** Treat the two looks as two tests of the same hypothesis and split α between them: each look gets α/2 = 0.025, which is the same as doubling every p-value and comparing with 0.05. The largest 30-seed Holm p on Hillstrom B / visit is 0.0033; doubled it is 0.0066, still below 0.05. So all five models stay significant under this conservative check (source: reports/preregistration_deviations.md, "Robustness note (not a re-test)"; values in reports/tables/vs_naive_30seed.csv: 0.003296 x 2 = 0.006592).

The deviations file is careful to call this "a conservative check only", and says "The registered verdict stands as registered." Bonferroni over looks is cruder than a proper group-sequential design (for example O'Brien-Fleming boundaries), but it is always valid and easy to explain.

**An extra check you can quote, computed for this handbook.** If you drop the five already-seen seeds and run the same functions (`src/metrics.py:corrected_resampled_ci`, `src/metrics.py:corrected_resampled_p`, `src/metrics.py:holm_adjust`) on seeds 47 to 71 only, from reports/tables/seed_results.csv, all five Hillstrom B / visit models still survive Holm: S-learner +0.0457 [+0.0228, +0.0685], 25/25 wins, raw p 0.00038, Holm p 0.0019; the largest Holm p of the five is 0.0051. This is *not* a pre-registered or reported analysis (and the 25 splits still overlap with the first 5, since all draw from the same customers), but it shows the 30-seed result does not lean on the seeds that triggered the extension.

**Regression to the mean, visible in our data.** The 5-seed S-learner gap was 0.0658, the 30-seed gap is 0.0490, and the 25 new seeds alone give 0.0457. The first five splits were on the lucky side. This is exactly the pattern you expect when you extend *because* an early result looked promising, and it is a good reason to trust the 30-seed number over the 5-seed one.

---

## 9. The deviations log

**Intuition.** A lab notebook entry that says "I changed X after the plan was written, here is why, and here is proof it did not touch the test".

**What it lists** (source: reports/preregistration_deviations.md):

| file | changed at | why |
|---|---|---|
| src/evaluate.py | 17:36:53 | reporting only: `--score-val` and the writer for the 30-seed tables; `verdict`, `tier`, `vs_naive_table` untouched |
| src/config.py | 17:40:53 | per-dataset contact-cost defaults (₹5 per e-mail, ₹0.2 per display impression); not used by training or the test |
| src/metrics.py | 17:44:24 | bug fix: tied scores at a top-k cut were broken in file order; changed `uplift_at_k`, `uplift_by_decile`, `incremental_at_counts`, new helper `_expected_cumsums` |

src/models.py, src/train.py, src/features.py and src/split.py still match their registered hashes. Re-hashing all seven frozen files while writing this handbook gives exactly the registered hash for those four and exactly the "new sha256" listed in the deviations file for the other three, so there are no unlisted changes.

**Why the metrics.py change does not affect the verdict.** The confirmatory statistic uses `src/metrics.py:qini_coef` (which already grouped ties), then `src/metrics.py:corrected_resampled_ci`, `src/metrics.py:corrected_resampled_p`, `src/metrics.py:holm_adjust` and `src/evaluate.py:verdict`. None of these was edited. Evidence in the file: after the edits, the 5-seed Hillstrom B / visit numbers recomputed from saved predictions are identical to the pre-registration values (S-learner ΔQini +0.0658, p raw 0.0104, p Holm 0.0519; the other four p Holm 0.0542). The tie bug itself is explained in [Chapter 14](14_mistakes_and_fixes.md).

---

## In 3 sentences

Each model is retrained and retested on many random splits, and the per-split Qini differences against naive are tested with the Nadeau-Bengio corrected resampled t-test, which inflates the variance by (1/k + n_test/n_train) because overlapping training sets make the splits correlated. Holm-Bonferroni then adjusts the p-values across the 3 to 5 uplift models of each dataset/outcome, and `src/evaluate.py:verdict` labels a result significant only if its raw CI excludes 0 and its Holm p is below 0.05. The 30-seed Hillstrom extension was pre-registered and hash-locked before the new seeds existed, disclosed as a second look, and its Hillstrom B / visit result (all five models significant, largest Holm p 0.0033) survives doubling the p-values for the two looks.

## Viva traps

**Q: Your models won on 5 of 5 seeds. Isn't that already significant? A sign test gives p = 2 x 0.5^5 = 0.0625, and your t-test gave 0.01.**
A: 5 of 5 wins is suggestive but not enough: the exact two-sided sign test cannot go below 0.0625 with 5 seeds, and the splits overlap, so even that treats them as more independent than they are. The corrected t-test uses the size of the gaps, not just their sign, and after Holm across five models the best p was 0.052. That is why the 5-seed result was reported as marginal and not as a win.

**Q: Why not just bootstrap the test set and use that as your confidence interval?**
A: The bootstrap resamples the test rows of one split and keeps the trained model fixed, so it measures only test-sampling noise. It misses the variation that comes from training on a different 60% of customers, and it is centred on one split (seed 42, which was the S-learner's best gap of 30). The corrected t-test over 30 refitted splits captures both sources, and it tests the paired difference directly.

**Q: You added seeds after seeing a near-miss. Isn't that p-hacking?**
A: It is a form of optional stopping, and it is disclosed as such in reports/preregistration.md. The damage is limited because the new sample size, test, family and α were fixed and hash-locked before the new seeds existed, with a commitment to report any outcome and never add more. As a conservative check, doubling every Holm p (Bonferroni over the two looks) still leaves the largest at 0.0066, and the 25 new seeds alone also give all five models Holm p below 0.01.

**Q: Why is n_test/n_train = 1/3 and not 8,539/25,615?**
A: Both are the same: the split is 60/20/20, so 8,539 test rows over about 25,600 train rows is about 1/3. The code passes the ratios 0.2 and 0.6 because only the ratio enters the formula.

## Self-test

1. Using the 5-seed Hillstrom B / visit numbers (mean difference 0.065824, sample variance 0.00039193), compute the uncorrected and the corrected standard errors, and explain in one sentence why they differ.
2. A family of four models has raw p-values 0.004, 0.030, 0.012 and 0.200. Compute the Holm-adjusted p-values (in the original order) and say which models survive at α = 0.05.
3. Give two reasons why the seed-42 bootstrap band cannot replace the corrected resampled CI for deciding whether a model beats naive.
