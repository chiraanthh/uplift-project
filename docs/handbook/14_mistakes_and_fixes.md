# 14. Mistakes and fixes

This chapter lists every bug, flawed assumption and reversal found while building the project. Each one says:

- what was seen;
- why it happened;
- what it changed in the numbers or verdicts;
- how it was fixed, and where;
- what to learn from it.

Think of it as an airline's incident reports. Pilots do not hide near-misses. They write them up so the next flight is safer, and an honest incident log makes an airline more trustworthy, not less. The same holds in a viva. "I found this bug, here is its effect, here is the fix and the test that guards it" is a strong answer. "There were no bugs" is not believable.

The decisions these mistakes triggered are in [Chapter 13](13_decision_log.md). The metrics involved are explained in [Chapter 6](06_evaluation.md), the statistics in [Chapter 7](07_statistics.md), the money in [Chapter 10](10_business.md) and the product in [Chapter 12](12_product_ui.md).

## How to read the entries

**Fields.** Every entry has five: **Symptom** (what was seen), **Root cause** (why), **Impact** (on numbers or verdicts, with the file that shows it), **Fix** (`file:function`) and **Lesson**.

**Classes.** Each mistake is in one of four classes:

| Class | Meaning |
|---|---|
| **A** | Changed reported numbers or verdicts before it was fixed |
| **B** | Could have changed numbers; caught before any result depended on it |
| **C** | Engineering or operations problem (disk, sessions, git, tests) |
| **D** | Presentation problem (clipped text, misleading labels) |

**Transcript shorthand.** As in [Chapter 13](13_decision_log.md):

- **T1** = session transcript (Claude Code) ~/.claude/projects/-Users-chiraanths-Desktop-lockin/179d0427-5525-498a-859f-9916300a7413.jsonl;
- **T2** = session transcript (Claude Code) ~/.claude/projects/-Users-chiraanths-Desktop-lockin/057a04ae-c1cd-4dce-b5f1-1738c1ab32a2.jsonl.

Times are IST, 2026.

**Numbers.** A number that exists only in a transcript is marked "(transcript only)". Where possible it is re-derived from repo files.

## Summary table

| ID | Mistake | Class | Numbers or verdicts affected? | Status |
|---|---|---|---|---|
| M01 | Tie-break bug in top-k metrics | A | uplift@k, deciles and profit; Criteo transformed-outcome badly | Fixed |
| M02 | "Significant" without multiple-comparison correction | A | Phase 5 verdicts | Fixed (Holm) |
| M03 | Random baseline counted in the "significant" tier | A | Tier counts | Fixed |
| M04 | Best budget chosen on the test set | A | Phase 6 profit claims | Fixed |
| M05 | Criteo priced at ₹5 per display impression | A | All Criteo profit numbers | Fixed (₹0.2) |
| M06 | Persona rule gap put 58% in "Lost cause" | A | Persona shares | Fixed (median 2x2) |
| M07 | Circular vs-naive comparison in the product | A | Product KPI | Fixed (measured card) |
| M08 | Uncalibrated uplift drove the product's money | A | Product plan and KPIs | Fixed (calibration) |
| M09 | Persona labels on the raw scale; two apps disagreed | A | Product and Streamlit labels | Fixed, with one open item |
| M10 | 5 seeds were too few (power) | A | Hillstrom B verdict | Fixed by pre-registered 30 seeds |
| M11 | Primary experiment switched after a look at the data | A (process) | Which pair is headline | Disclosed only in part; defend it |
| M12 | Criteo download URLs returned 404 | B | Which Criteo rows are used | Worked around |
| M13 | Phase 3 10% sample and stale artifacts | B | Could have mixed 10% and 30% results | Fixed |
| M14 | Stale-split leakage path | B | Could have scored old models on a new split | Fixed (fingerprint) |
| M15 | Causal forest memory fears | B | None; no cap was hit | Not a failure |
| M16 | Hand-copied numbers in README and report | B | Risk of stale numbers | Fixed (autogen) |
| M17 | Streamlit widget key carried costs across datasets | A (app) | Criteo planner profit shown at ₹5 | Fixed |
| M18 | Screenshot clipping and truncated tables | D | Screenshots and app tables | Fixed |
| M19 | Slow 50,000-row scoring | C | Product speed | Fixed |
| M20 | Swagger UI and font needed internet | C | Offline demo | Fixed |
| M21 | `offline: true` also blocks localhost | C | Offline test design | Worked around |
| M22 | shadcn wired `cn` to an unknown npm package | C | Supply chain | Fixed |
| M23 | `file://` URL broke on the space in "aiml EL" | C | Model bundle install | Fixed |
| M24 | Disk ran low many times | C | Paused work twice | Guarded |
| M25 | Session end killed background training | C | Seeds 45 to 46 had to resume | Fixed (nohup) |
| M26 | zsh did not split the seed list | C | Nothing ran for 15 s | Fixed |
| M27 | Fresh clone fails tests | C | 22 failed in a clone | Partly fixed, open |
| M28 | First post-push check ran in the wrong folder | C | The check proved nothing | Redone correctly |
| M29 | Calibration figure drew a step function | D | Figure only | Fixed |
| M30 | Smaller bugs (table below) | B to D | Mostly none | Fixed |

## Part A. Mistakes that changed numbers or verdicts

### M01. Tie-break bug in top-k metrics (class A)

**Symptom.**

- On 29 Oct 17:42 the new validation-based simulation was run on 5 seeds.
- The Criteo transformed-outcome (CT) model looked suspiciously profitable: its validation-chosen profit came out at about ₹599K (T2 29 Oct 17:54, transcript only).
- Checking its scores showed huge blocks of identical scores. In the seed-42 Criteo test predictions, the largest tie block is 312,608 rows (37.3%) for `ct__visit` and 750,439 rows (89.4%) for `ct__conversion`. That is re-derived from `data/processed/predictions/s42/criteo.parquet`.
- The Criteo file is sorted by treatment and outcome. The lag-1 autocorrelation of `treatment` is 1.0 on Criteo but random on Hillstrom (T2 17:43).

**Root cause.**

- To take "the top k% by score", the code sorts customers by score.
- When many customers share a score, a stable sort keeps them in file order. On Criteo, file order means "treated first, sorted by outcome".
- So which customers fall inside the cut was decided by the row order of the file, not by the model.
- Hillstrom files are in random order, so they were barely affected.

**Toy example** (made-up numbers, for intuition). Eight customers all get the same score, so the cut is decided inside one tie block. The file lists them as:

| row | arm | visited? |
|---|---|---|
| 1 | treated | 1 |
| 2 | treated | 1 |
| 3 | treated | 0 |
| 4 | treated | 0 |
| 5 | control | 1 |
| 6 | control | 0 |
| 7 | control | 0 |
| 8 | control | 0 |

The true uplift in this block is treated rate 2/4 = 0.50 minus control rate 1/4 = 0.25, so 0.25. Take the top 6.

- **Buggy (file order):** rows 1 to 6. Treated 2/4 = 0.50, control 1/2 = 0.50, so uplift@k = 0.00.
- **Fixed (expected value under a random order):** each row of the block is in the top 6 with probability 6/8. Expected treated count = 3 with 1.5 visits (rate 0.50). Expected control count = 3 with 0.75 visits (rate 0.25). Uplift@k = 0.25.

Same model, same data: the order of the file moved the answer from 0.25 to 0.00.

**Impact.**

| Affected | Not affected |
|---|---|
| `uplift_at_k`, `uplift_by_decile`, `incremental_at_counts` (all profit curves) | The Qini coefficient: `src/metrics.py:_cumulative` always grouped ties into one block. So every verdict and the pre-registered test were unchanged. |

- The Criteo CT validation-chosen test profit fell from about ₹599K (transcript only) to ₹363,437 (`reports/tables/profit_summary.csv`, Criteo visit-ranked `ct` row, `test_profit_at_val_choice_mean`).
- Hillstrom numbers moved only slightly (README §8).
- Evidence that the verdicts survived: after the fix, the 5-seed Hillstrom B results recomputed from the saved predictions were identical (S-learner ΔQini +0.0658, p raw 0.0104, p Holm 0.0519; `reports/preregistration_deviations.md`, and `reports/tables/vs_naive.csv` row `hillstrom_b, visit, slearner`).

**Fix.**

- `src/metrics.py:_expected_cumsums` interpolates the running totals linearly between the two ends of each tie block. That is the expected value if tied customers were shuffled.
- It is used by `src/metrics.py:uplift_at_k`, `src/metrics.py:uplift_by_decile` and `src/metrics.py:incremental_at_counts`.
- A new tie test was added to `tests/test_metrics.py` (T2 17:44).
- The change was made after registration, so it is listed with its time (17:44:24) and new hash in `reports/preregistration_deviations.md`.

**Lesson.** Any "top k" metric must define what happens at ties. Never let file order make a modelling decision. Test metrics on data sorted by the label, not just on shuffled data.

### M02. "Significant" without multiple-comparison correction (class A)

**Symptom.**

- The Phase 5 report (T2 28 Oct 23:30) called 6 model-vs-naive results "wins": all five models on Hillstrom B / visit, plus the S-learner on Criteo / visit.
- It also called 3 results "losses". The rule was "the 95% CI of the difference excludes 0".
- The assistant flagged it itself: "I compared 5 models against naive per pair with no multiple-comparison correction."

**Root cause.**

- Each dataset/outcome pair tests up to 5 uplift models against naive. With 5 tests at 5% each, the chance of at least one false "win" is far above 5%.
- On top of that, 5 seeds give the corrected t-test only 4 degrees of freedom.

**Impact.** Re-derived from `reports/tables/vs_naive.csv` (34 comparisons, random excluded):

- 9 raw CIs exclude 0.
- After Holm: 1 significant (Criteo / conversion T-learner, worse; Holm p 0.0079), 8 marginal (6 better, 2 worse), 25 noise.
- The headline became "marginal": Hillstrom B / visit raw p 0.0104 to 0.0247, Holm p 0.0519 to 0.0542 (T2 29 Oct 17:18).

**Fix.**

- `src/metrics.py:corrected_resampled_p` turns the corrected t into a p-value.
- `src/metrics.py:holm_adjust` applies Holm within each pair.
- `src/evaluate.py:tier` maps CI plus Holm p to significant, marginal or noise.

**Lesson.** Decide the multiple-comparison rule before reading results, and write wording that follows the tier automatically (`src/report.py:write_summary`).

### M03. Random baseline counted in the "significant" tier (class A)

**Symptom.** At T2 29 Oct 17:14 the reviewer pointed out that random's comparison against naive was being labelled "significant". It is significantly *worse* than naive on Criteo (`reports/tables/vs_naive.csv`, random rows, raw p 0.000026 for visit), which says nothing about uplift.

**Root cause.** Random was passed through the same tier function as the models.

**Impact.** Inflated "significant" counts in the summary and app badges.

**Fix.** A separate "baseline" tier in `src/evaluate.py:tier`. Random is outside the Holm family (`holm_family_size` counts only uplift models; random's `p_holm` is empty). The app shows "n/a (baseline)" (T2 30 Oct 21:52).

**Lesson.** A reference line is not a contestant. Keep baselines out of the family you correct and count.

### M04. Best budget chosen on the test set (class A)

**Symptom.** The Phase 6 report (T2 29 Oct 17:18) claimed two things (transcript only):

- on Hillstrom B at ₹5 the best uplift plan beat e-mailing everyone by ₹7,841 per split;
- at ₹20 the best uplift plan made ₹106,215 against ₹43,392 for naive.

**Root cause.**

- For each split the code picked the budget with the highest TEST profit, then reported that same TEST profit.
- That is selection on the test set. The maximum of a noisy curve is biased upwards.

**Impact.** Repo evidence, Hillstrom B, ₹5 per e-mail, S-learner (`reports/tables/profit_summary.csv`):

| Number | Value |
|---|---|
| Old test-chosen best budget (`optimistic_superseded_test_argmax_budget`) | 83% |
| Its profit (`optimistic_superseded_test_argmax_profit`) | ₹170,433, which looks ₹620 better than e-mailing everyone |
| Validation-chosen, scored on test (`test_profit_at_val_choice_mean`) | ₹165,280 |
| E-mailing everyone (random row, 100%) | ₹169,813 |

So the honest S-learner plan is ₹4,532 behind e-mailing everyone (169,813 minus 165,280).

The best uplift plan, with model and budget both chosen on validation, averages ₹162,031. That is ₹7,782 behind e-mailing everyone, and it is ahead in only 8 of 30 splits (re-derived from `reports/tables/cost_curve_by_seed.csv` at cost 5).

The verdict at ₹5 flipped from "targeting wins" to "e-mail everyone" (T2 29 Oct 18:16, "Corrections to my earlier claims").

**Fix.**

- `src/simulate.py:choose_on_validation` picks the budget on that seed's validation predictions and reads the profit on its test predictions.
- Validation rows are scored by a separate step (`src/evaluate.py:predict_split` with `--score-val`).
- The old numbers survive only as `optimistic_superseded_*` columns.
- A test, `tests/test_phase8.py:test_budget_is_chosen_on_validation_not_test`, guards it.

**Lesson.** Every choice (hyperparameter, model, budget, threshold) is made on validation. Test is read once, after all choices are fixed.

A remaining caveat, stated in README §6 item 3: the validation rows were also used for tuning and early stopping, so the validation curves are slightly optimistic. The test profits are not affected.

### M05. Criteo priced at ₹5 per display impression (class A)

**Symptom.** In the Phase 6 simulation (T2 29 Oct 16:57) every Criteo strategy lost money almost everywhere. The report said contacting everyone "loses ₹3.7M per split" and that each contact "returns about ₹0.6 of value, against a ₹5 cost" (T2 17:18).

**Root cause.**

- The Phase 3 brief set one default, ₹5 per contact, for all datasets (T1 28 Oct 19:07).
- That is sensible for an e-mail. For a display-ad impression, ₹5 each equals ₹5,000 per thousand impressions (CPM), which is unrealistic.

**Impact.** The loss can be re-derived from the repo:

- e-mailing everyone at ₹0.2 earns ₹323,504 per split on 839,061 test rows (`reports/tables/profit_summary.csv`, Criteo random row);
- each contact at ₹5 costs ₹4.80 more;
- 323,504 minus 4.8 x 839,061 = minus ₹3,703,989, matching the transcript's ₹3.7M.

Contacting everyone breaks even at only ₹0.586 per impression (`reports/tables/break_even_cost.csv`, Criteo random row). So ₹5 is about 8.5 times the break-even cost.

**Fix.**

- Per-dataset defaults: `DEFAULT_COST_PER_CONTACT` in `src/config.py` ("hillstrom" 5.0, "criteo" 0.2), read through `src/simulate.py:default_cost`.
- Both are labelled assumptions in tables, figures and the app.
- Recorded as a deviation at 17:40:53 (`reports/preregistration_deviations.md`); it does not touch training or the test.

**Lesson.** Units matter in a business model. Sanity-check every assumption against a real-world benchmark (here, CPM) before believing a loss or a gain.

The fix did not favour uplift: at ₹0.2, naive's plan is still best on Criteo, and uplift never beats naive on the ₹0.05 to ₹2 grid (`reports/tables/cost_crossover.csv`, Criteo visit row has no crossover).

### M06. Persona rule gap put 58% in "Lost cause" (class A)

**Symptom.** The Phase 6 persona page labelled a customer with +5.49 pp predicted uplift as "Lost cause" (T2 29 Oct 17:06). The report said Lost cause held 58% of customers (T2 17:18, transcript only).

**Root cause.** The v1 rules from the Phase 6 brief were applied in order, first match wins:

1. Sleeping dog: uplift < 0.
2. Persuadable: uplift above the 70th percentile.
3. Sure thing: baseline above the 70th percentile and uplift below the median.
4. Lost cause: everything else.

Customers with medium uplift (between the median and the 70th percentile) match no specific rule, so they fall into "everything else". A rule set with a gap dumps everyone in the gap into the last bucket.

**Impact.** Persona shares and the plain-language advice were misleading. The model scores themselves were not affected.

**Fix.**

- v2 rules (your Phase 8 brief) in `src/explain.py:persona_label` with thresholds from `src/explain.py:persona_thresholds`.
- The rules: Sleeping dog = uplift < 0. Otherwise a full 2x2 on uplift (median among uplift >= 0) and baseline (median), giving Persuadable, Persuadable (high base), Sure thing and Lost cause.
- Shares (`reports/tables/persona_thresholds.json`): Lost cause 28.2%, Persuadable (high base) 28.0%, Persuadable 21.8%, Sure thing 21.6%, Sleeping dog 0.4%.
- `tests/test_phase8.py:test_persona_shares_reported_and_balanced` checks that no class is above 45%.

**Lesson.** Classification rules must partition the space: every case covered, no case covered twice. Draw the 2x2 before writing the rules.

### M07. Circular vs-naive comparison in the product (class A)

**Symptom.** The first product plan page compared "uplift targeting" with "naive targeting". Uplift always won.

**Root cause.**

- Both rankings were valued with the uplift model's own predicted uplift.
- Ranking by your own estimate and then scoring with that same estimate makes you win by construction: you are measuring how well the model agrees with itself.
- The assistant spotted this before coding (T2 2 Nov 17:32) and first only labelled it.

**Impact.**

- At the default ₹5 the page could suggest targeting.
- The held-out experiment says e-mailing everyone wins there: the best uplift plan is ₹7,782 per split behind, ahead in 8 of 30 splits (`reports/tables/cost_curve_by_seed.csv`, cost 5).
- The 20:10 report quoted "₹4,532 behind, ahead in 9 of 30". That is the S-learner's own validation-chosen plan rather than the best plan. Re-derived from `reports/tables/profit_curves.csv` (Hillstrom B, ₹548.24 per visit, ₹5 per e-mail; budget chosen on the val rows, profit read on the test rows): mean ₹4,532 behind e-mailing everyone, ahead in 9 of 30 splits.

**Fix** (your calibration brief, T2 20:48):

- The model-valued vs-naive KPI was removed.
- In its place, a "Measured on the held-out experiment" card (`web/components/plan/kpis.tsx:MeasuredCard`). It reads per-split measured profits from `reports/tables/cost_curve_by_seed.csv` and interpolates at your cost / value ratio, which is exact because budget choice depends only on that ratio (`api/planning.py:measured_at`, mirrored in `web/lib/plan.ts:measuredAt`).
- On the 200 demo customers at ₹5, the card shows per 1,000 customers: e-mail everyone ₹19,887, naive ₹19,682, uplift ₹18,975 (T2 21:23).
- These match `reports/tables/cost_curve_by_seed.csv` divided by the 8,539 test customers: 169,813 / 8.539 = 19,887; 168,066 / 8.539 = 19,682; 162,031 / 8.539 = 18,975.

**Lesson.** Never let the model grade its own homework. Comparisons between strategies must use measured outcomes from randomised data.

### M08. Uncalibrated uplift drove the product's money (class A)

**Symptom.** The plan page valued contacts with raw predicted uplift. Nobody had checked that a predicted "+5 pp" really means +5 pp.

**Root cause.** Model scores are estimates. A model can be good at ranking but biased in level, and money depends on level.

**Impact.** From `reports/tables/uplift_calibration_summary.json`, measured on each seed's own test rows:

| | Predicted | Measured |
|---|---|---|
| Average uplift | 4.20 pp | 4.54 pp |
| Top decile | 8.70 pp | 8.23 pp |
| Bottom decile | 0.08 pp | 1.21 pp |

Why it matters at ₹5 (worked from the files):

- An e-mail pays for itself when uplift x value > cost, so break-even uplift = ₹5 / ₹548.24 = 0.91 pp (value from `reports/tables/sim_assumptions.json`).
- **Raw:** the bottom decile (0.08 pp) is below break-even, so the model says "skip them".
- **Measured:** the bottom decile is 1.21 pp, above break-even, so even they pay, and e-mailing everyone is right.

**Fix.**

- `api/calibration.py:build` bins each seed's test predictions into deciles (`api/calibration.py:decile_bins`, measured = treated rate minus control rate).
- `api/calibration.py:fit_map` fits a monotone isotonic map on the 300 pooled points.
- The pooled line is slope 0.996, intercept +0.36 pp.
- `api/scoring.py:Ensemble.calibrate` applies the map. All KPIs and the plan use the calibrated value.
- Customers are still ranked by the raw score, because the map is flat in places and would create ties.
- Tests: `tests/test_api.py:test_calibration_map_is_monotone_and_reproducible`, `tests/test_api.py:test_plan_kpis_use_calibrated_uplift` and `tests/test_api.py:test_acceptance_recommendations_at_5_and_26`.

**Lesson.** Ranking quality (Qini) and level accuracy (calibration) are different properties. Money needs both.

Remaining approximations (T2 21:23):

- the map was learned on single-seed scores but is applied to the 30-model mean;
- it was fitted on the same test rows that produced the evidence;
- per-seed slopes range 0.72 to 1.38 (p10 to p90), so it relies on pooling.

### M09. Persona labels on the raw scale; the two apps disagreed (class A)

**Symptom.** Two problems showed up.

1. Personas used raw uplift. "Sleeping dog" (uplift < 0) fired for customers the experiment says are helped.
2. Streamlit scored with the seed-42 model alone, while the API used the 30-seed mean. The same customer could get different labels in the two apps (T2 2 Nov 17:32).

The averaged score also shifted shares: Sleeping dog was 1.4% of scored rows against 0.4% in the saved table (T2 17:32, transcript only).

**Root cause.**

- The thresholds were set on the raw seed-42 test distribution (`reports/tables/persona_thresholds.json`). They were then reused on a different score (a 30-seed mean), and on a scale that is biased at the bottom (M08).
- Two code paths scored customers.

**Impact.** Wrong or inconsistent labels on the persona pages and in the product's persona bars. Model verdicts were not affected.

**Fix.**

- One scoring source: `api/scoring.py:get_ensemble` returns the single `Ensemble`, imported by the API, `app/views/persona.py:render` and `app/routes/story_persona.py`.
- Labels use calibrated uplift (`api/scoring.py:Ensemble.label`).
- Parity tests in `tests/test_app.py` check that both apps give the same label and calibrated uplift for three customers (T2 21:23; README §8).

**Still open.** The thresholds were not refitted on the calibrated scale (T2 21:23).

**Lesson.** One function, one truth. When two screens show the same quantity, both must call the same code.

Related, disclosed but not "fixed": the reasons come from the seed-42 SHAP surrogate. It fits the 30-model mean with R² 0.86, against 0.998 for seed 42 (T2 17:32). Reasons are therefore approximate.

### M10. 5 seeds were too few (class A, flawed assumption)

**Symptom.** Hillstrom B / visit won on 5 of 5 seeds for every model, yet Holm p was 0.052 to 0.054 (`reports/tables/vs_naive.csv`).

**Root cause.**

- The plan (`PLAN.md` §5) fixed 5 repeated splits without a power calculation.
- The Nadeau-Bengio correction adds n_test/n_train = 0.2/0.6 = 1/3 to the variance factor, and that term never shrinks with more seeds.
- From `reports/preregistration.md`:
  - going from 5 to 30 seeds shrinks the corrected standard error by only about 17%, because sqrt(1/5 + 1/3) = 0.730 and sqrt(1/30 + 1/3) = 0.606, and 0.606 / 0.730 = 0.83;
  - most of the gain comes from the t critical value, 2.776 at 4 df vs 2.045 at 29 df.

**Impact.** Phase 6 headline "marginal".

**Fix.**

- The pre-registered 30-seed extension (`reports/preregistration.md`, written 29 Oct 17:30:14).
- Result: all five Hillstrom B / visit models significant, with Holm p 0.0014 to 0.0033 (`reports/tables/vs_naive_30seed.csv`).
- Robustness: doubling every Holm p for the two looks still gives at most 0.0066 (`reports/preregistration_deviations.md`).

**Lesson.** Plan the number of repeats from a power argument before the first look. Extending after a look is optional stopping: if you must do it, register it first and disclose it, as done here.

### M11. Primary experiment switched after a look at the data (class A, process)

**Symptom.**

- `PLAN.md` §2 and the Phase 0 to 3 brief (T1 28 Oct 19:07) make Hillstrom A (Mens) the primary experiment.
- `reports/preregistration.md` makes "Primary pair: Hillstrom B / visit".

**Root cause.**

- B was where the 5-seed signal was.
- The registration discloses that seeds 42 to 46 had been seen. It does not say in words that the primary pair changed.

**Impact.** It could look like choosing the winner. Two things limit this:

- A was tested under the same registered rule and shows no win (`reports/tables/vs_naive_30seed.csv`, all `hillstrom_a` rows noise or marginal-worse);
- the B effect is independently visible in the raw randomised segment table: the Womens e-mail lifts visits +7.3 pp for past womens buyers vs +1.1 pp for others (`reports/explain_summary.md`).

**Fix.** None in the files. Be ready to say it plainly in the viva (see Viva traps).

**Lesson.** Write "primary" before the first result. If it changes, say so in the registration in one sentence.

## Part B. Bugs caught before they changed results

### M12. Criteo download URLs returned 404 (class B)

**Symptom.** sklift's `fetch_criteo(percent10=True)` and Criteo's own URL both returned HTTP 404 (T1 28 Oct 19:08 to 19:11; `logs/data.log` warns about the sklift S3 file).

**Root cause.** The hosted files were moved or removed after sklift's last release.

**Impact.**

- The 10% (later 30%) sample is the project's own seeded Bernoulli sample, not sklift's old `criteo10` file (`reports/cleaning_log.md`: "this seeded sample is NOT the same rows as sklift's old criteo10 file").
- Numbers are therefore not row-for-row comparable with papers that used sklift's file.

**Fix.**

- The official Hugging Face copy, sha256-verified (`src/data.py:download_file`, `src/data.py:_criteo_from_raw`).
- The URL and the reason are in a comment in `src/config.py`.
- The chunk size is fixed at 500,000, because changing it changes the sample.

**Lesson.** Pin data by checksum, not by URL, and log where the data actually came from.

### M13. Phase 3 10% sample and stale artifacts (class B)

**Symptom.** When Criteo moved from 10% to 30% (28 Oct 20:11), Phase 3 outputs were still on disk. These included old Qini PNGs, `results_*.csv`, `predictions/*_test.parquet` and old `models/*.joblib`. The Criteo EDA tables and notebook 01 still described the 10% sample.

**Root cause.** Files were named by dataset but not by sample size or phase, so old and new outputs could coexist silently.

**Impact.**

- None on final numbers, but any page or notebook could have read 10% results next to 30% ones.
- The deletion at 20:53 first failed silently. zsh aborted `rm` on a glob with no matches ("no matches found"), fixed with `setopt NULL_GLOB` (T1 20:53, T1 summary "Errors and fixes").

**Fix.**

- Stale files deleted after checking nothing in `src/`, `app/`, `tests/` or the notebooks referenced them (T1 20:53 to 20:54).
- EDA re-run on 30% and all notebooks re-executed (T2 28 Oct 23:28). `reports/tables/criteo_overview.json` has mtime 28 Oct 23:29, and `reports/cleaning_log.md` shows 4,195,302 rows.
- The split fingerprint (M14) means a stale model cannot be scored on a new split.

**Lesson.** When a data definition changes, delete or version every derived file, then re-run everything downstream.

### M14. Stale-split leakage path (class B)

**Symptom.** At the end of Phase 3 the reviewer noticed that changing the split would not force retraining. `evaluate` could then score a model trained on rows that are now in the test set (T1 28 Oct 19:34).

**Root cause.** Artifacts were found by file name only.

**Impact.** None (caught before any re-split). It would have leaked test rows into training.

**Fix.**

- `src/split.py:split_fingerprint` (a hash of train and validation indices) is stored in every artifact.
- `src/train.py:load_current_artifact` retrains on a mismatch.
- `src/evaluate.py:_guarded_load` refuses to score.
- Tested by changing the split, confirming the refusal and the retrain, then restoring (T1 19:37: "RuntimeError: hillstrom_a__visit.joblib was trained on a different split").

**Lesson.** Bind every model to the exact data it saw, and check that binding at load time.

### M15. Causal forest memory fears (class B, not a failure)

**Symptom.** The brief expected the forest might not fit in memory (10 GB cap; `PLAN.md` §8 fallback "forest on small sample").

**What happened.**

- A benchmark script exited with code 1 once (T1 20:08). That was a script bug, fixed by debugging it.
- The benchmark measured 200K rows at 1.37 GB peak and 800K at 3.43 GB (T1 20:09 to 20:10, transcript only).
- The real ladder peaked at 4.90 GB at 2,517,180 rows (`reports/tables/cf_scaling.csv`).
- The final per-seed forest fits peaked at 6.69 GB (`logs/runs.csv`, maximum `peak_gb` at 2,517,180 rows).
- No rung hit the 2 h or 10 GB cap. The 3.2M rung was capped only because the train split has 2,517,180 rows (`reports/tables/cf_scaling.csv` note column).

**Fix.** Preventive: `src/utils.py:run_with_limits` runs the fit in a child process and kills it (and its workers) above the caps. An interrupt test showed it leaves no orphan processes and resumes from the 6 saved candidates (T1 summary, "Problem Solving").

**Lesson.** Measure before you fear. The fallback stayed unused because the cost was measured first.

### M16. Hand-copied numbers in README and report (class B)

**Symptom.**

- The Phase 6 README numbers were "copied from a printout of the tables, not generated" (T2 29 Oct 17:18).
- A buyer count in the Phase 5 report was hard-coded (T1 28 Oct 20:46).
- Run times in README §2 were hand-written estimates (T2 18:16).

**Root cause.** Writing prose by hand from tables.

**Impact.** No wrong number was found, but every later fix (M01, M04, M05) would have left stale prose behind.

**Fix.**

- README results come from `src/report.py:readme_block` between `AUTO` markers, written by `src/report.py:write_readme`.
- Run times come from `src/report.py:readme_runtimes_block` (from `logs/runs.csv` and stage logs).
- The buyer count is computed.
- `tests/test_phase8.py:test_readme_block_is_generated_and_reproducible` fails if the README is stale.

**Lesson.** Numbers in documents should be generated, then tested for freshness.

## Part C. App, product and operations

### M17. Streamlit widget key carried costs across datasets (class A, app only)

**Symptom.** After switching the planner from Hillstrom to Criteo, the cost box still showed ₹5, so Criteo profits were computed at the wrong cost (T2 29 Oct 17:52). A new app test failed: `test_planner_uses_validation_plans_cost_defaults_and_crossover`.

**Root cause.** Streamlit keeps a widget's value in session state under its `key`. One key (one cost box) was shared by all datasets, so the first dataset's value stuck.

**Impact.** Wrong Criteo planner numbers in the app session. Report tables were not affected; they come from `src/simulate.py`.

**Fix.** Per-dataset keys `plan_cost_{key}` and `plan_value_{key}` in `app/views/planner.py:render`.

**Lesson.** In Streamlit, a widget key is state. If the meaning of a value depends on context, put the context in the key.

### M18. Screenshot clipping and truncated tables (class D)

**Symptom.** You asked the assistant to review all 14 screenshots (T2 30 Oct 21:39). It found (T2 21:52):

- **Screenshots:** short pages had big blank areas; the comparison and planner pages were cut off at the bottom.
- **Story step 1:** Sleeping dog showed "0%" (really 0.4%).
- **Story step 2:** counts showed as "21,387.0".
- **Planner:** the assumption banner was shown twice; the chart title was cut; the summary table was cut on the right.
- **Comparison and planner tables:** model names were truncated; the verdict column was cut off; random's Holm p showed "None".
- **Sidebar:** dataset names were cut off.
- **Analyst persona page:** the label was cut; "$500 - $750" lost its dollar signs (read as maths markup); "New customer" was truncated; the CSV preview showed a list column.
- **Story step 4:** the error bar crossed the "0.017" label.
- **Product (2 Nov):** float32 bounds such as `29.989999771118164` appeared in out-of-range text; "1 rows"; a Streamlit metric label was cut off (T2 2 Nov 20:01, 21:20).

**Root cause.**

- Streamlit scrolls inside its own container, so a full-page screenshot only shows the viewport.
- Long labels and default column widths caused the truncation.
- Formatting defaults handled the rest.
- One screenshot showed old labels because the running server had kept the old module; restarting fixed it (T2 30 Oct 21:35).

**Impact.** Presentation only. But an examiner reading "0%" Sleeping dogs or a cut-off verdict would get the wrong message.

**Fix.**

- `tests/browser_qa.py:fit_to_content` sizes the viewport to the content.
- Shorter labels ("CT (...)" plus a caption); verdict column removed (the badge shows it); "n/a (baseline)".
- Dollar signs escaped (`src/explain.py:tex_safe` for figures).
- Value labels placed above error bars (`app/components/charts.py:two_bars`).
- A hover-tooltip browser test was added (screenshot `14_story_tooltip`).

**Lesson.** Automated tests prove pages load. Only looking at them proves they read correctly. Review every screenshot by eye before a demo.

### M19. Slow 50,000-row scoring (class C)

**Symptom.** A 50,000-row upload took about 41 s and returned 37 MB (T2 2 Nov 19:34, transcript only).

**Root cause.**

- SHAP reasons were computed for every row, and a pandas loop built them (about 20 s alone on 50,000 rows; README §8).
- The response was one JSON object per customer, with full-precision floats.

**Impact.** The product would feel broken on a realistic file.

**Fix.**

- Reasons only for the top 500 by calibrated uplift. `POST /reasons` fills in a row when it is expanded (`api/engine.py:Engine.score`, `api/engine.py:Engine.reasons_for`).
- A vectorised top-3 (`api/scoring.py:top_k_contributions`), tested equal to `src/explain.py:reason_items`.
- Columnar JSON with probabilities rounded to 8 decimals.

The last measurement (`reports/product_perf.json`): 50,000 rows, upload to response 5,554 ms, response 5,846,748 bytes, slider step median 22.3 ms (max 26.5 ms).

**Lesson.** Profile before optimising. Here 90% of the time was one feature (reasons) that most rows never display.

### M20. Swagger UI and the font needed internet (class C)

**Symptom.** The product report listed both as offline risks (T2 2 Nov 20:10):

- the `/docs` page loaded Swagger UI from a CDN;
- the Mukta font downloaded at build time.

**Root cause.** Default FastAPI docs use a CDN; `next/font/google` fetches at build.

**Impact.** A demo without Wi-Fi would show a blank API docs page.

**Fix.**

- Swagger UI 5.34.1 vendored into `api/static/swagger/`, served by `api/main.py:docs`, tested by `tests/test_api.py:test_docs_served_from_local_assets`.
- `next/font` self-hosts the font in the production build (`web/app/layout.tsx`).
- An offline e2e test: `web/tests/e2e/offline.spec.ts`.
- Building `web/` still needs the internet once (T2 21:23).

**Lesson.** Rehearse the demo with the network off.

### M21. `offline: true` also blocks localhost (class C)

**Symptom.** A probe with Playwright's `offline: true` failed to load the app itself: "net::ERR_INTERNET_DISCONNECTED at http://localhost:3000/" (T2 2 Nov 21:17).

**Root cause.** That option cuts all network access, including loopback.

**Impact.** An offline test built on it would always fail, or would be weakened until it passed.

**Fix.** Block every request that is not to localhost (`web/tests/e2e/offline.spec.ts`, the `local` URL check). The reason is written in the file's header comment.

**Lesson.** Verify a test tool does what its name says before trusting it.

### M22. shadcn wired `cn` to an unknown npm package (class C)

**Symptom.** The shadcn setup imported `cn` from an npm package literally named `cn` (T2 2 Nov 19:46).

**Root cause.** A generator quirk.

**Impact.** An unvetted dependency in the build: a supply-chain risk.

**Fix.**

- The package was removed.
- `web/lib/utils.ts:cn` is the standard `clsx` + `tailwind-merge` helper.
- Separately, a peer-dependency conflict blocked the dev install (vitest 5 with older `@types/node`). It was fixed by pinning `@types/node` 24 (`web/package.json` has `"@types/node": "24.19.2"`, `"vitest": "5.0.5"`).
- `npm audit` reports 8 advisories, all in the dev-only shadcn CLI (T2 20:10).

**Lesson.** Read what generators add to your dependency list.

### M23. `file://` URL broke on the space in "aiml EL" (class C)

**Symptom.** The fresh-copy install test of the model bundle failed: "download failed (is the release published?)" (T2 2 Nov 21:09).

**Root cause.** The script built a `file://` URL from a path containing a space (`aiml EL`). The space is not valid in a URL unless it is encoded.

**Impact.** The bundle could not be installed from a local file.

**Fix.** `scripts/fetch_models.sh` now accepts a plain local path (`if [ -f "$MODELS_URL" ]`, commented "spaces are fine"). The whole fresh-copy check was redone:

- a tampered archive was refused (checksum mismatch);
- the API stopped clearly with no models;
- after install, `/score` and `/meta` matched the main project (T2 21:23).

**Lesson.** Quote paths everywhere, and test with the real path, spaces included.

### M24. Disk ran low many times (class C)

| When | Free disk | What happened | Source |
|---|---|---|---|
| 28 Oct 19:40 | about 7.4 GB (project 1.1 GB) | Phase 3 done | T1 19:40 |
| 28 Oct 22:21 | 6.6 GB | resume | T2 22:21 |
| 29 Oct 17:08 | 4.8 GB | `pip cache purge` (520 MB) before the clean install | T2 17:18 |
| 29 Oct 18:16 | 3.8 GB | warned: 0.8 GB above the 3 GB guard | T2 18:16 |
| 30 Oct 21:24 | 2.4 GB | below the guard; about 225 MB freed; a 15 GB uv cache outside the project left to you | T2 21:24 to 21:37 |
| 1 Nov 21:56 | 1.1 GB | at commit time | T2 21:56 |
| 2 Nov 17:29 to 17:32 | about 916 MB | another project's training job had pushed swap onto disk; work paused and you were asked | T2 17:32 |
| 2 Nov 19:39 | 1.8 GB | `node_modules` took about 540 MB; paused again | T2 19:39 to 19:40 |
| 2 Nov 19:45 | 6.4 GB | you approved `npm cache clean --force` (about 4.5 GB freed) | T2 19:45, README §8 |
| 2 Nov 21:23 | 4.9 GB | end of the product work | T2 21:23 |

**Root cause.** A 16 GB laptop shared with other projects, plus big caches (uv, npm, pip) and swap.

**Impact.** No result was affected. Work paused twice.

**Fix.**

- `src/utils.py:check_disk` aborts heavy steps below 3 GB with a clear message (env `UPLIFT_MIN_FREE_GB`, tested by forcing the threshold to 1000; T1 20:43).
- `src/data.py:verify_and_delete_raw` deletes the raw Criteo file only after the parquet is re-read and checked.
- Every cleanup outside the project needed your approval (README §8).

**Lesson.** Check resources before heavy steps and fail loudly. Never let a job die halfway through writing.

### M25. Session end killed background training (class C)

**Symptom.** The 5-seed run was started from the session. When the session ran out of context (about 28 Oct 22:00), three background tasks were marked "stopped" (T2 22:19). Seed 45's Criteo run had died while tuning the naive model, with 2 tuning candidates saved. Seed 46 had not started (T2 22:21).

**Root cause.** Jobs started as children of the session die with it.

**Impact.** About 47 minutes of training to redo for seeds 45 and 46 (T2 23:30). Checkpoints saved the rest.

**Fix.**

- Resume only the missing combinations with `nohup caffeinate -i ... &`, detached.
- Chain evaluate, report and pytest in `logs/after_train.sh`, which stops if training did not end with "DONE train all".
- The resume reloaded the 2 saved candidates (`logs/train_p5_resume.out`).

**Lesson.** Anything longer than a coffee break runs detached, with checkpoints and a log.

### M26. zsh did not split the seed list (class C)

**Symptom.** The 30-seed split and training both refused to start: "argument --seeds: invalid int value: '47 48 ... 71 '" (T2 29 Oct 17:30:25).

**Root cause.** In zsh, an unquoted `$SEEDS` is not split into words (bash would split it).

**Impact.** Nothing ran. The retry with `{47..71}` started at 17:30:39, which `reports/preregistration_deviations.md` records as the training start, after registration at 17:30:14.

**Fix.** Brace expansion in the command (T2 17:30:34).

**Lesson.** Check that a detached job actually started; read its first log lines.

### M27. Fresh clone fails tests (class C, partly open)

**Symptom.** After the push, a real clone ran 61 tests: 22 failed, 38 passed, 1 skipped. The local copy passes all 61 (T2 2 Nov 10:36, transcript only). The failures were:

- 20 app tests;
- `tests/test_phase8.py:test_preregistration_precedes_30_seed_results`;
- `tests/test_phase8.py:test_readme_block_is_generated_and_reproducible`.

**Root cause.**

- Models, predictions and most logs are not in git (`.gitignore`).
- The app tests' module-level skip only checks `reports/tables/profit_curves.csv`, which IS committed (`git ls-files`).
- The Phase 8 tests skip only when `reports/tables/vs_naive_30seed.csv` or `reports/tables/cost_crossover.csv` are missing, and both are committed. But they need `models/s47..71` and `logs/*.log`.

**Impact.** Anyone cloning the repo sees red tests until they run the 3-hour pipeline.

**Fix so far.**

- The new API tests skip when models are absent (`tests/test_api.py`, `pytestmark` checks the seed-71 S-learner and predictions).
- The model bundle (M23) lets the product run without retraining.
- The app and Phase 8 tests are unchanged: reading the code, their skip conditions still look at committed files. A clone was not re-tested after the product work, so the current clone result is UNKNOWN (it would come from cloning and running `python -m pytest -q`).
- Making them skip was offered, not done (T2 10:36; [Chapter 13](13_decision_log.md) D70).

**Lesson.** Test the repo as a stranger gets it: a clean clone, no local outputs.

### M28. First post-push check ran in the wrong folder (class C)

**Symptom.** The first verification after pushing reported 61 passing tests (T2 2 Nov 10:35 to 10:36).

**Root cause.**

- A plain `git clone` of the private repo failed with "Repository not found", because there were no credentials for plain git.
- The `cd` into the clone failed, so every later check ran in the local project folder.
- The `rm -rf` cleanup target did not exist, so nothing was harmed (T2 summary at 10:40).

**Impact.** The first check proved nothing about the clone.

**Fix.** Redone with `gh repo clone`, guarded with `|| exit 1`, which gave the real 22 / 38 / 1 result (M27).

**Lesson.** A chain of shell commands must stop at the first failure (`set -e` or `&& ... || exit 1`), otherwise later steps run in the wrong place.

### M29. Calibration figure drew a step function (class D)

**Symptom.** The calibration figure drew the map as a staircase.

**Root cause.** The planner applies the map by linear interpolation between knots (`api/calibration.py:apply_map` uses `np.interp`), but the plot used step drawing.

**Impact.** The figure misdescribed the map. Numbers were not affected.

**Fix.** `api/calibration.py:plot` now draws straight lines between knots, labelled "isotonic map used by the planner (linear between knots)" (T2 2 Nov 21:17).

**Lesson.** A figure is a claim. Draw exactly what the code computes.

## Part D. Smaller bugs and slips (M30, all fixed)

| Where | Symptom | Root cause | Fix | Source |
|---|---|---|---|---|
| Training | `brew install libomp` needed | LightGBM on macOS needs OpenMP | installed (README §8) | T1 19:11 |
| Training | LightGBM warning on `eval_set` | LightGBM 4.7 API | `eval_X`/`eval_y` in `src/models.py:tune_lgbm`; retrained from scratch, same validation losses | T1 19:22 to 19:24 |
| Logs | "DONE" printed after an interrupt | context manager logged success on exceptions | "ABORTED" status in `src/utils.py:track_run` | T1 summary |
| Verdicts | with 1 seed, NaN CIs read "CI includes 0" | NaN comparisons | "not testable" in `src/evaluate.py:verdict` | T1 summary |
| Report | comparisons listed alphabetically; "1 seeds" | defaults | fixed order (`src/config.py:models_for` order); grammar | T1 summary |
| Figures | naive's red bar matched the negative-decile highlight | colour clash | negative deciles black in `src/evaluate.py:plot_deciles` | T1 20:53 |
| Report code | new functions appended after `if __name__ == "__main__"` | `write_readme` called before it was defined | main block moved to the end of `src/report.py` | T2 29 Oct 17:48 |
| Tests | crossover test failed | wrong arithmetic in the test itself | test fixed; code unchanged | T2 17:50 to 17:51 |
| Notebooks | old verdict text in a saved cell output | outputs not re-run | notebooks re-executed | T2 17:17 to 17:18 |
| Wording | glossary said uplift wins "above" a crossover cost | it wins inside a band (₹10 to ₹45) | window wording; crossover reported with `ahead_window_end` (`reports/tables/cost_crossover.csv`) | T2 18:14, 30 Oct 21:27 |
| Tests | Next/Back test expected `['2']`, got `'2'` | wrong type assumed for a query parameter | assertion fixed | T2 30 Oct 21:29 |
| Planner | download defaulted to "Random" | first option chosen by default | default S-learner, Hillstrom B, 20%, ₹5 | T2 30 Oct 21:39 to 21:52 |
| Product | chart palette failed the colour-blind validator | adjacent colours too close | teal-and-orange palette | T2 2 Nov 19:48 |
| Product | API-down page showed nothing under the banner | no empty state | explanatory empty state on `/plan` and `/customer` | T2 20:04 |
| Product | lock-file re-sort moved existing lines | sorted while inserting | original order restored; additions-only diff | T2 20:08 |
| Product | e2e CSV header assertion failed | column renamed to `uplift_calibrated_pp` | assertion updated | T2 21:05 |
| Product | `scripts/dev.sh` Ctrl-C test from a background shell ignored SIGINT | background shells ignore SIGINT (a test artefact) | verified with a real pseudo-terminal | T2 19:59 to 20:00 |
| Product | `next dev` wrote `web/AGENTS.md` | Next.js tooling | `web/.gitignore` ignores `/AGENTS.md` and `/CLAUDE.md` | T2 21:23 |
| Bundle | re-running the packager changes the checksum | tar archives are not byte-reproducible | commit the checksum file matching the uploaded archive (open) | T2 21:23 |
| Report .docx | diagram row order wrong; system diagram showed FastAPI reading predictions (it does not); forest-plot legend over a row; a blank page | drawing slips | fixed and re-rendered | T2 5 Nov 11:57 to 12:12 |
| Report .docx | an edit script changed nothing | shell escaping | edits redone with the editor | T2 5 Nov 12:11 |
| Timing | evaluation estimated at 25 min, took 4.5 min | it only scores saved models | estimate corrected | T2 28 Oct 23:28 |

## Contradictions still in the repo

These are not code bugs, but the files disagree with each other or with the history. Fix them before submission.

| Where | What it says | What is true | Evidence |
|---|---|---|---|
| README §7 row 7 and §9 flag 1 | "not checked by eye in a browser" | You opened the app on 29 Oct 17:25. Real-browser QA ran and all screenshots were reviewed on 30 Oct 21:41 to 21:52. | `logs/browser_qa.out` (30 Oct 21:52); `reports/screenshots/` |
| `PLAN.md` §1 | Victus for training; Hillstrom "train on spend + visit as secondary"; §2 "Primary experiment: Mens" | M4; visit primary; B primary | `PLAN.md` §15 (partly), README §8, `reports/preregistration.md` |
| `PLAN.md` §15 | "Next (Phases 8 to 10): ... remaining are dashboard polish, slides and rehearsal" | Phase 8, the examiner routes, the product UI, calibration and the report are all done | this chapter; [Chapter 13](13_decision_log.md) |

## Patterns across all the mistakes

1. **Selection on test is the most dangerous mistake here.** It happened once (M04), and it changed a business verdict. Every number you present should be traceable to a choice made on validation.
2. **Order and ties hide bias.** M01 shows a sorted file quietly changing a metric. Shuffle-invariance is a property worth testing.
3. **Models must not grade themselves.** M07 and M08 are the same idea at two levels: ranking quality is not value, and model-valued comparisons are circular.
4. **Generated beats hand-typed.** M16 and the README autogen mean a fix to the code updates the prose.
5. **Look at the output.** M18 and M29 were invisible to tests and obvious to the eye.
6. **Detach, checkpoint, guard.** M24 and M25 cost time but never results, because the pipeline could stop and resume safely.

## In 3 sentences

The mistakes that changed numbers were the top-k tie-break bug, test-chosen budgets, the ₹5 Criteo impression cost, the persona rule gap, and the product's circular, uncalibrated money, and each was fixed in code and guarded by a test. The Qini verdicts were never affected by the tie bug, and the 5-seed results reproduce exactly after the fix. The remaining open items are the persona thresholds on the calibrated scale, clone-safe app tests, the model release, the uncommitted product work, and README flags that still say the app was never checked in a browser.

## Viva traps

**Q: If you had a bug in your metrics, why should we trust any of your results?**

The bug was in top-k metrics (uplift@k, deciles, profit), not in the Qini coefficient, which always treated ties as one block. Every verdict comes from the Qini. After the fix the 5-seed Hillstrom B results recompute to exactly the values reported before (S-learner p raw 0.0104, p Holm 0.0519; `reports/preregistration_deviations.md`). A tie test now guards the fix.

**Q: Your first profit report said targeting beats e-mailing everyone on Hillstrom B. Now you say the opposite at ₹5. Which is it?**

The first claim chose each split's budget on the test set, which is optimistic. With budgets chosen on validation and scored on test, at ₹5 e-mailing everyone wins. The best uplift plan is ₹7,782 per split behind and ahead in only 8 of 30 splits (`reports/tables/cost_curve_by_seed.csv`). Targeting wins only between ₹10 and ₹45 per e-mail (`reports/tables/cost_crossover.csv`).

**Q: Why did the product need calibration if the model is significantly better than naive?**

"Better than naive" is about ranking (Qini). Money is about level: how many extra visits a contact really brings. The raw model's bottom decile predicts 0.08 pp, but the experiment measured 1.21 pp, above the 0.91 pp break-even at ₹5 (`reports/tables/uplift_calibration_summary.json`; ₹5 / ₹548.24). Without calibration the product would wrongly skip customers who pay for themselves.

**Q: Did you change the Criteo cost to make uplift look good?**

No. ₹5 per display impression is a ₹5,000 CPM, and even contacting everyone breaks even at ₹0.59 per impression (`reports/tables/break_even_cost.csv`). At the corrected ₹0.2, naive still beats every uplift model on Criteo profit, and the Criteo verdicts did not move.

## Self-test

1. In the toy tie example, why does taking the top 6 in file order give uplift 0.00 when the true uplift of the block is 0.25?
2. What is the difference between `optimistic_superseded_test_argmax_profit` and `test_profit_at_val_choice_mean` in `reports/tables/profit_summary.csv`, and which one may you present?
3. Name two mistakes in this chapter that tests could not catch, and how they were found instead.
