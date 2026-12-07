# 15. Limitations and threats to validity

Every project has weak points. In a viva, the examiner rewards you for naming them before they do, saying how big each one is, and saying what you did about it. This chapter goes deeper than README section 6 (which lists eight limitations). It is organised the way research methods courses organise it:

- **Internal validity**: is the comparison inside this project fair? Could the analysis itself have produced the result?
- **External validity**: would the result carry over to other customers, countries, times and prices?
- **Measurement**: are the outcomes and rupee values measured well enough?
- **Product caveats**: what the FastAPI + Next.js product can and cannot claim.
- **What I would do with more time or data.**

For each limitation: what it is (plain words), how big it is (with repo numbers), what was done about it, and what remains.

```mermaid
flowchart TD
    L[Limitations] --> I[Internal validity]
    L --> E[External validity]
    L --> M[Measurement]
    L --> P[Product caveats]
    I --> I1[optional stopping]
    I --> I2[best-model labels chosen on test]
    I --> I3[validation reused: tuning, budget, model]
    I --> I4[overlapping splits]
    I --> I5[calibration fitted on test rows]
    I --> I6[persona thresholds on raw seed-42 scale]
    E --> E1[US 2008 e-mail data]
    E --> E2[rupee assumptions]
    E --> E3[Criteo anonymised, 3.6% exposed]
    E --> E4[no Indian data]
    M --> M1[sparse conversion and spend]
    M --> M2[value per visit is noisy]
```

---

## Part A. Internal validity

### A1. Optional stopping (the 30-seed extension)

**Plain words.** If you keep flipping a coin until you get the result you like, the final "result" is biased. Deciding to collect more data *after* looking at the first result is a mild version of this, called optional stopping.

**What happened.** With 5 seeds, Hillstrom B / visit was "marginal": every uplift model beat naive in 5/5 seeds with raw p 0.010 to 0.025, but Holm-adjusted p was 0.052 to 0.054, just above 0.05 (reports/preregistration.md; the S-learner row in README section 5: ΔQini +0.0658, p Holm 0.0519). Only then was a 30-seed extension planned.

**What was done.**

- The extension was **pre-registered** before seeds 47 to 71 existed: hypothesis, test, seeds 42 to 71, alpha, and a promise to report any outcome (reports/preregistration.md, sha256 in logs/preregistration.sha256, registration time 2026-10-29T17:30:14+0530).
- "No further seeds will be added" is written into the registration.
- The 5 already-seen seeds are included in the 30, not retrained.
- **Robustness check:** treating the 5-seed and 30-seed analyses as two looks and doubling every 30-seed Holm p (a Bonferroni split over two looks) still leaves all five Hillstrom B / visit models below 0.05; the largest p Holm 0.0033 becomes 0.0066 (reports/preregistration_deviations.md).

**What remains.** The decision to run a second look was still data-driven. If the 5-seed result had been clearly null, no extension would have been run, so there is a "garden of forking paths" at the level of "which datasets get more seeds" (only Hillstrom was extended; Criteo stays at 5 seeds, about 25 minutes per seed per session notes, decision 8). Three files changed after registration (`src/evaluate.py` reporting, `src/config.py` cost defaults, `src/metrics.py` tie fix); the deviations file shows the confirmatory functions were untouched and that the 5-seed numbers recompute identically (reports/preregistration_deviations.md).

**Power caveat stated in advance.** The Nadeau-Bengio correction multiplies the variance by (1/k + n_test/n_train), and n_test/n_train = 1/3 does not shrink with more seeds (`src/metrics.py:corrected_resampled_ci`). Going from 5 to 30 seeds shrinks the corrected standard error only by about 17%; most of the gain comes from the t critical value, 2.776 at 4 df to 2.045 at 29 df (reports/preregistration.md).

### A2. "Best model" labels are chosen on the test set

**Plain words.** If you run five horses and announce the fastest one, its time is a little lucky by definition.

**What happened.** The "best uplift model" in README section 5 tables (for example "S-learner" for Hillstrom B / visit) is the model with the highest mean **test** Qini (README section 6 item 3). That label is descriptive, not a validated choice.

**How big.** For the confirmatory Hillstrom B / visit result it does not matter much: all five models are significant after Holm (README section 5: ΔQini +0.0405 to +0.0490, all p Holm at most 0.0033). For the 5-seed tables, where many results are "noise" or "marginal", the "best model" column is more inflated.

**What was done.** Holm correction is applied across all five uplift models of each dataset/outcome, so the verdict for the family does not depend on which one is called best. Business choices (budget and model for profit) were moved to validation (see A3).

### A3. Validation rows are reused three times

**Plain words.** The validation set is a "practice exam". We used the same practice exam for three different decisions, so it is a little less fresh each time.

The validation rows of each seed are used for:

1. **Tuning and early stopping** of every LightGBM model: "Fit every grid candidate with early stopping on validation" (`src/models.py:tune_lgbm`); the causal forest is tuned on validation Qini (README section 4).
2. **Budget choice** for profit (`src/simulate.py:choose_on_validation`).
3. **Model choice** for the "best uplift plan" (`src/simulate.py:plans_at_cost`).

**Consequence 1: validation curves are optimistic.** The models were selected to do well on these very rows, so the validation profit curves look better than reality. README section 6 item 3 notes this. Importantly, the **reported test profits are still honest** for the policy "choose on validation": test rows were not used for any choice.

**Consequence 2: choosing the model on validation adds noise and costs money.** This is a point README section 6 misses. On Hillstrom B at ₹5 per e-mail:

- Always using the S-learner, budget chosen on validation: ₹165,280 per split (reports/tables/profit_summary.csv).
- "Best uplift plan" (model and budget chosen on validation): ₹162,031 per split, about ₹3,250 worse (mean of `uplift_best` at cost 5 in reports/tables/cost_curve_by_seed.csv).
- The chosen model is spread across all five: class transformation 10 seeds, standard CT 6, T-learner 5, S-learner 5, causal forest 4 (counts of `uplift_model` at cost 5, same file).

So validation cannot reliably tell the five uplift models apart, and picking a different "winner" per seed adds variance. A fixed, pre-declared model (the S-learner, which the evidence favours) would be a simpler and slightly better plan. The crossover figures use the "best uplift plan" definition, so they slightly understate what a fixed S-learner plan would have earned.

**Consequence 3: budgets are unstable.** On Hillstrom B, every uplift model's validation-chosen budget spans more than 20 pp across seeds (for example S-learner 51% to 100%, p10 to p90 spread 47 pp), so they are labelled "unstable" (profit_summary.csv). The budget recommendation is a property of the noise as much as of the data.

### A4. The 30 splits overlap

**Plain words.** All 30 "repeated experiments" are re-shuffles of the same 42,693 Hillstrom B customers. They are not 30 independent samples.

**How big.** Each seed puts 20% of rows in test. Two different seeds' test sets share on average about 20% of their rows; for seeds 42 and 43 of Hillstrom B, 1,746 of 8,539 test rows are shared (20.4%) (reproduced for this handbook with `src/split.py:load_test_indices`; not stored in a repo file). Training sets overlap much more.

**What was done.** The Nadeau-Bengio corrected resampled t-test was used instead of a plain t-test, which would be far too confident (`src/metrics.py:corrected_resampled_ci`, `src/metrics.py:corrected_resampled_p`). Profit bands and the "p10 to p90" ranges are explicitly labelled "not confidence intervals" (README section 6 item 6; reports/business_summary.md). The "29/30 splits ahead" style counts are **not** 29 independent wins; they describe how consistent the result is across reshuffles of one experiment.

**What remains.** The Nadeau-Bengio correction is an approximation designed for this kind of repeated random splitting; it is not an exact test. The Qini bootstrap bands are a bootstrap of a single test set (seed 42, reports/tables/bootstrap_qini_s42.csv), so they show test-set sampling noise but not training noise.

### A5. Calibration is fitted on the same test rows that produced the evidence

**Plain words.** We used the test rows to measure how good the model is, and then used the same rows again to learn the correction map.

**What happened** (`api/calibration.py` docstring, README section 2c). For each seed, its own test rows are cut into 10 predicted-uplift bins; measured uplift per bin = treated minus control visit rate; an isotonic map is fitted on the 300 pooled points (`api/calibration.py:decile_bins`, `api/calibration.py:fit_map`).

**Why it is acceptable.** The map is used **only** to translate scores into expected visits in the planner, never to choose or rank models (`api/calibration.py` docstring). The Qini verdicts were computed before and without it.

**What remains (four specific issues).**

1. **No held-out check of the map itself.** Nobody has measured how well the map predicts uplift on rows it was not fitted on. A cross-fitted map (fit on 15 seeds, check on the other 15) would answer this.
2. **Applied to a different score.** The map was learned on **single-seed** predictions on held-out rows, but the product applies it to the **mean of 30 models**, most of which trained on any given customer ("Map learned on single-seed predictions on each seed's own test rows; applied to the 30-model mean", reports/tables/uplift_calibration_summary.json `note`). The docstring says the two score distributions have almost the same spread, but this is an approximation.
3. **Pooling hides variation.** The pooled slope is 0.996, but per-seed slopes have p10 to p90 of 0.72 to 1.38 (uplift_calibration_summary.json). Any single split can be badly mis-calibrated; the pooled map is good on average only.
4. **The map is a staircase with steep steps and flat ends.** Between raw -0.246 pp and -0.240 pp the calibrated value jumps from -0.066 pp to +1.11 pp; above raw 10.43 pp the map is clipped at 11.61 pp (knots in reports/tables/uplift_calibration.csv). Small changes in raw score can move a customer across a persona boundary, and no customer can be valued above 11.61 pp.

### A6. Persona thresholds were set on the raw, seed-42 scale

**Plain words.** The cut-offs "high uplift" and "high baseline" were chosen using one model's raw predictions, but the product applies them to a different number (the calibrated 30-model mean).

**What happened.** The thresholds are medians from the seed-42 S-learner on the seed-42 test set: high uplift at least 5.11 pp (median uplift among customers with uplift at least 0), high base at least 10.65% (median baseline) (reports/tables/persona_thresholds.json; `src/explain.py:persona_thresholds`). On that scale the shares were Persuadable 21.8%, Persuadable (high base) 28.0%, Sure thing 21.6%, Lost cause 28.2%, Sleeping dog 0.4%.

The product computes `persona_label(calibrated uplift, baseline)` with the **same** thresholds (`api/scoring.py:Ensemble.label`, `src/explain.py:persona_label`; README section 2c). Because calibration lifts the average by about 0.34 pp and reshapes the scale, the shares move. Scoring the same 8,539 seed-42 test customers through the product gives Persuadable 25.6%, Persuadable (high base) 29.2%, Sure thing 19.6%, Lost cause 24.5%, Sleeping dog 1.08% (reproduced for this handbook with `GET /sample?n=8539` then `POST /score` via FastAPI's TestClient; not stored in a repo file).

**Why it was done anyway.** On the raw scale, negative predictions were measured at about +1.1 to +1.2 pp (bottom decile measured 1.21 pp, uplift_calibration_summary.json), so "Sleeping dog" on raw scores was a misleading label (session notes, decision 17). Calibrated labels are closer to measured reality.

**What remains.** The thresholds were never re-derived on the calibrated scale, and the boundary "uplift < 0" now sits on a steep step of the map (A5 point 4), so the Sleeping dog class is small and fragile. Also, "Sleeping dog" is a model label; no persona has been validated by a test that measures a negative effect in that group. The Streamlit persona pages use the same scoring module (`api/scoring.py`), so both apps agree, but both inherit this mismatch.

### A7. Smaller internal points

- **Tie-breaking bug (fixed).** Before Phase 8, tied scores at a top-k cut were broken in file order; Criteo's file is sorted by treatment and outcome, so this biased uplift@k, deciles and profit, mostly for the transformed-outcome model. Fixed with expected-value interpolation (`src/metrics.py:_expected_cumsums`); the Qini coefficient already grouped ties, so verdicts did not change (README section 4; reports/preregistration_deviations.md). See [Chapter 14](14_mistakes_and_fixes.md).
- **Rounding of contacts differs by one at exact halves.** `src/simulate.py:scenario_curves` uses `np.round` (round half to even), while `api/planning.py:contacts_for_pct` uses round half up. They agree at 20% of 8,539 (1,708) but can differ by one contact when p x n ends in exactly .5. Harmless for the numbers, but worth knowing if asked "is the product identical to the simulation?".
- **Demo customers are not fresh.** Demo rows come from the seed-42 test split, but most of the other 29 models trained on them, so their scores are slightly optimistic (README section 2c; API `SAMPLE_LABEL` "Demo customers from the experiment; scores slightly optimistic", `api/engine.py`).

---

## Part B. External validity

### B1. Hillstrom is one US retailer in 2008

**Plain words.** The models learned how one American retailer's customers reacted to two e-mails, in one short follow-up window, 18 years ago.

- Hillstrom (MineThatData 2008) is an e-mail experiment with 64,000 customers in three arms (reports/cleaning_log.md).
- Features are coarse: recency, past-year spend (in US$), mens/womens purchase flags, newbie, zip code type, channel.
- The heterogeneity found (Womens e-mail lifts visits by +7.3 pp for past womens buyers vs +1.1 pp for others, README section 5) is specific to *that* e-mail's content. A different e-mail would have different persuadables.
- Customer behaviour, e-mail fatigue and inbox filtering in 2026 are different.

**What remains.** The product scores only customers "similar to those in the training data" and flags out-of-range rows (`api/validation.py`; About page "Honest limits"). Even an in-range Indian customer is not "similar" in any causal sense.

### B2. Rupee values are assumptions

- FX fixed at ₹85 per US$ (`FX_INR_PER_USD` in `src/simulate.py`).
- Value per visit is US control-arm spend per visit converted to rupees, which assumes Indian visitors spend the same in dollar terms as US visitors in 2008. There is no basis for that, and no attempt to adjust for purchasing power.
- ₹500 per Criteo conversion and ₹5 per e-mail / ₹0.2 per impression are stated assumptions (`src/config.py`).
- Real Indian e-mail and display costs: UNKNOWN (would come from an Indian ESP pricing page or ad-platform rate card; none is in the repo).

**What was done.** The cost crossover over ₹1 to ₹50 (and ₹0.05 to ₹2 for Criteo) and the fact that every conclusion depends only on cost / value mean a reader can plug in their own numbers ([Chapter 10](10_business.md)). The product lets the user set both.

### B3. Criteo: anonymised and mostly unexposed

- Features f0 to f11 are anonymised (reports/tables/criteo_overview.json), so no explanation or persona has meaning; the product excludes Criteo (README section 2c).
- Only 3.60% of treated Criteo users were actually exposed to an ad (`exposure_rate` treated 0.03597, reports/tables/dataset_stats.json). `exposure` is post-treatment, so it is excluded from features (reports/cleaning_log.md). The measured effect is therefore an **intention-to-treat** effect of being assigned to the ad group, heavily diluted. The effect of actually seeing an ad would be larger, but estimating it needs instrumental-variable methods that the project does not use.
- 30% seeded sample (4,195,302 of 13,979,592 rows), 5 seeds only.
- Licence CC BY-NC-SA 4.0 (README section 9), which restricts commercial reuse.

### B4. No Indian data

No randomised marketing experiment from an Indian retailer is publicly available (author's planning-stage decision; README section 6 item 5). The rupee framing is a presentation device, not an Indian result. The product's About page says "Only a controlled test on your own customers can measure the real effect" (`web/app/about/page.tsx`).

### B5. No cross-dataset transfer

The models are not transferred between datasets. What is consistent across datasets is a **conclusion**: uplift helps where the effect truly varies and naive's ranking misses it (Hillstrom B), and does not help where it does not (Hillstrom A) or where naive and uplift rankings nearly coincide (Criteo, Spearman 0.87 / 0.81) (README section 6 item 8; README section 5 Rank overlap).

---

## Part C. Measurement

### C1. Conversion and spend are too sparse

- Hillstrom control conversion rate 0.573%; treated 0.884% (B) and 1.253% (A) (README section 5 Data).
- That is 19 to 57 buyers per arm per test split (PLAN.md section 15).
- With so few buyers, Qini differences for conversion and spend are noise in every 30-seed comparison (README section 5: "Hillstrom A / conversion: 5 noise ... Hillstrom B / spend: 3 noise").
- So money for Hillstrom is priced on **visits**, a proxy. An extra visit is not an extra sale.

### C2. Value per visit is noisy and is not campaign-specific

The two Hillstrom experiments share the same 21,306 "No E-Mail" customers. Over all of them, value per visit is US$13,908.33 / 2,262 visits x ₹85 = ₹522.64. The values actually used, ₹548.24 (B) and ₹504.21 (A), come from the seed-42 train rows of each dataset's split, and differ only because different control customers fell into train (reproduced for this handbook with `src/data.py:load_dataset` and `src/split.py:load_train_val`; stored values in reports/tables/sim_assumptions.json). Recomputed over all 30 Hillstrom B seeds, the value ranges from about ₹409 to ₹639, median ₹509 (reproduced the same way, not stored).

**Consequences.**

- README section 4 and section 5 present "₹504 per visit (A)" and "₹548 per visit (B)" as if they described the campaigns; they describe one split.
- A ±20% swing in value per visit moves every rupee crossover by the same ±20% (cost / value invariance, [Chapter 10](10_business.md)).
- Spend is heavy-tailed (a few big buyers), which is why the per-seed value swings so much.

**Better choice.** Average the value over the 30 seeds' training control rows (median about ₹509) and report the range alongside it, so the rupee numbers do not depend on one split. Test control rows should stay out of it, so the test set is never touched.

### C3. Visits are a proxy for value

Valuing an extra visit at the average spend per visit assumes the extra (persuaded) visitors spend like ordinary visitors. Persuaded visitors may be browsers who spend less. This would make all rupee profits optimistic. The data cannot answer this because incremental spend is too noisy (C1).

### C4. Single outcome window

Hillstrom outcomes are measured over one short follow-up window after the e-mail (its exact length is UNKNOWN in the repo files; it would come from the MineThatData 2008 challenge description). Long-term effects (unsubscribes, fatigue, later purchases) are not measured, so "e-mail everyone" ignores the cost of annoying people.

---

## Part D. Product caveats

| caveat | evidence |
|---|---|
| Only Hillstrom B / visit is served; Criteo excluded | README section 2c "Model scope" |
| Every KPI is a model estimate (calibrated), not a measured result | API disclaimers in `api/engine.py`; About page "Honest limits" |
| The measured card is the held-out experiment's average, not a measurement on the user's customers | `api/planning.py:measured_at` reads cost_curve_by_seed.csv |
| Reasons come from a surrogate of the seed-42 model: R² about 1.0 vs that model, about 0.86 vs the 30-model mean | README section 2c |
| "Spread" is the std of 30 overlapping-split models: model disagreement, not a confidence interval | `api/scoring.py` docstring; API disclaimer |
| `history` must be entered in US$ (as in training), not rupees | `api/engine.py` FEATURE_INFO |
| Out-of-range rows are flagged, unseen categories rejected | `api/validation.py`; `tests/test_api.py:test_row_level_errors_do_not_block_good_rows` |
| Uplift calibration map clipped at 11.61 pp at the top | reports/tables/uplift_calibration.csv |
| The product and calibration work after 1 Nov are not committed; the model bundle release has not been created | session notes (timeline and decision 21) |
| Performance numbers come from one machine and one run (50,000 rows: 5,554 ms upload to response, 5,846,748 bytes, slider median 22.3 ms) | reports/product_perf.json |

The product is a planning and teaching tool. It cannot tell a real retailer what will happen to *their* customers; it can tell them which of their customers look like the persuadable ones in Hillstrom B, and roughly how much a targeted list would be worth under their own price assumptions.

---

## Part E. What I would do with more time or data

**With the same data:**

1. **Fix the model in advance for profit.** Use the S-learner only for the business plan (A3) and report the gain over the "best uplift plan" selection.
2. **Cross-fit the calibration map.** Fit on half the seeds, evaluate on the other half; report calibration error on rows the map never saw (A5).
3. **Re-derive persona thresholds on the calibrated 30-model scale**, and test whether the "Sleeping dog" group shows a measured negative effect (A6).
4. **Value per visit averaged over the 30 seeds' training control rows, with its range**, so the rupee numbers do not depend on one split (C2).
5. **A truly untouched final test set**: hold out, say, 10% of customers once, never used by any of the 30 seeds, and report the final plan on it. This removes the overlapping-split and reuse issues for the headline business number.
6. **Run Criteo to 30 seeds** (about 25 minutes per seed, session notes) to make the Criteo comparison as strong as Hillstrom's.
7. **Use exposure properly on Criteo** with an instrumental-variable estimate of the effect of actually seeing an ad (B3).

**With new data:**

1. **A small randomised pilot on Indian customers**: e-mail a random half of a retailer's list, measure visits and purchases. This would give real rupee values, real costs, and a true external test of the Hillstrom-trained ranking (B1, B4).
2. **Longer outcome windows** to price unsubscribes and fatigue (C4).
3. **More buyers** (a larger experiment) so that uplift can be modelled on conversion and spend directly instead of visits (C1).
4. **Repeated campaigns** to test whether persuadables stay persuadable over time.

---

## In 3 sentences

The main internal threats are a disclosed optional-stopping second look (mitigated by pre-registration and a doubled-p check that still passes), repeated use of validation rows for tuning, budget and model choice (which keeps test profits honest but makes model choice noisy, costing about ₹3,250 per split on Hillstrom B at ₹5), overlapping splits (handled by the Nadeau-Bengio correction, not removed), and a calibration map fitted on the same test rows and applied to a different score than it was learned on. External validity is limited because the data is a 2008 US e-mail experiment plus an anonymised, mostly unexposed European ad experiment, and every rupee figure is an assumption, including a value per visit that depends on one random split. The product is honest about this (model estimates labelled, naive valued only with measured results, out-of-range rows flagged), and the clear next step is a small randomised pilot on real Indian customers.

## Viva traps

1. **"You added seeds until it became significant. Isn't that p-hacking?"** It is optional stopping, and I disclose it. The 30 seeds, the test and alpha were registered before the new seeds existed, with a promise to report any result and to add no more seeds. Even doubling every Holm p for two looks, the largest goes from 0.0033 to 0.0066, still below 0.05 (reports/preregistration_deviations.md).
2. **"Your calibration uses the test set. So your test results are contaminated?"** No. The Qini verdicts and business tables were computed without the map. The map only converts scores into expected visits in the planner, and never chooses or ranks models. What is true is that the map itself has no held-out check, and it is applied to the 30-model mean rather than the single-seed scores it was fitted on.
3. **"29 of 30 splits agree. That is overwhelming evidence?"** The 30 splits reshuffle the same 42,693 customers; test sets share about 20% of rows. 29/30 shows consistency across reshuffles, not 29 independent replications. The significance claim rests on the corrected t-test, not on the count.
4. **"Why are the two Hillstrom visits worth different amounts?"** They should not be. Both experiments share the same control customers, worth ₹522.64 per visit over all of them. ₹548 and ₹504 come from different seed-42 train subsets, and across seeds the value ranges from about ₹409 to ₹639. Because profit depends only on cost / value, this moves the rupee crossover proportionally but not the conclusions.

## Self-test

1. Name the three different decisions for which each seed's validation rows were used, and explain which reported numbers are and are not affected by that reuse.
2. Why does the Nadeau-Bengio correction not become negligible as the number of seeds grows, and what does that imply for the value of adding seeds?
3. Give two reasons why the product's persona shares differ from those in reports/tables/persona_thresholds.json, even on the same 8,539 customers.
