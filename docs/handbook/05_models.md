# 05. Models

This chapter explains the six scoring methods, each the same way: idea, maths, a hand calculation on the same six made-up customers, pros and cons, and code. Then come the tuning grids, the chosen parameters and the training pipeline.

If "uplift", "treated/control" or "potential outcomes" are still fuzzy, read [Chapter 2](02_causal_basics.md) first. How the scores are judged (Qini, AUUC, deciles) is [Chapter 6](06_evaluation.md).

| Key in code | Name | One-line idea | Class |
|---|---|---|---|
| `naive` | Naive response model | Predict who visits, ignore the e-mail | `src/models.py:NaiveResponseModel` |
| `tlearner` | T-learner | Two models (treated, control), subtract | `src/models.py:TLearner` |
| `slearner` | S-learner | One model with "treated?" as a feature, flip it, subtract | `src/models.py:SLearner` |
| `ct_standard` | Class transformation (standard 50/50) | Relabel rows, classify, rescale | `src/models.py:ClassTransformationModel` |
| `ct` | Class transformation (transformed outcome) | Reweighted target whose average is the uplift | `src/models.py:TransformedOutcomeModel` |
| `cf` | Causal forest | Forest that splits on differences in effect, after removing predictable noise (double ML) | `src/models.py:CausalForestModel` |

Labels come from `src/config.py:MODEL_LABELS`. Every model has a `score(X)` method (for example `src/models.py:SLearner.score`) that returns the number used to rank customers (higher = contact first), so the evaluation code treats all six the same way.

---

## The toy data set used all chapter

**Toy example (made-up numbers, not from the data).** Six customers. One feature: are they a **recent** buyer (group R) or a **lapsed** buyer (group L)? Four got the e-mail (treated, t = 1), two did not (control, t = 0). The outcome is whether they visited the website (y = 1) or not (y = 0).

| Customer | Group (x) | Treated t | Visited y |
|---|---|---|---|
| A | R (recent) | 1 | 1 |
| B | R (recent) | 1 | 1 |
| C | R (recent) | 0 | 1 |
| D | L (lapsed) | 1 | 1 |
| E | L (lapsed) | 1 | 0 |
| F | L (lapsed) | 0 | 0 |

Facts we can read off by hand:

- Treatment share p = 4/6 = 0.667. This is deliberately **unequal**, like Criteo (about 85% treated), so the difference between the two class-transformation versions shows.
- Group R: treated visit rate 2/2 = 1.0, control visit rate 1/1 = 1.0, so the group's uplift is 1.0 - 1.0 = **0**. These are "sure things": they visit with or without the e-mail.
- Group L: treated visit rate 1/2 = 0.5, control visit rate 0/1 = 0, so the group's uplift is **+0.5**. These are the "persuadables".
- Overall average treatment effect (ATE): treated rate 3/4 = 0.75 minus control rate 1/2 = 0.5, so **0.25**.

The right answer for any targeting method is: **contact group L first**. Keep this in mind as each model is tried.

For the tree-based models below, assume (as a stand-in) that the tree makes one split on the group, so each leaf predicts its group's average. Real LightGBM fits hundreds of small trees, but the uplift arithmetic is the same.

---

## 1. Naive response model

**Intuition.** A shop assistant who only remembers "who usually buys" and sends the coupon to them. It never asks whether the coupon changed anything. This is what a normal "who will click" campaign model does, and it is the baseline the project must beat.

**Definition.** Train a classifier on every row (treated and control mixed), using the features only. The treatment flag is not given to the model.

**Formula.**
score(x) = P(Y = 1 | X = x)

**Toy example.** The model sees six rows and the group label only.
- Group R: visits 1, 1, 1, so score = 3/3 = **1.00**.
- Group L: visits 1, 0, 0, so score = 1/3 = **0.33**.

It ranks R first. That is exactly wrong: R's uplift is 0. The naive model happily spends the budget on sure things.

**Pros.** Simple, stable, uses all rows, and its score can correlate with uplift when heavy responders also respond more to ads (as on Criteo, below).

**Cons.** It answers the wrong question. It cannot tell sure things from persuadables, and it can never flag a "sleeping dog" (someone the contact puts off).

**Code.** `src/models.py:NaiveResponseModel`. `src/models.py:NaiveResponseModel.fit` calls `src/models.py:tune_lgbm` with tag `"naive"` on all training rows. `src/models.py:NaiveResponseModel.predict` (and `src/models.py:NaiveResponseModel.score`) return `src/models.py:predict_lgbm`, which is `predict_proba(X)[:, 1]` for a classifier or the predicted amount for a regressor (spend). The task (classification or regression) is chosen per outcome in `src/train.py:train_dataset`.

**In our results.**
- Hillstrom B / visit, 30 seeds: naive Qini 0.0171 ± 0.0153 against S-learner 0.0661 ± 0.0169 (source: reports/tables/master_results_30seed.csv). The naive model is close to random here.
- Criteo / visit, 5 seeds: naive Qini 0.0821 ± 0.0022, close to the S-learner's 0.0880 ± 0.0032 (source: reports/tables/master_results.csv). The reason is overlap: on seed 42 the S-learner's ranking has Spearman correlation 0.874 with the naive ranking (source: reports/tables/overlap.csv).
- Criteo / conversion: naive has the best mean Qini of all models, 0.1950 ± 0.0192 (source: reports/tables/master_results.csv). The project reports this loss openly.

---

## 2. T-learner (two-model approach)

**Intuition.** Hire two forecasters. One studies only people who got the e-mail, the other only people who did not. For a new customer, ask both and subtract: "with e-mail I expect 30% chance, without 20%, so the e-mail adds 10 points."

**Definition.** Fit one outcome model on treated rows, one on control rows. Uplift is the difference of their predictions.

**Formula.**
- μ1(x) = E[Y | X = x, T = 1], fitted on treated rows only
- μ0(x) = E[Y | X = x, T = 0], fitted on control rows only
- uplift τ(x) = μ1(x) - μ0(x)

**Toy example.**
- Treated model (rows A, B, D, E): group R has A, B with visits 1, 1, so μ1(R) = 1.0. Group L has D, E with visits 1, 0, so μ1(L) = 0.5.
- Control model (rows C, F): μ0(R) = 1.0 (C visited), μ0(L) = 0.0 (F did not).
- Uplift: τ(R) = 1.0 - 1.0 = **0**, τ(L) = 0.5 - 0.0 = **+0.5**.

Correct ranking: L first.

**Pros.** Easy to explain; any classifier works; valid at any treatment share, because each model sees one arm.

**Cons.**
- Each model sees only part of the data. On Criteo the control arm is only about 15% of rows, so μ0 is learned from far fewer examples than μ1.
- The two models make independent errors. Uplift is a small difference between two big numbers, so their errors do not cancel. They can add up.
- The two models may be regularised differently (different tree counts), which shows up as fake uplift. In our seed-42 Hillstrom A / visit run the treated model stopped at 214 trees and the control model at 61 (source: models/params.json).

**Code.** `src/models.py:TLearner`. In `src/models.py:TLearner.fit`, the boolean mask `t == 1` selects treated rows; `X[tr1]` and `X[~tr1]` are passed to two separate `src/models.py:tune_lgbm` calls with tags `tlearner_treated` and `tlearner_control`. Each arm is early-stopped on **its own arm's** validation rows. `src/models.py:TLearner.predict_arms` returns both predictions; `src/models.py:TLearner.predict_uplift` subtracts. `src/models.py:TLearner.best_params_` reports two parameter sets.

**In our results.**
- Hillstrom B / visit, 30 seeds: Qini 0.0606 ± 0.0133, significantly better than naive after Holm, 30/30 wins (source: reports/tables/vs_naive_30seed.csv).
- Criteo / conversion, 5 seeds: Qini 0.1453 against naive's 0.1950, **significantly worse** than naive after Holm, p Holm 0.0079 (source: reports/tables/vs_naive.csv). Conversion is rare (0.305% of treated and 0.191% of control rows in the 30% sample, source: reports/tables/criteo_ate.csv), so the separate arm models are very noisy.

---

## 3. S-learner (single-model approach)

**Intuition.** One forecaster who studies everyone, but is told for each person whether they got the e-mail. For a new customer, ask twice: "pretend they got it" and "pretend they did not". The difference is the uplift.

**Definition.** One model on features plus a `treatment` column. At prediction time, set the column to 1 for everyone, then to 0, and subtract.

**Formula.**
- f(x, t) = E[Y | X = x, T = t], one model
- uplift τ(x) = f(x, 1) - f(x, 0)

**Toy example (stand-in tree).** A tree only splits where it reduces the loss. In group R everyone visited, so splitting R by treatment gains nothing and the tree does not do it. In group L the visits differ, so the tree splits L by treatment.
- Leaf R (both arms together): A, B, C visited, so f(R, 1) = f(R, 0) = 1.0.
- Leaf (L, t = 1): D, E, so f(L, 1) = 0.5. Leaf (L, t = 0): F, so f(L, 0) = 0.0.
- Uplift: τ(R) = 1.0 - 1.0 = **0** for A, B and C. τ(L) = 0.5 - 0.0 = **+0.5**.

Correct ranking. But note A, B and C get an uplift of **exactly 0**, all tied, not because their effect was measured as zero but because the model never looked at treatment for them.

**The S-learner tie weakness.** If the treatment effect is small compared with the effect of the features, gradient-boosted trees may rarely or never split on `treatment`. Wherever no tree splits on it, f(x, 1) = f(x, 0) exactly, so the uplift is exactly 0. In the extreme case (no tree uses `treatment` at all) every customer is tied at 0 and the ranking is meaningless. The docstring of `src/models.py:SLearner` warns about this: "many customers get an uplift of exactly 0 (ties)". Ties matter for evaluation, because a tied block has no natural order; [Chapter 6](06_evaluation.md) explains how the metrics handle them.

**Did it happen here?** Mostly not. The share of seed-42 test customers with S-learner uplift exactly 0 is 0% on every dataset and outcome except Hillstrom B / spend, where it is 11% (source: reports/phase5_summary.md, section 5). A check of the saved predictions agrees: on Hillstrom B / visit the largest block of identical S-learner scores holds 0.23% of customers, on Criteo / visit 1.54% (recomputed for this handbook from data/processed/predictions/s42/hillstrom_b.parquet and criteo.parquet). So the weakness is real in theory and must be known for the viva, but in this project the model that produced heavy ties was the transformed-outcome model (section 5 below), not the S-learner.

**Pros.** Uses all rows in one model, so the treated and control parts share what they learn about the baseline. Errors in the baseline cancel when you subtract, because both predictions come from the same trees.

**Cons.** Regularisation pulls the effect towards zero (the tie weakness above). The model is optimised to predict visits, not uplift, so it will spend its splits on strong baseline features first.

**Code.** `src/models.py:with_treatment` copies X and appends a float32 `treatment` column (a scalar sets the same value for every row). `src/models.py:SLearner.fit` tunes one LightGBM on `with_treatment(X, t)`, early-stopped on `with_treatment(X_val, t_val)`. `src/models.py:SLearner.predict_uplift` returns `predict_lgbm(model, with_treatment(X, 1)) - predict_lgbm(model, with_treatment(X, 0))`. A sign test exists: `tests/test_phase5.py:test_slearner_uplift_sign` checks that a positive (or negative) synthetic effect gives a positive (or negative) mean uplift.

**In our results.** The S-learner is the project's main result (PLAN.md section 1, README.md).
- Hillstrom B / visit, 30 seeds: highest mean Qini, 0.0661 ± 0.0169; ΔQini over naive +0.0490, 95% CI [+0.0248, +0.0733], 30/30 wins, p Holm 0.0014 (source: reports/tables/vs_naive_30seed.csv).
- Criteo / visit, 5 seeds: highest mean Qini, 0.0880 ± 0.0032; 5/5 wins over naive, but p Holm 0.0854, so only "marginal" (source: reports/tables/vs_naive.csv).
- It is also the model the product UI scores with: `api/scoring.py:Ensemble` averages the 30 Hillstrom B seed S-learners (see [Chapter 12](12_product_ui.md)).

---

## 4. Class transformation, standard 50/50 version

**Intuition.** Turn the uplift problem into an ordinary yes/no classification problem with a clever relabelling. A row gets label 1 if it is "good news for the e-mail": a treated person who visited, or a control person who did not visit. If the arms are exactly half and half, the probability of label 1 tells you the uplift.

**Definition (Jaskowski and Jaroszewicz 2012).**
z = 1 if (t = 1 and y = 1) or (t = 0 and y = 0), else z = 0.
Fit a classifier for P(z = 1 | x). Uplift = 2 P(z = 1 | x) - 1.

**Why it works only at 50/50.** Write m1 = P(Y = 1 | x, T = 1) and m0 = P(Y = 1 | x, T = 0), and let p be the treatment share. Then

P(z = 1 | x) = p · m1 + (1 - p) · (1 - m0).

With p = 0.5 this is 0.5 · m1 + 0.5 - 0.5 · m0 = 0.5 · (m1 - m0) + 0.5, so 2 P(z = 1 | x) - 1 = m1 - m0, the uplift. With any other p the identity breaks.

**Toy example (p = 4/6, unequal on purpose).**
- Labels: A (t1, y1) z = 1; B (t1, y1) z = 1; C (t0, y1) z = 0; D (t1, y1) z = 1; E (t1, y0) z = 0; F (t0, y0) z = 1.
- Group R: z = 1, 1, 0, so P(z = 1) = 2/3, uplift = 2 × 0.667 - 1 = **0.333**.
- Group L: z = 1, 0, 1, so P(z = 1) = 2/3, uplift = **0.333**.
- Overall: 4 of 6 rows have z = 1, so 2 × 0.667 - 1 = 0.333, against the true ATE of 0.25.

The standard version gives R and L **the same score**. It cannot tell sure things from persuadables here, and it overstates the average effect. The formula above explains why: for R, p · 1 + (1 - p) · 0 = 0.667; for L, p · 0.5 + (1 - p) · 1 = 0.333 + 0.333 = 0.667. (These numbers were checked with `src/models.py:ClassTransformationModel.target` in the project venv.)

**A Criteo-sized warning (toy example).** Suppose p = 0.85 and the e-mail does nothing: both arms visit 5% of the time. Then P(z = 1) = 0.85 × 0.05 + 0.15 × 0.95 = 0.0425 + 0.1425 = 0.185, and the "uplift" is 2 × 0.185 - 1 = **-0.63**. A model with zero effect would be reported as hugely harmful. That is why this version is never run on Criteo.

**Pros.** Any classifier works; only one model; easy to code.

**Cons.** Biased unless the split is 50/50 (and, strictly, 50/50 within every kind of customer). The relabelled target is mostly noise when the outcome is rare.

**Code.** `src/models.py:ClassTransformationModel.target` builds z as `y * t + (1 - y) * (1 - t)`. `src/models.py:ClassTransformationModel.fit` computes the treatment share and logs a warning if it is more than 0.05 away from 0.5, then tunes a classifier with tag `ct_standard`. `src/models.py:ClassTransformationModel.predict_uplift` returns `2 * P(z=1) - 1`. `tests/test_phase5.py:test_standard_ct_target` checks the labels on four rows.

**Where it is used: `src/config.py:models_for`.** This function decides which models apply to a dataset and outcome:
- naive, T-learner, S-learner always;
- class transformation only for binary outcomes (not spend);
- the standard 50/50 version only if the dataset family is `hillstrom`;
- causal forest always.

Hillstrom's arms are almost exactly half and half: the train treatment share was 0.49998 for A and 0.50092 for B on seed 42 (source: models/params.json, the `p` stored with the `ct` model). Criteo's is 0.8503 on seed 42 (same file), so `ct_standard` never runs there; params.json has no `ct_standard` entry for Criteo in any seed.

**In our results.**
- Hillstrom B / visit, 30 seeds: Qini 0.0575 ± 0.0169, significantly better than naive after Holm (29/30 wins, p Holm 0.0033) (source: reports/tables/vs_naive_30seed.csv). It is the lowest of the five uplift models there.
- Hillstrom B / conversion: Qini -0.0268 ± 0.0818, worse than random on average (source: reports/tables/master_results_30seed.csv). Early stopping kept only 2 trees on seed 42 (1 tree for Hillstrom A / conversion) (source: models/params.json): validation loss stopped improving almost at once, so the model found nothing to learn in the rare-buyer label.
- Its scores are lumpy: 588 distinct values over 8,539 Hillstrom B test customers on seed 42, with 6.6% sharing one value (recomputed from data/processed/predictions/s42/hillstrom_b.parquet).

---

## 5. Class transformation, transformed-outcome version

**Intuition.** Give every row a "vote" for the e-mail. A treated visitor votes **for** it, a control visitor votes **against** it (they visited without the e-mail). The votes are weighted by how rare each arm is, so the smaller arm is not drowned out. Average the votes among similar customers and you get their uplift, whatever the split.

**Definition.**
z = y · (t - p) / (p · (1 - p))

- Treated row (t = 1): z = y / p.
- Control row (t = 0): z = -y / (1 - p).
- Then fit a **regression** model for E[z | x]. Its prediction is the uplift.

**Why it is unbiased for any p.** Under random assignment, for customers like x:

E[z | x] = p · E[Y / p | x, T = 1] + (1 - p) · E[-Y / (1 - p) | x, T = 0] = m1 - m0.

The p in the weight cancels the p in the share. Nothing requires p = 0.5.

**Toy example (p = 4/6 = 0.667).**
- Treated visitor: z = 1 / 0.667 = 1.5. Control visitor: z = -1 / 0.333 = -3. Non-visitor: z = 0.
- A = 1.5, B = 1.5, C = -3, D = 1.5, E = 0, F = 0.
- Group R: (1.5 + 1.5 - 3) / 3 = **0**. Group L: (1.5 + 0 + 0) / 3 = **0.5**.
- Overall mean of z: (1.5 + 1.5 - 3 + 1.5) / 6 = 1.5 / 6 = **0.25**, exactly the ATE.

It matches the T-learner, and unlike the standard version it separates R from L. (Checked with `src/models.py:transformed_outcome` in the project venv.)

In this toy every group happens to have the same treatment share as the whole sample, so the match is exact. On real finite samples "unbiased" means "right on average over many random assignments", not "right in every sample".

**On Criteo.** With p = 0.85, a treated visitor gets z = 1/0.85 = 1.176 and a control visitor gets z = -1/0.15 = -6.667. These exact values are asserted in `tests/test_phase5.py:test_transformed_outcome_formula`. `tests/test_phase5.py:test_transformed_outcome_mean_is_ate_with_unequal_split` simulates 400,000 rows at p = 0.85 and checks that the mean of z equals the ATE.

**Why Criteo needs this version.** Criteo's 30% sample has 3,567,204 treated and 628,098 control rows (source: reports/tables/criteo_overview.json), a share of 0.850. The standard version would be biased (see the -0.63 toy warning above). The transformed outcome is the only class-transformation method that is valid there.

**Pros.** Valid for any treatment share. One model. The model directly targets uplift, not visits.

**Cons.**
- **High variance.** One control visitor on Criteo contributes -6.667, more than five times the weight of a treated visitor. The target is mostly zeros with rare large positive and negative spikes, which makes it hard to fit.
- **Lumpy predictions (heavy ties).** On the seed-42 Criteo test set, 37.3% of customers share a single `ct` score for visit and 89.4% for conversion (recomputed from data/processed/predictions/s42/criteo.parquet). The regressor learned a few distinct values and put most people in one leaf. This is what made the tie-break bug in [Chapter 6](06_evaluation.md) matter.

**Code.** `src/models.py:transformed_outcome` computes z (and raises `ValueError` if p is not strictly between 0 and 1; tested by `tests/test_phase5.py:test_transformed_outcome_rejects_bad_share`). `src/models.py:TransformedOutcomeModel.fit` sets `p_` to the **train** treatment share, builds z for train and validation with that same p, and tunes a `"regression"` LightGBM (loss l2) with tag `ct`. `src/models.py:TransformedOutcomeModel.predict_uplift` is just `model.predict(X)`. `src/models.py:TransformedOutcomeModel.best_params_` also stores p, which is where the 0.8503 and 0.50 shares above come from.

**In our results.**
- Criteo / visit, 5 seeds: Qini 0.0819 ± 0.0016, no different from naive (ΔQini -0.0002, p Holm 1.000) (source: reports/tables/vs_naive.csv).
- Criteo / conversion: Qini 0.1484, marginal and worse than naive (p raw 0.035, p Holm 0.105) (source: same file).
- Hillstrom B / visit, 30 seeds: Qini 0.0607 ± 0.0154, significant after Holm (source: reports/tables/vs_naive_30seed.csv).
- Head to head with the standard version on Hillstrom B / visit (5 seeds): 0.0702 ± 0.0155 vs 0.0674 ± 0.0119 (source: reports/phase5_summary.md, section 5). At 50/50 the two are expected to agree, and they roughly do.

---

## 6. Causal forest (EconML CausalForestDML)

**Intuition.** A random forest, but each split is chosen to separate customers whose **effect** differs, not customers whose outcome differs. Before splitting, "double machine learning" first subtracts the part of the outcome that is predictable anyway (baseline visit rate) and the part of treatment that is predictable (the propensity). What is left is the clean signal: "did this person do better than expected, and were they treated more than expected?"

**Definition.** EconML's `CausalForestDML` combines:
1. **Nuisance models**, fitted with cross-fitting (each row's prediction comes from a model that did not train on it):
   - outcome model m(x) = E[Y | X = x] (in this project a LightGBM regressor),
   - propensity model e(x) = P(T = 1 | X = x).
2. **Residuals**: ỹ = y - m(x), t̃ = t - e(x).
3. **A generalised random forest** on the residuals. In each leaf, the effect is the residual-on-residual slope.

**Formula.** The model assumes Y = θ(X) · T + g(X) + noise (Robinson's partially linear form). In a leaf (or with forest weights α_i(x) that say how often row i shares a leaf with x):

θ(x) = Σ α_i(x) · ỹ_i · t̃_i / Σ α_i(x) · t̃_i²

Each tree uses only `src/config.py:CF_MAX_SAMPLES` = 0.45 of the rows, and half of those are kept for "honest" estimates: the rows that choose the splits are not the rows that estimate the leaf values (comment in `src/config.py`).

**Toy example (stand-in nuisance models).** Use the naive group means as m(x): m(R) = 1.0, m(L) = 0.333. Use a constant propensity e = 4/6 = 0.667 (the project's `"constant"` option, a `DummyClassifier(strategy="prior")`). So t̃ = 1 - 0.667 = 0.333 for treated rows and 0 - 0.667 = -0.667 for control rows. Assume the forest puts R and L in separate leaves.

- Leaf R: ỹ = 1 - 1 = 0 for A, B and C, so the numerator is 0 and θ(R) = **0**.
- Leaf L:
  - D: ỹ = 1 - 0.333 = 0.667, t̃ = 0.333, product 0.222.
  - E: ỹ = 0 - 0.333 = -0.333, t̃ = 0.333, product -0.111.
  - F: ỹ = 0 - 0.333 = -0.333, t̃ = -0.667, product 0.222.
  - Numerator = 0.222 - 0.111 + 0.222 = 0.333. Denominator = 0.111 + 0.111 + 0.444 = 0.667.
  - θ(L) = 0.333 / 0.667 = **0.5**.

Same answer as the T-learner and the transformed outcome. The real forest differs in three ways: m(x) is cross-fitted (2 folds), splits are chosen to maximise differences in θ, and the result is averaged over 100 trees.

**Pros.** Designed for effect heterogeneity; honest estimation; the DML step makes it robust to a moderately wrong outcome model; can work on observational data with a fitted propensity. It also gives its own feature importance (used in [Chapter 9](09_explanations.md)).

**Cons.** Slow and memory-hungry on millions of rows; more settings; per-customer confidence intervals cost extra (turned off here with `inference=False`). And, in this project, it did not beat the simpler meta-learners (see the reframe below).

**Code.**
- `src/models.py:nuisance_y_params` builds the outcome model's LightGBM settings by **reusing the naive model's tuned** `num_leaves`, `learning_rate` and tree count, because m(x) = E[Y | X] is exactly what the naive model predicts. This is why `src/train.py:train_dataset` makes sure the naive model exists before the forest.
- `src/models.py:make_causal_forest` builds the estimator: `model_t` is `DummyClassifier(strategy="prior")` for `"constant"` or a small LGBMClassifier for `"lgbm"`; `n_estimators=CF_N_ESTIMATORS` (100), `min_samples_leaf` from the grid, `max_samples=CF_MAX_SAMPLES` (0.45), `cv=CF_CV_FOLDS` (2), `discrete_treatment=True`, `inference=False`.
- `src/models.py:tune_causal_forest` fits each grid candidate (on a seeded subsample if `tune_rows` is set) and scores it by **Qini on the validation rows**, not by a loss, because the forest has no simple validation loss for uplift. Results are checkpointed.
- `src/models.py:CausalForestModel` wraps the estimator so `src/models.py:CausalForestModel.predict_uplift` (which calls `est.effect(X)`) and `src/models.py:CausalForestModel.score` work like the other models. `src/models.py:CausalForestModel.fit` is used for Hillstrom: tune and fit in the same process on all train rows.
- `src/models.py:cf_child_job` is used for Criteo's big final fit. It runs in a separate process watched by `src/utils.py:run_with_limits` (time and RAM caps), loads only train/val rows itself, fits on a seeded subsample of `n_rows` (`src/models.py:subsample_rows`), and writes the artifact.
- `src/train.py:train_cf` chooses the path: Hillstrom in-process; Criteo tunes on `src/config.py:CF_TUNE_ROWS` = 400,000 rows, then the child job fits on `src/train.py:cf_rows` rows.
- Tests: `tests/test_phase5.py:test_cf_predict_shape_and_sign` checks the output shape, a positive mean on a positive synthetic effect, and that the estimated effect grows with the feature that drives it.

**The Criteo scaling ladder (`src/cf_scaling.py`).** The plan said: start the forest at 200K rows on Criteo and double until time or RAM hits a limit (PLAN.md, Phase 4). `src/cf_scaling.py:ladder_rungs` lists the sizes from `src/config.py:CF_LADDER`, capped at the train split; `src/cf_scaling.py:main` fits each rung in a limited child process and stops at the first rung over `src/config.py:CF_MAX_SECONDS` (2 hours) or `src/config.py:CF_MAX_GB` (10 GB). Results (source: reports/tables/cf_scaling.csv), settings min_samples_leaf 100, model_t lgbm:

| Target rows | Rows used | Seconds | Peak GB | Validation Qini |
|---|---|---|---|---|
| 200,000 | 200,000 | 21 | 2.01 | 0.0792 |
| 400,000 | 400,000 | 35 | 2.33 | 0.0862 |
| 800,000 | 800,000 | 70 | 2.90 | 0.0860 |
| 1,600,000 | 1,600,000 | 159 | 3.90 | 0.0876 |
| 3,200,000 | 2,517,180 (capped: whole train split) | 238 | 4.90 | 0.0945 |

No rung hit a limit, so the forest uses the **whole Criteo train split, 2,517,180 rows** (source: models/cf_size.json). Over all 10 Criteo forest trainings (5 seeds × 2 outcomes) the logged peak was 6.69 GB and the total time 60.8 minutes (source: logs/runs.csv, summarised in reports/phase5_summary.md section 6).

**From "main method" to "advanced comparator".** In the original plan the causal forest was the headline method. On 29 Oct 2026, after the 5-seed evaluation, it was reframed as an "advanced comparator" (PLAN.md, section 1 and section 15). The 5-seed evidence that motivated this:

| Dataset / outcome (5 seeds) | Causal forest Qini | S-learner Qini | Forest vs naive |
|---|---|---|---|
| Hillstrom B / visit | 0.0703 ± 0.0140 | 0.0795 ± 0.0163 | marginal, p Holm 0.054 (same tier as all others) |
| Criteo / visit | 0.0868 ± 0.0060 | 0.0880 ± 0.0032 | noise, 3/5 wins, p Holm 1.000 |
| Criteo / conversion | 0.1822 ± 0.0185 | 0.1926 ± 0.0215 | noise, 0/5 wins, p Holm 0.264 |
| Hillstrom A / visit | 0.0031 ± 0.0112 | 0.0062 ± 0.0135 | noise, 1/5 wins |

(sources: reports/tables/master_results.csv, reports/tables/vs_naive.csv)

For completeness: on three of the four noisy exploratory outcomes the forest's mean was higher than the S-learner's (Hillstrom B / conversion 0.1198 vs 0.0541, Hillstrom B / spend 0.0937 vs 0.0879, Hillstrom A / spend 0.0079 vs 0.0029), but every one of those comparisons with naive is "noise" (source: same files); on Hillstrom A / conversion it was lower (0.0481 vs 0.0639). The primary outcome, visit, is where the decision was made.

On top of that, it cost the most: 60.8 minutes for 10 Criteo trainings against 18.2 minutes for the S-learner, and 6.69 GB peak against 2.65 GB (source: logs/runs.csv). So the simpler S-learner was at least as good and cheaper, and the forest became the comparator that checks the meta-learners' story.

Two honest caveats for the viva:
- On the single seed-42 Criteo / visit test set, the forest had the **highest** Qini of all models, 0.0958 [0.0837, 0.1064] (source: reports/tables/bootstrap_qini_s42.csv). One split is not the verdict; the 5-seed mean is.
- After the pre-registered 30-seed extension, the forest on Hillstrom B / visit **is** significantly better than naive: 29/30 wins, ΔQini +0.0422, p Holm 0.0033 (source: reports/tables/vs_naive_30seed.csv). Its mean (0.0593) is still below the S-learner's (0.0661). PLAN.md still says the forest "never significantly beats naive"; that sentence was true at 5 seeds and is out of date at 30.

---

## Tuning: grids and chosen parameters

### How LightGBM models are tuned (`src/models.py:tune_lgbm`)

All five LightGBM-based models share one helper:

1. Expand the grid into every combination (`src/models.py:grid_candidates`, using `itertools.product`).
2. For each candidate, fit with up to `src/config.py:MAX_ESTIMATORS` = 2000 trees and **early stopping**: stop when the validation loss has not improved for `src/config.py:EARLY_STOPPING_ROUNDS` = 50 rounds.
3. The loss is `binary_logloss` for classification and `l2` for regression (`src/models.py:VAL_METRIC`).
4. The candidate with the lowest validation loss wins. Its best iteration becomes `n_estimators` in params.json (`src/models.py:best_params_from`).
5. Every fitted candidate is checkpointed under a hash of its settings (`src/utils.py:params_hash`), so a rerun resumes ([Chapter 4](04_engineering.md)).

Fixed settings for every model (`src/config.py:LGBM_BASE_PARAMS`): `min_child_samples` 50, `subsample` 0.8 every iteration, `colsample_bytree` 0.9, `random_state` 42, `deterministic` True with `force_row_wise` True.

### The grids (`src/config.py:PARAM_GRIDS` and `src/config.py:CF_GRIDS`)

| Family | Grid | Candidates |
|---|---|---|
| Hillstrom LightGBM | num_leaves [7, 15, 31] × learning_rate [0.03, 0.1] | 6 |
| Criteo LightGBM | num_leaves [7, 15, 31, 63, 127] × learning_rate [0.05, 0.1] | 10 |
| Hillstrom causal forest | min_samples_leaf [10, 50, 200] × model_t [constant, lgbm] | 6 |
| Criteo causal forest | min_samples_leaf [100, 400, 1600] × model_t [constant, lgbm] | 6 |

Hillstrom is small and noisy, so it gets small trees. Criteo gets bigger leaves for the forest because the forest's size grows with rows / min_samples_leaf, and tiny leaves are pure noise when the effect is about 1 percentage point (comment in `src/config.py`).

### What was chosen

Seed 42, outcome visit (source: models/params.json):

| Model | Hillstrom A | Hillstrom B | Criteo |
|---|---|---|---|
| naive | 7 leaves, lr 0.1, 81 trees | 7, 0.1, 48 | 127, 0.05, 138 |
| T-learner treated / control | 7, 0.03, 214 / 7, 0.1, 61 | 7, 0.03, 251 / 7, 0.1, 48 | 63, 0.05, 180 / 31, 0.05, 115 |
| S-learner | 7, 0.03, 255 | 7, 0.1, 83 | 63, 0.05, 182 |
| ct (transformed outcome) | 7, 0.1, 51 (p = 0.49998) | 15, 0.03, 61 (p = 0.50092) | 15, 0.05, 125 (p = 0.85029) |
| ct_standard | 15, 0.03, 50 | 7, 0.1, 13 | not run |
| causal forest | leaf 50, lgbm, 25,567 rows | leaf 200, constant, 25,615 rows | leaf 100, lgbm, 2,517,180 rows |

Across seeds the choices are fairly stable (counted for this handbook from models/params.json, visit outcome):
- Hillstrom B S-learner (30 seeds): 7 leaves with lr 0.03 in 23 seeds, 7 leaves with lr 0.1 in 6, 15 leaves with lr 0.03 in 1. Small trees always win on Hillstrom.
- Criteo S-learner (5 seeds): 63 leaves in 4 seeds, 127 in 1, always lr 0.05.
- Criteo naive (5 seeds): 127 leaves in 4 seeds, 63 in 1.
- Hillstrom B causal forest (30 seeds): leaf 200 in 17 seeds, 50 in 11, 10 in 2; the constant and LGBM propensity split almost evenly (15 vs 15).

The forest's grid barely matters. On seed-42 Criteo / visit the six candidates' validation Qini ranged only from 0.0830 to 0.0862 (source: reports/tables/tuning_criteo.csv). Choosing a fitted LGBM propensity over a constant one changed validation Qini by a mean of -0.0005 on Criteo / visit and +0.0001 on Hillstrom B / visit (source: reports/phase5_summary.md, section 5). That is expected: treatment was randomised, so the true propensity **is** a constant, and fitting one can only add noise.

---

## The training pipeline (`src/train.py`, `src/features.py`)

```mermaid
flowchart TD
    A["python -m src.train --seeds ..."] --> B["prepare_split: load train + val rows only"]
    B --> C["build_encoder: fit FeatureEncoder on TRAIN rows"]
    C --> D["encode train and val"]
    D --> E{"for each outcome"}
    E --> F["models_for: which models apply"]
    F --> G{"artifact exists with same split fingerprint?"}
    G -->|"yes"| H["skip"]
    G -->|"no"| I{"model"}
    I -->|"naive, T, S, ct, ct_standard"| J["tune_lgbm grid + early stopping on val"]
    I -->|"cf"| K["train_cf: reuse naive params, tune on val Qini"]
    K --> L["Hillstrom: in process / Criteo: child job with caps"]
    J --> M["save artifact + split fingerprint"]
    L --> M
    M --> N["params.json, tuning_dataset.csv, logs/runs.csv"]
```

**Features (`src/features.py`).**
- `src/features.py:feature_columns` returns the numeric and categorical columns for a dataset and raises an error if any of them is in `src/config.py:FORBIDDEN_FEATURES` (treatment, segment, visit, conversion, spend, exposure). That is the leakage guard.
- `src/features.py:FeatureEncoder` passes numeric columns through as float32 and one-hot encodes categoricals (Hillstrom: history_segment, zip_code, channel; Criteo has none). `src/features.py:FeatureEncoder.fit` must only ever see train rows; unseen categories become all zeros (`handle_unknown="ignore"`).
- `src/features.py:build_encoder` creates and fits the right encoder in one call (`src/features.py:_safe_name` cleans names LightGBM would reject).

**Training (`src/train.py`).**
- `src/train.py:prepare_split` loads one seed's train and validation indices (test indices are never loaded), computes a split fingerprint, fits or reloads the encoder, and returns a `src/train.py:SplitData`.
- `src/train.py:train_dataset` loops over outcomes and over the models `src/config.py:models_for` allows for that dataset and outcome. Spend uses `"regression"`, everything else `"classification"`. For each model it skips if `src/train.py:load_current_artifact` finds an artifact with the **same split fingerprint** (an artifact from a different split is treated as missing: leakage guard).
- After each fit it saves the artifact (`models/s<seed>/<dataset>/<outcome>/<model>.joblib`), appends runtime and peak RAM to logs/runs.csv (`src/utils.py:append_run`), records best params (`src/train.py:update_params_json`) and the tuning table (`src/train.py:save_tuning`), then deletes the candidate checkpoints.
- Command-line flags, the disk guard and resume after Ctrl+C are covered in [Chapter 4](04_engineering.md).

---

## Comparison at a glance

| Model | Valid at any treatment share? | Models fitted | Main strength | Main weakness | Hillstrom B / visit Qini (30 seeds) | Criteo / visit Qini (5 seeds) |
|---|---|---|---|---|---|---|
| Naive | not an uplift model | 1 | stable, simple | wrong question | 0.0171 | 0.0821 |
| T-learner | yes | 2 | easy to explain | errors add, small arm | 0.0606 | 0.0821 |
| S-learner | yes | 1 | shares baseline learning | effect shrunk, possible ties | 0.0661 | 0.0880 |
| CT standard | only 50/50 | 1 | any classifier | biased off 50/50 | 0.0575 | not run |
| CT transformed | yes | 1 | unbiased target | high variance, lumpy scores | 0.0607 | 0.0819 |
| Causal forest | yes | nuisance models + forest | built for heterogeneity | slow, 6.69 GB, not better | 0.0593 | 0.0868 |

(sources: reports/tables/master_results_30seed.csv for Hillstrom B, reports/tables/master_results.csv for Criteo)

## In 3 sentences

The project compares a naive response model, which predicts who visits and ignores treatment, with five uplift models that each estimate the difference between "treated" and "not treated" outcomes in a different way: two models (T-learner), one model with a treatment switch (S-learner), two class transformations, and an EconML causal forest. The standard 50/50 class transformation is biased when the treatment share is not one half, so `src/config.py:models_for` runs it only on Hillstrom, while the transformed outcome z = y(t - p)/(p(1 - p)) is unbiased at Criteo's 85/15 split. The S-learner is the main result (highest mean Qini on Hillstrom B / visit and Criteo / visit), and the causal forest was reframed as a comparator because at 5 seeds it was no better than the meta-learners and cost the most time and memory.

## Viva traps

**Q: The S-learner is supposed to produce lots of zero uplifts. Did it in your project?**
A: Almost never. The share of exactly-zero S-learner uplifts on seed 42 is 0% everywhere except Hillstrom B / spend at 11% (reports/phase5_summary.md). The model with heavy ties was the transformed-outcome model on Criteo (37% of customers on one score for visit, 89% for conversion), and that is what exposed the tie-break bug.

**Q: Why not use the standard class transformation on Criteo? It is simpler.**
A: Because P(z = 1 | x) = p·m1 + (1 - p)(1 - m0), and the "2P - 1" trick only gives m1 - m0 when p = 0.5. At p = 0.85 a campaign with zero effect and a 5% visit rate would come out as -0.63 uplift. The transformed outcome divides by p and 1 - p, which cancels the share exactly.

**Q: If the causal forest was your planned main method and it lost, isn't that a failure?**
A: No. It is a finding. At 5 seeds the forest never reached a better significance tier than the meta-learners (on Criteo / visit it was "noise" while the S-learner was "marginal"), its mean Qini was below the S-learner's on every dataset in the table above, and it took over three times the training time (60.8 vs 18.2 minutes on Criteo). Reporting it as a comparator rather than hiding it is the honest choice. At 30 seeds it is also significantly better than naive on Hillstrom B / visit, which supports the meta-learners' story.

**Q: Why does the causal forest use a constant propensity model at all, and why does the grid try an LGBM one?**
A: Treatment was randomised, so P(T = 1 | x) really is the overall share. The LGBM option is what you would need on observational data. The grid tests both, and the difference in validation Qini averaged about zero (-0.0005 on Criteo / visit), which confirms the design.

## Self-test

1. Using the six toy customers, compute the T-learner uplift for group L and explain why the naive model ranks the groups the wrong way round.
2. Write the transformed outcome z for a treated visitor and a control visitor when p = 0.85, and show in one line why its average equals the uplift.
3. Which function decides that the standard 50/50 class transformation is not trained on Criteo, and what rule does it apply?
