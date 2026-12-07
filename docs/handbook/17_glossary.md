# 17. Glossary

One plain line per term, alphabetical. Terms cover causal inference, machine learning, statistics, business, engineering and the product. Numbers quoted here come from the files named in the chapters that explain them; see [Chapter 10](10_business.md) for money terms, [Chapter 15](15_limitations.md) for validity terms, and the other chapters for the rest.

## A

- **A/B test**: an experiment where people are randomly split into a group that gets something (B, the e-mail) and a group that does not (A), so any difference in outcomes is caused by it.
- **Acceptance check**: a test that confirms a required behaviour, e.g. README section 7's Phase 8 checklist or `tests/test_api.py:test_acceptance_recommendations_at_5_and_26`.
- **Advanced comparator**: the role given to the causal forest after it never significantly beat naive; it is reported for comparison, not as the main method (PLAN.md section 15).
- **Ahead window / peak advantage**: the range of contact costs where the best uplift plan beats both blanket send and naive, and the largest mean advantage inside it (₹50,369 at ₹26 for Hillstrom B) (`src/simulate.py:crossover`).
- **Alpha (α)**: the significance threshold chosen in advance, here 0.05; a p-value below it counts as significant.
- **API**: a program that other programs call over HTTP; here the FastAPI service in `api/` that scores customers and computes plans.
- **AppTest**: Streamlit's headless testing tool, used to check every Streamlit page loads without a browser (`tests/test_app.py`).
- **Arm**: one group of an experiment (treated arm or control arm).
- **ATE (average treatment effect)**: the average causal effect over everyone, estimated in a randomised experiment as treated rate minus control rate (`src/metrics.py:overall_ate`).
- **Atomic checkpoint**: saving a file by writing a temporary file and then renaming it, so a crash never leaves a half-written checkpoint (`src/utils.py:save_checkpoint`).
- **AUUC (area under the uplift curve)**: the uplift-curve version of the Qini coefficient, normalised the same way (model area above random divided by perfect area above random) (`src/metrics.py:auuc`).

## B

- **Baseline (in personas)**: the predicted chance of a visit with no e-mail, P(visit | no e-mail), i.e. f(x, 0) from the S-learner.
- **Bernoulli sample**: keeping each row independently with probability p (here p = 0.3 for Criteo), with a fixed seed so the sample is reproducible.
- **Best uplift plan**: per seed, the (uplift model, budget) pair with the highest validation profit, scored on test (`src/simulate.py:plans_at_cost`).
- **Blanket send**: contacting every customer (a 100% budget); the plan every targeting strategy must beat.
- **Bonferroni**: dividing alpha (or multiplying p) by the number of tests; used as a robustness check by doubling Holm p for two looks at the data.
- **Bootstrap**: estimating uncertainty by recomputing a statistic on many resamples drawn with replacement from the data (`src/metrics.py:bootstrap_qini_bands`).
- **Break-even cost**: the cost per contact at which a plan's profit is exactly zero, value x incremental / contacts (`src/simulate.py:break_even_costs`).
- **Budget**: the percentage of customers contacted, best-scored first, from 1% to 100%.
- **Budget stability**: a budget is "unstable" if the 10th to 90th percentile range of per-seed chosen budgets is wider than 20 percentage points (`src/simulate.py:spread`).

## C

- **caffeinate / nohup**: macOS and Unix commands used to keep long training runs alive (no sleep, survive closing the terminal).
- **Calibrated uplift**: the model's raw uplift passed through the isotonic calibration map so that it matches uplift measured on held-out rows (`api/scoring.py:Ensemble.calibrate`).
- **Calibration**: checking and correcting whether predicted values match observed values on average; here predicted uplift vs treated minus control visit rate per decile (`api/calibration.py`).
- **Calibration slope / intercept**: the weighted least-squares line measured = slope x predicted + intercept; 0.996 and +0.36 pp here, slope 1 and intercept 0 = perfect (`api/calibration.py:weighted_line`).
- **CATE (conditional average treatment effect)**: the average effect for customers with given features x; what an uplift model tries to predict.
- **Causal effect**: the difference an action makes, outcome if treated minus outcome if not treated, for the same person.
- **Causal forest**: a random-forest method that splits customers to find groups with different treatment effects; here EconML `CausalForestDML` (`src/models.py:CausalForestModel`).
- **Causal inference**: the study of estimating cause and effect rather than mere association.
- **CC BY-NC-SA 4.0**: the Criteo data licence: attribution required, non-commercial, share-alike (README section 9).
- **channel**: feature for how the customer bought in the past year: Phone, Web or Multichannel.
- **Checkpoint**: a saved intermediate result so a long job can resume after a crash or restart.
- **Class transformation (standard)**: the Jaskowski and Jaroszewicz trick that turns uplift into one classification target; it assumes a 50/50 treatment split, so it is used on Hillstrom only (`src/models.py:ClassTransformationModel`).
- **Class transformation (transformed outcome)**: the version that works for any treatment share, z = y(t - p) / (p(1 - p)), used on all datasets (`src/models.py:transformed_outcome`).
- **Cochran's Q**: a test of whether several subgroup effects differ from each other more than chance allows; used per segment variable (`src/explain.py:heterogeneity_test`).
- **Columnar JSON**: sending data as one list per column instead of one object per row, which makes large API responses much smaller.
- **Confidence interval (CI)**: a range that would contain the true value in 95% of repeated studies (for a 95% CI).
- **Confirmatory vs exploratory**: confirmatory analyses were fixed in advance and test a hypothesis (Hillstrom visit); exploratory ones (conversion, spend) only suggest.
- **Contact cost**: the assumed rupee price of one contact: ₹5 per e-mail (Hillstrom), ₹0.2 per display impression (Criteo) (`src/config.py`).
- **Control group**: the randomly chosen customers who did not receive the treatment.
- **Conversion**: a purchase; a binary outcome in both datasets, rare in Hillstrom.
- **Corrected resampled t-test (Nadeau-Bengio)**: a t-test for results from repeated overlapping splits that inflates the variance by (1/k + n_test/n_train) (`src/metrics.py:corrected_resampled_ci`).
- **Cost crossover**: the contact cost from which the best uplift plan beats both blanket send and the naive plan (`src/simulate.py:crossover`).
- **Cost grid**: the list of costs the crossover is evaluated on: ₹1 to ₹50 per e-mail, ₹0.05 to ₹2 per impression.
- **Counterfactual**: what would have happened to the same person under the other choice; never observed for an individual.
- **CPM (cost per mille)**: the price of 1,000 ad impressions; ₹5 per impression = ₹5,000 CPM, ₹0.2 per impression = ₹200 CPM.
- **Criteo Uplift v2.1**: a large anonymised display-advertising experiment (about 14 million rows, 85% treated); a 30% seeded sample is used.
- **Cross-fitting**: fitting a model on one part of the data and applying it to another part, so no row is scored by a model that saw it.
- **CSV template**: the downloadable file `/template.csv` showing the columns the product expects.

## D

- **Decile**: one of ten equal-sized groups after sorting customers by score.
- **Degrees of freedom (df)**: here k - 1 for k seeds; fewer df means a larger t critical value (2.776 at 4 df vs 2.045 at 29 df).
- **Demo customers**: sample rows from the seed-42 Hillstrom B test split served by `GET /sample`; slightly optimistic because most other seed models trained on them.
- **Disk guard**: a check that stops a job if free disk space falls below a limit (`src/utils.py:check_disk`).
- **DML (double machine learning)**: a method that removes the part of outcome and treatment explained by features before estimating the effect; the "DML" in CausalForestDML.
- **Duplicate rows**: identical rows kept on purpose because they are different customers with the same coarse features (reports/cleaning_log.md).

## E

- **Early stopping**: stopping the training of boosted trees when the validation loss stops improving, to avoid overfitting.
- **EconML**: Microsoft's Python library for causal machine learning; provides CausalForestDML.
- **EDA (exploratory data analysis)**: first look at the data: group sizes, outcome rates, balance (`src/eda.py`).
- **Encoder**: the fitted transformation that turns categories into numbers; fitted on train rows only to avoid leakage.
- **Ensemble (30-seed)**: the product's score, the average of the 30 seed S-learners for Hillstrom B / visit (`api/scoring.py:Ensemble`).
- **Equivalent cost**: the user's cost rescaled to the stored value per visit, cost x v0 / value, used to read the measured table (`api/planning.py:measured_at`).
- **Expected-value tie handling**: counting tied scores at a cut as if their order were random, by interpolating running totals over the tie block (`src/metrics.py:_expected_cumsums`).
- **Exposure (Criteo)**: whether a treated user actually saw an ad (3.6% of treated); post-treatment, so excluded from features.
- **External validity**: whether results carry over to other people, places, times and prices.

## F

- **FastAPI**: the Python web framework used for the product API (`api/main.py`).
- **Feature**: an input variable describing a customer (recency, history, mens, womens, newbie, zip_code, channel, history_segment).
- **Fingerprint (split)**: a hash of the train and validation row indices stored with each model so a model is never used with the wrong split (`src/split.py:split_fingerprint`).
- **Forbidden features**: columns blocked from being features: `exposure`, `segment` and all outcomes (`src/config.py` FORBIDDEN_FEATURES).
- **Fundamental problem of causal inference**: you can never see the same person both treated and untreated, so individual effects are never observed.
- **FX rate**: the assumed exchange rate, ₹85 per US$ (`src/simulate.py` FX_INR_PER_USD).

## G

- **Garden of forking paths**: the many analysis choices that, if made after seeing data, can produce false findings without deliberate cheating.
- **Grid search**: trying every combination of hyperparameter values from a list and keeping the best on validation (`src/models.py:grid_candidates`).

## H

- **Heterogeneous treatment effect**: an effect that differs between customers; uplift modelling is only useful when this exists.
- **Hillstrom (MineThatData 2008)**: a US retailer's e-mail experiment with 64,000 customers in three arms: Mens e-mail, Womens e-mail, No e-mail.
- **Hillstrom A / B**: the two binary experiments built from Hillstrom: A = Mens e-mail vs none (42,613 rows), B = Womens e-mail vs none (42,693 rows).
- **history / history_segment**: past-year spend in US$, and its banded version.
- **Holdout set**: rows kept aside and not used for training; validation and test are holdout sets.
- **Holm-Bonferroni (Holm)**: a correction for testing several models at once that adjusts p-values step by step to control false positives (`src/metrics.py:holm_adjust`).
- **Hugging Face**: the model and data hosting site from which the Criteo file was downloaded and sha256-verified after the usual URLs failed.
- **Hyperparameter**: a setting chosen before training (e.g. number of leaves, learning rate) rather than learned from data.

## I

- **Incremental outcome**: extra visits or conversions caused by contacting the top k, (treated rate - control rate among the top k) x k (`src/metrics.py:incremental_at_counts`).
- **Instrumental variable**: a variable that shifts the treatment actually received but affects the outcome only through it (like Criteo assignment for exposure); used to estimate the effect of actually being treated.
- **Intention to treat (ITT)**: the effect of being assigned to treatment, whether or not it was actually received; Criteo effects are ITT.
- **Interim look**: checking results partway through data collection; the 5-seed analysis was an interim look before the 30-seed extension.
- **Internal validity**: whether the comparison inside the study is fair and free of analysis artefacts.
- **Isotonic regression**: fitting the best non-decreasing step function to points; used as the calibration map (`api/calibration.py:fit_map`).

## K

- **Knot**: one stored (predicted, calibrated) point of the isotonic map; the map interpolates linearly between knots (`api/calibration.py:apply_map`).
- **KPI (key performance indicator)**: a headline number on a dashboard, e.g. extra visits or profit at the chosen budget.

## L

- **Lazy reasons**: the product returns explanations for the top 500 customers only and fetches others on demand via `POST /reasons`.
- **Leakage**: information from the test rows or from after the treatment sneaking into training or choices, making results look better than they are.
- **LightGBM (LGBM)**: a fast gradient-boosted decision tree library used for the naive, T-, S- and class-transformation models and the SHAP surrogate.
- **Lost cause**: persona with low uplift and low baseline: unlikely to visit with or without the e-mail.

## M

- **Marginal (tier)**: CI excludes 0 but Holm p is at least 0.05.
- **Measured card**: the product panel "Measured on the held-out experiment" that shows real test-split profits for send-to-all, naive and uplift at the user's cost and value.
- **Measured uplift**: treated rate minus control rate in a group of held-out customers; unbiased because treatment was randomised.
- **Median 2x2 rule**: the persona rule: sleeping dog if uplift < 0, else split by median uplift (among uplift at least 0) and median baseline into four classes.
- **Meta-learner**: an uplift method built from ordinary prediction models (T-learner, S-learner); the project's main result.
- **Model bundle**: the archive `dist/uplift-models-v1.tar.gz` with exactly the files the product needs plus a sha256 manifest (`scripts/package_models.sh`).
- **Model disagreement (spread)**: the standard deviation of the 30 seed models' raw uplift for a customer; not a confidence interval.

## N

- **Naive response model**: a normal "who will visit" LightGBM classifier on features only (no treatment column), trained on all training rows; the baseline that ignores causality (`src/models.py:NaiveResponseModel`).
- **newbie**: feature flag for a customer who is new in the past year.
- **Next.js**: the React web framework used for the product front end (`web/`).
- **Noise (tier)**: the CI includes 0: no detectable difference from naive.
- **Null hypothesis**: the default assumption being tested, here "the uplift model ranks no better than naive".

## O

- **OpenAPI**: a machine-readable description of the API (`web/openapi.json`), used to generate TypeScript types.
- **Optimistic superseded**: the Phase 6 profit numbers that chose the budget on the test curve; kept only as `optimistic_superseded_*` columns in profit_summary.csv.
- **Optional stopping**: deciding to collect more data after looking at results; disclosed for the 30-seed extension.
- **Out-of-range flag**: a warning when an uploaded customer's recency, history or mens/womens combination lies outside the training data.
- **Overfitting**: a model learning noise in the training rows so it does worse on new rows.
- **Overlapping splits**: the 30 seeds re-split the same customers, so their test sets share rows and results are not independent.

## P

- **p-value**: the chance of seeing a difference at least this large if the null hypothesis were true.
- **p10 / p90**: the 10th and 90th percentiles; used for spreads and bands over seeds.
- **Parity test**: a test that two implementations give identical results, e.g. `api/planning.py` vs `web/lib/plan.ts`, or Streamlit vs API labels.
- **Parquet**: a compressed columnar file format used for processed data and predictions.
- **Percentage point (pp)**: the difference between two percentages, e.g. 15.1% minus 10.6% = 4.5 pp.
- **Persona**: a customer type from uplift and baseline: Persuadable, Persuadable (high base), Sure thing, Lost cause, Sleeping dog (`src/explain.py:persona_label`).
- **Persuadable**: high uplift, low baseline: visits mainly because of the e-mail; the best target.
- **Persuadable (high base)**: high uplift and high baseline: already likely to visit but still moved by the e-mail.
- **Planner**: the screen (Streamlit and product) where budget, cost and value are set and profit is shown.
- **Playwright**: a browser automation tool used for end-to-end tests and screenshots.
- **Post-treatment variable**: something measured after treatment that the treatment may have changed (Criteo `exposure`); using it as a feature causes leakage.
- **Power**: the chance a test detects a real effect; low with only 5 seeds.
- **Pre-registration**: writing the hypothesis, test, seeds and alpha down before seeing the new data (reports/preregistration.md).
- **Profit**: incremental outcome x value - contacts x cost (`src/simulate.py:add_profit`).
- **Profit curve**: profit plotted against budget from 1% to 100%.
- **Propensity**: the probability of being treated; known by design in an experiment (50% Hillstrom, 85% Criteo).
- **Pydantic**: the Python library that validates API request and response shapes (`api/schemas.py`).
- **pytest**: the Python test runner for `tests/`.

## Q

- **Qini coefficient**: (area between the model's Qini curve and the random line) divided by (the same area for a perfect ranking): 0 = random, 1 = perfect, negative = worse than random; the score behind every verdict (`src/metrics.py:qini_coef`).
- **Qini curve**: cumulative incremental outcome as more customers are targeted in score order (`src/metrics.py:qini_curve`).
- **ΔQini**: model Qini minus naive Qini on the same split; the quantity tested across seeds.

## R

- **Raw uplift**: the model's own predicted uplift before calibration; the product ranks by it (`api/planning.py:compute_plan`).
- **R² (surrogate)**: how much of the target model's uplift the surrogate reproduces; 0.998 vs the seed-42 model, about 0.86 vs the 30-model mean.
- **Random strategy**: contacting customers in random order; its expected profit is ATE x contacts.
- **Randomised controlled trial (RCT)**: an experiment where treatment is assigned by chance, making groups comparable.
- **Rank overlap**: how similar two rankings are: Spearman ρ and the share of customers both put in the top 10% (reports/tables/overlap.csv).
- **Reasons**: the top three per-customer SHAP contributions, turned into plain English (`api/scoring.py:reason_text`).
- **Recency**: months since the customer's last purchase.
- **Recharts**: the React charting library used in the product UI.
- **Robustness check**: re-doing an analysis a stricter way to see if the conclusion survives, e.g. doubling Holm p-values.

## S

- **S-learner**: one model f(x, t) with treatment as a feature; uplift = f(x, 1) - f(x, 0) (`src/models.py:SLearner`).
- **Seed**: the number that fixes randomness; each seed 42 to 71 gives a different train/validation/test split.
- **Segment uplift**: treated minus control rate inside a group (e.g. past womens buyers), computed from raw data without a model (`src/explain.py:segment_uplift`).
- **sha256**: a fingerprint of a file's bytes; used to prove the pre-registration and data files were not changed.
- **SHAP**: a method that splits a prediction into additive contributions from each feature.
- **Significant (tier)**: CI excludes 0 and Holm p < 0.05.
- **Sleeping dog**: a customer with negative uplift, who is less likely to visit if e-mailed.
- **SMD (standardised mean difference)**: difference in a feature's mean between arms divided by its spread; checks randomisation balance (reports/tables/*_smd.csv).
- **Spearman ρ**: correlation between two rankings.
- **Spend**: dollars spent in the outcome window; very sparse and heavy-tailed in Hillstrom.
- **Stratified split**: splitting so each part keeps the same share of each treatment x outcome combination (`src/split.py:strat_key`).
- **Streamlit**: the Python dashboard framework used for the evidence app (`app/`).
- **Sure thing**: low uplift, high baseline: will visit anyway, so the e-mail is wasted.
- **Surrogate model**: a simpler model (LightGBM) trained to imitate the S-learner's uplift so SHAP can explain it (`src/explain.py:fit_surrogate`).
- **Swagger UI**: the interactive API documentation page at `/docs`, served locally from `api/static/swagger`.

## T

- **T-learner**: two models, one on treated and one on control rows; uplift = treated prediction minus control prediction (`src/models.py:TLearner`).
- **Tailwind / shadcn**: the CSS utility framework and component collection used to style the product UI.
- **Target list**: the downloadable list of customers to contact at the chosen budget (`src/simulate.py:target_list`).
- **Test set**: the 20% of rows used only for final scoring, never for choices.
- **Tie-break bug**: the fixed error where tied scores at a cut were ordered by file position, biasing Criteo top-k metrics.
- **Train set**: the 60% of rows the models learn from.
- **Transformed outcome**: see class transformation (transformed outcome).
- **Treatment**: the action whose effect is studied (sending the e-mail, showing the ad); t = 1 treated, t = 0 control.
- **Treatment share**: the fraction of customers treated: 50% in Hillstrom, 85% in Criteo.
- **Tuning**: choosing hyperparameters by comparing candidates on validation rows (`src/models.py:tune_lgbm`).

## U

- **Unseen category**: an uploaded category value (e.g. zip_code "Metro") that the encoder never saw; the row is rejected.
- **Uplift**: the extra probability of the outcome caused by treatment for a customer, P(visit | e-mail) - P(visit | no e-mail).
- **Uplift by decile**: measured treated minus control rate in each tenth of customers ranked by score (`src/metrics.py:uplift_by_decile`).
- **uplift@k**: measured uplift among the top k% of customers by score (`src/metrics.py:uplift_at_k`).
- **Uplift modelling**: predicting who is persuaded by an action, rather than who responds.
- **Uvicorn**: the server program that runs the FastAPI app.

## V

- **Validation set**: the 20% of rows used for tuning, early stopping, budget choice and model choice.
- **Validation-chosen budget**: the budget with the highest validation profit, scored on test (`src/simulate.py:choose_on_validation`).
- **Value per conversion**: assumed ₹500 per extra Criteo conversion.
- **Value per visit**: control-arm spend / control-arm visits on seed-42 train rows x ₹85: ₹548.24 (B), ₹504.21 (A) (`src/simulate.py:value_per_visit_usd`).
- **venv**: a Python virtual environment holding the project's pinned packages (`.venv`).
- **Verdict tiers**: significant, marginal, noise, assigned per model vs naive (`src/evaluate.py:tier`).
- **Visit**: whether the customer visited after the campaign (binary); the primary outcome for model comparison because it is frequent.
- **vitest**: the JavaScript test runner used for the web app's parity tests.

## W

- **Weighted least squares**: a straight-line fit where points with more customers count more.

## Z

- **zip_code**: area type (Urban, Suburban, Rural); the source file spells Suburban as "Surburban", kept as-is in the data and shown as "Suburban" in the product.

## In 3 sentences

The glossary collects every term used in the project, from causal ideas (counterfactual, ATE, CATE, uplift, intention to treat) through models and metrics (S-learner, Qini, isotonic calibration) to statistics (Nadeau-Bengio, Holm, optional stopping) and engineering and product words (fingerprint, parity test, measured card). Each entry is one plain line so it can be scanned quickly before the viva. Where a term maps to code, the entry names the file or function that implements it.

## Viva traps

1. **"Is uplift the same as the response rate among treated customers?"** No. Uplift is treated rate minus control rate (the difference the treatment makes); the treated response rate alone mixes persuadables with sure things.
2. **"Is the 'spread' in the product a confidence interval?"** No. It is the standard deviation of 30 seed models trained on overlapping splits, which shows model disagreement, not sampling uncertainty.
3. **"What is the difference between a percentage and a percentage point?"** Going from 10.6% to 15.1% is +4.5 percentage points, or a 42% relative increase; the project always reports uplift in percentage points.

## Self-test

1. Define "intention to treat" and explain why it matters for the Criteo results.
2. What is the difference between the standard class transformation and the transformed-outcome version, and why is only one used on Criteo?
3. Explain in one sentence each: Qini coefficient, Holm correction, isotonic regression.
