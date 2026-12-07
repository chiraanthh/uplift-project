# 02. Causal basics

This chapter gives you the minimum causal-inference vocabulary to defend the project: potential outcomes, ATE, CATE (= uplift), the fundamental problem, why randomisation solves it, and how we checked that our experiments really were randomised. Every worked example uses our real numbers.

---

## 1. Potential outcomes

**Intuition.** Before you send an e-mail to Bala, there are two possible futures: the one where he gets it and the one where he does not. Each future has an outcome (visit or no visit). Both outcomes "exist" in the sense of "what would happen", but only one will ever be real.

**Definition.** For customer i and a binary treatment T (1 = contacted, 0 = not):
- Y_i(1) = outcome customer i *would* have if treated;
- Y_i(0) = outcome customer i *would* have if not treated.

These are **potential outcomes** (the Neyman-Rubin framework). The outcome we actually observe is

```
Y_i = T_i * Y_i(1) + (1 - T_i) * Y_i(0)
```

So if T_i = 1 we see Y_i(1); if T_i = 0 we see Y_i(0).

**Individual treatment effect.**

```
tau_i = Y_i(1) - Y_i(0)
```

For a 0/1 outcome, tau_i is +1 (persuadable), 0 (sure thing or lost cause) or -1 (sleeping dog). [Chapter 1](01_problem.md) builds the four types from exactly this.

**Toy example (made-up numbers).**

| Customer | Y(1) | Y(0) | tau = Y(1) - Y(0) |
|---|---|---|---|
| Bala | 1 | 0 | +1 |
| Asha | 1 | 1 | 0 |
| Dev | 0 | 1 | -1 |
| Gita | 0 | 0 | 0 |

---

## 2. ATE: the average effect

**Intuition.** "On average, how much does the e-mail change the visit rate across everybody?"

**Definition.**

```
ATE = E[ Y(1) - Y(0) ] = E[Y(1)] - E[Y(0)]
```

For a 0/1 outcome this is "visit rate if we e-mailed everyone" minus "visit rate if we e-mailed no one", measured in percentage points (pp).

**Toy example.** In the 4-customer table: tau values +1, 0, -1, 0. ATE = (1 + 0 - 1 + 0) / 4 = **0**. The campaign changes nothing *on average*, even though it changes two individuals. This is why the average can hide useful targeting information.

---

## 3. CATE = uplift: the effect for a type of customer

**Intuition.** "For customers who look like *this* (recent, bought womens items, lives in a suburb), how much does the e-mail change the visit rate?"

**Definition.** For a feature vector x,

```
CATE(x) = tau(x) = E[ Y(1) - Y(0) | X = x ]
```

For a binary outcome:

```
uplift(x) = P(Y = 1 | do-treat, X = x) - P(Y = 1 | do-not-treat, X = x)
```

**Uplift is CATE.** "Uplift modelling" is the marketing name for estimating CATE and ranking customers by it. Every uplift model in this project (`src/models.py:TLearner`, `src/models.py:SLearner`, `src/models.py:TransformedOutcomeModel`, `src/models.py:ClassTransformationModel`, and the causal forest built by `src/models.py:make_causal_forest`) outputs an estimate of tau(x) through `predict_uplift`, e.g. `src/models.py:TLearner.predict_uplift`. [Chapter 5](05_models.md) explains each.

**Real example (our data, no model).** Hillstrom B, outcome visit, grouped by the feature `womens` (bought womens merchandise in the past year). This is a CATE with x = one binary feature (source: reports/tables/segment_uplift.csv):

| x | treated visit rate | control visit rate | CATE estimate |
|---|---|---|---|
| womens = 1 | 0.18453 | 0.11142 | 0.18453 - 0.11142 = **+0.0731 (7.31 pp)** |
| womens = 0 | 0.11089 | 0.09981 | 0.11089 - 0.09981 = **+0.0111 (1.11 pp)** |

The ATE of the same experiment is +4.52 pp (section 7). The CATE shows the average is a blend of a strong effect for one group and a weak one for the other.

---

## 4. The fundamental problem of causal inference

**Intuition.** You cannot both send and not send the same e-mail to the same person at the same time. One of the two potential outcomes is always missing.

**Statement.** For every unit we observe Y_i(1) **or** Y_i(0), never both. Therefore tau_i is **never observed** for anyone (the statistician Paul Holland gave it this name).

| Customer | T | Y(1) | Y(0) | tau |
|---|---|---|---|---|
| Bala | 1 | 1 | **?** | **?** |
| Asha | 0 | **?** | 1 | **?** |
| Dev | 1 | 0 | **?** | **?** |
| Gita | 0 | **?** | 0 | **?** |

Consequences you must be able to state in the viva:
1. **There is no ground-truth uplift label per person.** You cannot compute accuracy or AUC of an uplift model against true effects.
2. **Evaluation must be on groups.** We compare treated and control customers *within* the top k% of a ranking. That is what a Qini curve does ([Chapter 6](06_evaluation.md)). PLAN.md section 11 states it as "Ground truth? None per person; evaluated on groups."
3. **The product calibrates against group measurements**, not person labels: `api/calibration.py` cuts each seed's test rows into deciles of predicted uplift and *measures* each decile's uplift as treated visit rate minus control visit rate (README.md section 2c).

---

## 5. Why randomisation solves it (for groups)

**Intuition.** Toss a fair coin for every customer: heads, send the e-mail. The coin knows nothing about the customer. So the heads group and the tails group are, on average, the same kind of people. Any difference in their visit rates must be caused by the e-mail.

**Formal statement.** Randomisation makes treatment independent of the potential outcomes:

```
(Y(1), Y(0)) independent of T
```

Then:

```
E[Y | T = 1] = E[Y(1) | T = 1] = E[Y(1)]
E[Y | T = 0] = E[Y(0) | T = 0] = E[Y(0)]
```

The first equality uses the definition of the observed Y; the second uses independence. Subtracting:

```
E[Y | T = 1] - E[Y | T = 0] = E[Y(1)] - E[Y(0)] = ATE
```

So a simple difference in observed means is an unbiased estimate of the ATE. The same argument holds inside any group defined by pre-treatment features x:

```
E[Y | T = 1, X = x] - E[Y | T = 0, X = x] = CATE(x)
```

That second line is what makes **uplift modelling possible at all**: every uplift method estimates the two conditional means (or their difference) from data, and randomisation guarantees the difference is causal.

Two more conditions are needed:
- **Positivity (overlap):** every kind of customer has a chance of being in both arms. Our treatment shares are 50.0% (Hillstrom A), 50.1% (Hillstrom B) and 85.0% (Criteo) (source: reports/tables/dataset_stats.json). 85/15 is unbalanced but fine: 628,098 control users is plenty (source: reports/tables/criteo_overview.json).
- **No interference (SUTVA):** one customer's e-mail does not change another customer's outcome. This is assumed, not tested.

**Why the features must be pre-treatment.** The argument only works for x measured *before* the coin toss. A variable decided after treatment, like Criteo's `exposure` (did the user actually see an ad), is itself caused by treatment. Conditioning on it breaks the independence. That is why `exposure` is in `src/config.py:FORBIDDEN_FEATURES` and `src/features.py:feature_columns` raises an error if any forbidden column is used ([Chapter 3](03_data.md)).

---

## 6. Why uplift needs a randomised experiment

**Intuition.** Suppose in the past the shop only e-mailed its best customers. Those customers visit a lot anyway. Comparing e-mailed and non-e-mailed customers then measures "best customers vs others", not "e-mail vs no e-mail".

**Formal.** In observational data, T depends on customer characteristics. Then

```
E[Y | T = 1] - E[Y | T = 0] = ATE + selection bias
selection bias = E[Y(0) | T = 1] - E[Y(0) | T = 0]
```

The bias term is "how differently the treated group would have behaved *without* the treatment". If the shop picked loyal customers, that term is large and positive, and the naive comparison overstates the effect.

**Toy example (made-up numbers).** Past campaign e-mailed only loyal customers.

| Group | Visit rate observed | Visit rate they would have had without e-mail |
|---|---|---|
| E-mailed (loyal) | 30% | 27% |
| Not e-mailed (others) | 8% | 8% |

Naive difference: 30% - 8% = 22 pp. True effect on the e-mailed: 30% - 27% = 3 pp. Selection bias: 27% - 8% = 19 pp. The naive estimate is seven times too big.

Observational methods (propensity scores, matching, double machine learning) can reduce this bias only if *all* confounders are measured. A randomised experiment removes it by design, including for confounders nobody measured. That is why the author chose datasets that come from randomised experiments (planning decision; PLAN.md section 11: "Why causal? Randomized experiment.").

---

## 7. Worked example: the ATE by hand from our numbers

### 7.1 Hillstrom A (Mens e-mail vs no e-mail), outcome visit

Inputs (source: reports/tables/hillstrom_a_ate.csv):
- treated customers n_t = 21,307, treated visit rate 0.18276;
- control customers n_c = 21,306, control visit rate 0.10617.

The rates correspond to whole numbers of visitors. 0.18276 x 21,307 = **3,894** treated visitors and 0.10617 x 21,306 = **2,262** control visitors (derived: rate x n).

**Step 1: the two means.**
- treated: 3,894 / 21,307 = 0.18276
- control: 2,262 / 21,306 = 0.10617

**Step 2: the ATE.**
- ATE = 0.18276 - 0.10617 = **0.07659**, i.e. **+7.66 pp**.
- Relative lift = 0.07659 / 0.10617 = **72.1%** (the table's `relative_lift_pct` is 72.14).

**Step 3: the standard error** (formula from `src/eda.py:ate_table`: sqrt(var_t / n_t + var_c / n_c); for a 0/1 outcome var is about p(1 - p)):
- var_t / n_t = 0.18276 x 0.81724 / 21,307 = 0.149357 / 21,307 = 0.0000070098
- var_c / n_c = 0.10617 x 0.89383 / 21,306 = 0.094895 / 21,306 = 0.0000044539
- sum = 0.0000114637, square root = **0.003386**
- The table says se = 0.0033859 (pandas uses n - 1 in the variance, which explains the last digit).

**Step 4: the 95% confidence interval.**
- 0.07659 +/- 1.96 x 0.003386 = 0.07659 +/- 0.00664
- = **[0.0700, 0.0832]**, matching the table's ci95_low 0.06995 and ci95_high 0.08323.

So: the Mens e-mail raised the visit rate by about 7.7 pp, and we are confident the true effect is between 7.0 and 8.3 pp.

### 7.2 Criteo, outcome visit

Inputs (source: reports/tables/criteo_ate.csv): n_t = 3,567,204, treated rate 0.048445; n_c = 628,098, control rate 0.038268.
- Derived counts: 0.048445 x 3,567,204 = 172,813 treated visitors; 0.038268 x 628,098 = 24,036 control visitors.
- ATE = 0.048445 - 0.038268 = **0.010177 = +1.02 pp**.
- Relative lift = 0.010177 / 0.038268 = **26.6%**.
- se = 0.000267, CI = [0.00965, 0.01070].

The Criteo effect is about one percentage point: small in absolute terms, which is why ranking quality on Criteo is hard to separate from noise ([Chapter 8](08_results.md)).

### 7.3 All raw ATEs at a glance

| Dataset | Outcome | Treated mean | Control mean | ATE | 95% CI | Relative lift |
|---|---|---|---|---|---|---|
| Hillstrom A | visit | 0.18276 | 0.10617 | +0.07659 | [0.06995, 0.08323] | 72.1% |
| Hillstrom A | conversion | 0.01253 | 0.00573 | +0.00681 | [0.00500, 0.00861] | 118.8% |
| Hillstrom A | spend ($) | 1.4226 | 0.6528 | +0.7698 | [0.4851, 1.0545] | 117.9% |
| Hillstrom B | visit | 0.15140 | 0.10617 | +0.04523 | [0.03889, 0.05157] | 42.6% |
| Hillstrom B | conversion | 0.00884 | 0.00573 | +0.00311 | [0.00150, 0.00472] | 54.3% |
| Hillstrom B | spend ($) | 1.0772 | 0.6528 | +0.4244 | [0.1690, 0.6799] | 65.0% |
| Criteo | visit | 0.04844 | 0.03827 | +0.01018 | [0.00965, 0.01070] | 26.6% |
| Criteo | conversion | 0.00305 | 0.00191 | +0.00113 | [0.00101, 0.00125] | 59.2% |

(sources: reports/tables/hillstrom_a_ate.csv, hillstrom_b_ate.csv, criteo_ate.csv)

Every ATE is positive and its CI excludes zero. The campaigns work *on average*. The project's question is whether they work *more for some customers*, so that a ranking can beat "contact everyone" or "contact likely buyers".

Note that both Hillstrom experiments share the **same control arm** (21,306 "No E-Mail" customers), which is why the control columns are identical for A and B ([Chapter 3](03_data.md)).

---

## 8. The randomisation check: standardised mean difference (SMD)

**Intuition.** If the coin toss was fair, the treated and control groups should look alike on every feature measured before the toss. We check by comparing feature averages, scaled so different features can be compared.

**Definition** (as implemented in `src/eda.py:smd_table`):

```
SMD = (mean_treated - mean_control) / sqrt( (var_treated + var_control) / 2 )
```

- Unit-free: it measures the gap in "pooled standard deviations".
- Categorical features are first expanded into one 0/1 column per level (`pd.get_dummies`), so Hillstrom's 8 raw features become 18 columns.
- Flag rule: |SMD| > 0.1 is the usual "worth a look" threshold (`SMD_THRESHOLD = 0.1` in `src/eda.py`; PLAN.md Phase 1 "standardized difference under 0.1").

### 8.1 Worked example by hand: Hillstrom A, feature `womens`

`womens` is a 0/1 flag, so its variance follows from its mean: var = p(1 - p). Inputs (source: reports/tables/hillstrom_a_smd.csv):
- mean_treated = 0.551415, mean_control = 0.547639.

Step by step:
1. var_treated = 0.551415 x (1 - 0.551415) = 0.551415 x 0.448585 = **0.247356**
2. var_control = 0.547639 x 0.452361 = **0.247731**
3. pooled SD = sqrt((0.247356 + 0.247731) / 2) = sqrt(0.247544) = **0.497537**
4. difference = 0.551415 - 0.547639 = **0.003776**
5. SMD = 0.003776 / 0.497537 = **0.007589**

The table says 0.0075889. The p(1 - p) shortcut gives 0.0075891; the tiny gap is because pandas' `.var()` divides by n - 1, not n. Either way: the e-mailed and non-e-mailed groups differ in their share of womens buyers by less than 1% of a standard deviation. Excellent balance.

### 8.2 Criteo: backing out the scale from the table

Criteo features are continuous and the table does not store their SDs, but we can recover the pooled SD from the table itself. For f3 (the largest |SMD| in Criteo): mean_treated 4.17003, mean_control 4.23533, SMD -0.05037 (source: reports/tables/criteo_smd.csv).
- difference = 4.17003 - 4.23533 = -0.06530
- implied pooled SD = -0.06530 / -0.05037 = **1.296** (derived)

So the arms differ on f3 by about 0.05 of a standard deviation. Under the 0.1 threshold.

### 8.3 Results for all three datasets

| Dataset | Columns checked | Largest abs(SMD) (feature) | Flagged > 0.1 |
|---|---|---|---|
| Hillstrom A | 18 | 0.0164 (history_segment "2) $100 - $200") | 0 |
| Hillstrom B | 18 | 0.0143 (history_segment "2) $100 - $200") | 0 |
| Criteo | 12 | 0.0504 (f3) | 0 |

(sources: reports/tables/hillstrom_a_smd.csv, hillstrom_b_smd.csv, criteo_smd.csv; the log lines "0 of 18 features have |SMD| > 0.1 (randomisation looks fine)" and "0 of 12" are in logs/eda.log)

**Conclusion, by the 0.1 rule:** no feature in any of the three experiments has a practically important imbalance. That is the rule the pipeline applies, and it is what "randomisation looks fine" in logs/eda.log means. Section 8.4 shows that Hillstrom and Criteo nevertheless pass in different ways.

### 8.4 Practically small vs explainable by chance

**Intuition.** A coin tossed for 4 million people is very fair: the two groups should look almost *identical*, much closer than 0.1. So with huge n, "below 0.1" is a weak test. We can also ask: is the gap as small as pure chance would make it?

**How big is a chance SMD?** Under pure randomisation, the SMD of a feature has a standard error of about sqrt(1/n_t + 1/n_c) (a standard approximation, not computed in the repo; arithmetic below is derived from the arm sizes in the tables).

| Dataset | sqrt(1/n_t + 1/n_c) | Largest abs(SMD) | In chance units |
|---|---|---|---|
| Hillstrom A | sqrt(1/21,307 + 1/21,306) = 0.0097 | 0.0164 | about 1.7 |
| Hillstrom B | sqrt(1/21,387 + 1/21,306) = 0.0097 | 0.0143 | about 1.5 |
| Criteo | sqrt(1/3,567,204 + 1/628,098) = 0.00137 | 0.0504 (f3) | about 37 |

- **Hillstrom:** the largest of 18 columns is under 2 chance units. That is exactly what pure chance produces. Balance is consistent with a fair coin.
- **Criteo:** f3 is about 37 chance units away, and even the smallest Criteo SMD (f11, 0.0052) is about 4. All 12 features show a **small but systematic** imbalance that a single fair coin toss per user would not produce.

**What this means.**
1. By the practical rule (|SMD| < 0.1) all three pass, and the imbalance on Criteo is tiny in size (at most 0.05 SD).
2. Criteo's arms are not *as* exchangeable as a single clean coin toss would make them. The cause is UNKNOWN (would come from the Criteo dataset documentation or paper; nothing in the repo explains it). Do not guess one in the viva.
3. So the causal reading of treated-minus-control is strongest on Hillstrom. On Criteo it rests more on the data provider's statement that the test was randomised, plus the fact that the imbalance is small. The project's headline causal claims are on Hillstrom B, which is the well-balanced case.

**Why the pipeline still uses SMD and not a p-value.** With 4.2 million rows, any test will call a 0.05 SD gap "significant". Significance measures whether a gap is *detectable*; SMD measures whether it is *big enough to matter* for the comparison. Both questions are worth asking, and the honest answer for Criteo is "detectable, but small".

**What SMD cannot do.** It only checks *measured* features. Randomisation balances unmeasured ones in expectation too, but no table can prove that. The SMD check is a sanity test that the data we were given matches its "randomised" label; it is not a proof.

**Where in code.** `src/eda.py:run_eda` calls `src/eda.py:overview`, `src/eda.py:ate_table` and `src/eda.py:smd_table`, and writes `reports/tables/<dataset>_overview.json`, `_ate.csv`, `_smd.csv` and 8 HTML charts per dataset (including a "Love plot" from `src/eda.py:fig_smd`). EDA runs on the full processed data and nothing it computes feeds training (docstring of `src/eda.py`).

---

## 9. Why the naive response model is not causal

**Intuition.** A response model learns "who visits". Visiting is a mix of two things: how much a customer visits on their own, and how much the e-mail adds. The model cannot tell these apart, so it mostly learns the first one, which is the bigger one.

**Formal.** The naive model learns E[Y | X = x] from all training rows, treated and control together, and never sees T (`src/models.py:NaiveResponseModel.fit`: "Train on ALL training rows"). With treatment share p fixed by randomisation:

```
E[Y | X = x] = p * E[Y(1) | x] + (1 - p) * E[Y(0) | x]
             = E[Y(0) | x] + p * tau(x)
               baseline        share x uplift
```

So the naive score = **baseline + p x uplift**. Ranking by it ranks by a blend in which the baseline usually dominates. A customer with a high baseline and zero uplift (sure thing) ranks above a customer with a low baseline and a big uplift (persuadable).

**Toy example (made-up numbers),** p = 0.5:

| Customer | Baseline E[Y(0)] | Uplift tau | Naive score = baseline + 0.5 x tau | Naive rank | Uplift rank |
|---|---|---|---|---|---|
| Sure thing S | 0.40 | 0.00 | 0.40 | 1 | 2 |
| Persuadable P | 0.05 | 0.15 | 0.125 | 2 | 1 |

Naive contacts S first and gains nothing; uplift contacts P first and gains 0.15 expected visits.

**Our real evidence.**
1. **Baseline and uplift are almost unrelated on Hillstrom B.** The Spearman rank correlation between predicted uplift and predicted baseline on the seed-42 test set is **0.148** (source: reports/tables/persona_thresholds.json). Ranking by "who visits anyway" therefore tells you little about "who is moved".
2. **The womens split again.** Baselines 11.14% vs 9.98%, uplifts 7.31 pp vs 1.11 pp (section 3). The naive model sees two similar groups; the uplift model sees two very different ones.
3. **Rank agreement differs by dataset.** The Spearman correlation between naive and best uplift rankings is 0.35 on Hillstrom B visit but 0.87 on Criteo visit (source: reports/tables/overlap.csv, 5-seed). The formula above suggests one reason (our reasoning, not a tested claim): on Criteo p = 0.85, so the naive score contains 0.85 x tau, and if users who visit more on their own are also the ones the ads move, the two rankings line up. That is consistent with naive being hard to beat on Criteo.

**A naive model is not useless.** It is a good predictor of *Y*. It is just answering a different question. It wins on Hillstrom A (where the effect barely varies) and on Criteo conversion (README.md section 5). The causal claim we make is only about uplift models evaluated with treated-minus-control comparisons on randomised test rows.

---

## 10. Summary diagram

```mermaid
flowchart TD
    A[Each customer has Y1 and Y0] --> B[We only ever see one of them]
    B --> C{How was T assigned?}
    C -->|Randomly: Hillstrom, Criteo| D[Treated and control comparable on average]
    C -->|By choice, e.g. loyal customers| E[Selection bias: difference is not causal]
    D --> F[SMD check: all abs SMD below 0.1]
    F --> G[ATE = treated mean minus control mean]
    F --> H[CATE x = same difference within customers like x]
    H --> I[Uplift models estimate CATE and rank by it]
    I --> J[Evaluated on groups: Qini, deciles]
```

---

## In 3 sentences

Every customer has two potential outcomes, one if contacted and one if not, but we only ever observe one, so individual effects are never seen and models must be judged on groups. Random assignment makes the treated and control groups comparable, so the treated-minus-control difference is the causal ATE overall (for example +7.66 pp visits for the Hillstrom Mens e-mail) and the CATE (uplift) within customers who share features. Our SMD check found no feature with |SMD| above 0.1 in any of the three datasets (largest 0.050, Criteo f3; Hillstrom's balance is consistent with chance, Criteo's shows a tiny systematic imbalance), and the naive response model is not causal because it ranks by baseline plus a fraction of the uplift, not by uplift.

## Viva traps

1. **"What is your ground truth for uplift?"**
   There is none per customer: the fundamental problem of causal inference means tau_i is never observed. We evaluate rankings on groups of the randomised test set: within the top k% of a ranking, treated rate minus control rate (Qini curves, deciles). The product's calibration also compares predictions with *measured* decile uplift (`api/calibration.py`).

2. **"Your SMDs are tiny, so is the data proven random?"**
   No. SMD only checks measured features, and the 0.1 rule only says no imbalance is big enough to matter. Randomisation is a property of the design; the check is a sanity test. Be ready for the follow-up: on Hillstrom the largest SMD (0.0164) is under 2 chance standard errors (about 0.0097), consistent with a fair coin, but on Criteo f3's 0.0504 is about 37 chance standard errors (about 0.00137), so there is a small systematic imbalance whose cause is not documented in the repo. It is tiny in size, and the headline causal claims are on Hillstrom B.

3. **"Why not just control for confounders with observational data?"**
   That only works if every confounder is measured, which can never be verified. Randomisation balances measured and unmeasured confounders by design. Our toy example shows a 22 pp naive difference where the true effect was 3 pp.

4. **"Can a variable measured after treatment be a feature?"**
   No. It can be caused by the treatment and breaks the independence argument. Criteo's `exposure` is exactly that: control exposure is 0.0 and treated is 3.6% (reports/tables/dataset_stats.json), so it is in `src/config.py:FORBIDDEN_FEATURES` and `src/features.py:feature_columns` refuses it.

## Self-test

1. Write the observed outcome Y in terms of T, Y(1) and Y(0), and use it with the independence assumption to show that treated mean minus control mean equals the ATE.
2. Using the numbers in reports/tables/hillstrom_b_ate.csv (treated visit 0.15140 with n = 21,387; control 0.10617 with n = 21,306), compute the ATE and its approximate 95% confidence interval by hand.
3. The naive model's score equals E[Y(0) | x] + p x tau(x). Explain what this means for ranking, and why this may make the naive model harder to beat on Criteo (p = 0.85) than on Hillstrom (p = 0.5).
