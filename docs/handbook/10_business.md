# 10. Business: turning uplift into rupees

This chapter answers the question an examiner from a business background will ask first: "So what? How much money does this make?" It explains the profit formula, where every rupee assumption comes from, how the budget is chosen without cheating, when targeting beats e-mailing everyone, and why the product shows calibrated numbers instead of the model's raw output.

All rupee values in this project are **assumptions**. The data is American (Hillstrom, 2008) and European (Criteo). Nothing here is a measured Indian result (source: README.md section 6, item 5).

```mermaid
flowchart LR
    P[Saved predictions<br/>val + test, every seed] --> C[scenario_curves:<br/>incremental outcome<br/>at budgets 1..100%]
    C --> PC[(profit_curves.csv<br/>value-free)]
    PC --> A[add value and cost<br/>profit = inc x value - contacts x cost]
    A --> V[choose budget on VALIDATION]
    V --> T[report TEST profit<br/>at that budget]
    T --> S[(profit_summary.csv<br/>blanket_vs_best.csv)]
    A --> G[repeat over a cost grid]
    G --> X[(cost_curve_by_seed.csv<br/>cost_crossover.csv)]
    A --> B[(break_even_cost.csv)]
```

---

## 1. The profit formula

**Intuition.** Imagine a shop that pays the postman ₹5 for every letter. A letter is worth it only if it brings in a visit the customer would not have made anyway. So profit is "extra visits caused by the letters, times what a visit is worth, minus the postage".

**Definition.** For a strategy that ranks customers by a score and contacts the top k of them:

```
incremental(k) = (treated rate - control rate among the top k) x k
profit(k)      = incremental(k) x value - k x cost
```

- "Treated rate" is the outcome rate among the top-k customers who happened to be in the treated arm of the experiment; "control rate" is the same among the top-k who were in the control arm. Because treatment was randomised, the difference estimates what contacting those k people actually caused. ([Chapter 2](02_causal_basics.md) explains why.)
- `value` is the rupee value of one extra unit of the priced outcome (one visit for Hillstrom, one conversion for Criteo).
- `cost` is the rupee cost of one contact (one e-mail or one display impression).

**Where in code.** The incremental counts come from `src/metrics.py:incremental_at_counts` (with the tie fix in `src/metrics.py:_expected_cumsums`, see [Chapter 14](14_mistakes_and_fixes.md)). The random strategy uses its expected value, overall ATE times contacts, from `src/metrics.py:overall_ate`. The curves for every part, seed, strategy and budget are built by `src/simulate.py:scenario_curves` and saved, without any money in them, to `reports/tables/profit_curves.csv`. Money is added later by `src/simulate.py:add_profit` (and inside `src/simulate.py:profits`). Keeping the table value-free is what lets the Streamlit planner re-price it with sliders.

The number of contacts for a budget of p% is `max(1, round(p/100 x n))` (`src/simulate.py:scenario_curves`).

### Worked example 1: profit at a 20% budget (real numbers)

Hillstrom B (Womens e-mail vs no e-mail), S-learner, seed 42, test rows (source: reports/tables/profit_curves.csv, row dataset=hillstrom_b, part=test, seed=42, strategy=slearner, budget_pct=20):

| quantity | value |
|---|---|
| test customers n | 8,539 |
| contacts k = round(0.20 x 8,539) | 1,708 |
| incremental visits | 133.904 |
| value per visit | ₹548.2356 (source: reports/tables/sim_assumptions.json) |
| cost per e-mail | ₹5 |

Arithmetic:

- Value of the extra visits: 133.904 x 548.2356 = ₹73,410.9
- Cost of the e-mails: 1,708 x 5 = ₹8,540
- Profit: 73,410.9 - 8,540 = **₹64,870.9** on this one test split.

The implied uplift inside the top 20% is 133.904 / 1,708 = 7.84 percentage points (pp): of 100 people e-mailed in that slice, about 7.8 more visited than would have without the e-mail.

Averaged over the 30 seeds, the mean incremental at 20% is 130.033 visits and every seed has 1,708 contacts, so the mean profit is 130.033 x 548.2356 - 8,540 = ₹71,288.8 - ₹8,540 = **₹62,748.8**. This matches `profit_20pct_mean` = 62,748.77 for the S-learner in reports/tables/profit_summary.csv (and "₹62,749" in README section 5).

Compare with the other strategies at the same 20% budget, same file: naive ₹47,739, random ₹33,967, T-learner ₹60,074, causal forest ₹62,579. So at a **fixed small budget**, every uplift model beats the naive response model by about ₹10,000 to ₹15,000 per split. Keep that in mind: it is not the same as "uplift wins overall", as section 5 shows.

---

## 2. What is a visit worth? Value-per-visit, ₹548 and ₹504

**Intuition.** We cannot price Hillstrom purchases directly, because buyers are rare (control conversion rate 0.573%, README section 5 Data table; 19 to 57 buyers per arm per test split, PLAN.md section 15). So we price the much more frequent outcome, a visit, at "how much money a visit brings in on average when we did nothing".

**Definition.** Value per visit (US$) = total spend of control-arm customers / number of control-arm visits, computed on the **seed-42 training rows only** (no test rows), then converted at ₹85 per US$ (`src/simulate.py:value_per_visit_usd`, `src/simulate.py:default_values`, constant `FX_INR_PER_USD = 85.0` in src/simulate.py).

Why control arm only? Because the e-mail itself might change how much a visitor spends. Using the "no e-mail" world gives the value of an ordinary visit.

**Formula.**

```
value_inr = (sum of spend over control train rows / sum of visits over control train rows) x 85
```

### Worked example 2: recomputing ₹548 and ₹504 by hand

I re-ran the computation read-only from the processed data and the saved seed-42 split (`src/data.py:load_dataset`, `src/split.py:load_train_val`):

| | Hillstrom A (Mens) | Hillstrom B (Womens) |
|---|---|---|
| control rows in seed-42 train | 12,784 | 12,784 |
| visits among them | 1,358 | 1,358 |
| spend among them (US$) | 8,055.56 | 8,758.87 |
| US$ per visit | 8,055.56 / 1,358 = 5.93193 | 8,758.87 / 1,358 = 6.44983 |
| x ₹85 | 5.93193 x 85 = **₹504.21** | 6.44983 x 85 = **₹548.24** |

The stored values agree: `usd` 5.931929 and 6.449831, `inr` 504.21 and 548.24 (source: reports/tables/sim_assumptions.json).

Step by step for B: 6 x 85 = 510; 0.44983 x 85 = 38.24; 510 + 38.24 = 548.24.

**A surprise worth knowing for the viva.** The "No E-Mail" arm is the *same* 21,306 customers in both experiments (A and B are each built from the three-arm Hillstrom file by dropping the other e-mail arm, reports/cleaning_log.md). Over the whole control arm, spend is US$13,908.33 over 2,262 visits, i.e. ₹522.64 per visit, identical for A and B (reproduced for this handbook with `load_dataset("hillstrom_a")` and `load_dataset("hillstrom_b")`, not stored in a repo file). So the ₹44 gap between ₹548 and ₹504 is **not** a difference between the two campaigns. It exists only because the seed-42 split of A and the seed-42 split of B put different control customers into "train". The split is stratified on treatment x visit (`src/split.py:strat_key`), which is why both get exactly 12,784 control rows and 1,358 control visitors; the spend differs because a few big spenders land on one side or the other. Recomputing B over all 30 seeds gives a range of about ₹409 to ₹639 per visit, median ₹509 (reproduced the same way, not stored). This is a measurement limitation, discussed in [Chapter 15](15_limitations.md).

**Criteo** is priced differently: incremental **conversions** at **₹500 each**, a pure assumption (`DEFAULT_VALUE_PER_CONVERSION = 500.0` in `src/config.py`; "source": "assumption" in sim_assumptions.json). Criteo has no spend column, so there is nothing to derive a value from. Criteo is ranked by the visit models (the primary choice, PLAN.md section 1) and, as a sensitivity check, by the conversion models (`SCENARIOS` in `src/simulate.py`).

---

## 3. Cost assumptions: ₹5 per e-mail, ₹0.2 per impression

**Intuition.** An e-mail and a banner ad are different products with very different prices. One cost number for both would make one of them absurd.

**Definition.** `DEFAULT_COST_PER_CONTACT = {"hillstrom": 5.0, "criteo": 0.2}` in `src/config.py`; channel names "e-mail" and "display impression" (`COST_CHANNEL`, same file). Both are labelled ASSUMPTIONS in the code comment.

### Why ₹5 per impression was wrong for Criteo

In Phase 6 one default, ₹5 per contact, was used for both datasets (session notes, decision 10; reports/preregistration_deviations.md records the config change at 17:40:53 on 29 Oct). Display advertising is priced per thousand impressions (CPM). ₹5 per impression means:

```
₹5 per impression x 1,000 impressions = ₹5,000 CPM
```

₹0.2 per impression is ₹200 CPM. Whether ₹200 is the "right" Indian CPM is UNKNOWN (would come from an Indian ad-platform rate card; no such source is in the repo). What we can show is that ₹5 made the whole Criteo channel look ruinous, using only repo numbers:

- Contacting everyone breaks even at **₹0.59** per impression (section 7 below).
- On one Criteo test split (839,061 rows, source: profit_summary.csv `n_rows_mean`), contacting everyone produces on average 0.0011711 x 839,061 = 982.6 extra conversions, worth 982.6 x ₹500 = ₹491,300.
- At ₹0.2 the impressions cost 839,061 x 0.2 = ₹167,812, so profit is about ₹323,500 (stored: ₹323,504, profit_summary.csv, criteo random/100%).
- At ₹5 the same impressions would cost 839,061 x 5 = ₹4,195,305, a loss of about ₹3.7 million (derived arithmetic, toy example built from repo numbers; the old Phase 6 table `cost_sensitivity.csv` was deleted by `src/simulate.py:main`).

Even the best tiny slice of customers (naive top 1%) only breaks even at ₹12.59 (break_even_cost.csv). At ₹5 nearly every Criteo plan would have been reported as "advertising loses money", which says more about the price assumption than about the models.

### Hillstrom: ₹5 per e-mail

₹5 per e-mail is also an assumption. The cost crossover (section 6) is the honest answer to "what if it is not ₹5?": it reports results for every cost from ₹1 to ₹50.

| dataset | priced outcome | value (assumption) | cost per contact (assumption) | cost grid |
|---|---|---|---|---|
| Hillstrom A | visit | ₹504.21 | ₹5 per e-mail | ₹1 to ₹50 |
| Hillstrom B | visit | ₹548.24 | ₹5 per e-mail | ₹1 to ₹50 |
| Criteo | conversion | ₹500 | ₹0.2 per impression | ₹0.05 to ₹2 |

(source: reports/tables/sim_assumptions.json; grids from `COST_GRIDS` in src/simulate.py)

---

## 4. Choosing the budget on validation, not test

**Intuition.** If you choose your exam answers after seeing the marking scheme, your score says nothing about how well you know the subject. Picking the "best budget" by looking at the test profit curve and then reporting the test profit at that budget is exactly that.

**Definition.** For each seed and strategy, `src/simulate.py:choose_on_validation` finds the budget (1% to 100%) where **validation** profit is highest, then reports **test** profit at that budget. For the "best uplift plan" the **model** is chosen the same way: the (uplift model, budget) pair with the highest validation profit (`src/simulate.py:plans_at_cost`). NaN validation profits are never chosen.

```
b*(seed)            = argmax over b of profit_val(seed, b)
reported(seed)      = profit_test(seed, b*(seed))
reported (strategy) = mean over seeds of reported(seed)
```

The old Phase 6 method is kept only as `optimistic_superseded_test_argmax_budget` and `optimistic_superseded_test_argmax_profit` in profit_summary.csv. Read precisely, it is: average the **test** curve over seeds, then take its maximum (`src/simulate.py:summarise`, `opt = argmax(mean_test)`). One budget for all seeds, picked by looking at the test rows.

### The best evidence for why this matters: the conclusion flips

Hillstrom B at ₹5 per e-mail. Contacting everyone earns ₹169,813 per split (profit_summary.csv `profit_100pct_mean`).

| strategy | optimistic (test-chosen) budget and ₹ | validation-chosen median budget and test ₹ | beats everyone? optimistic / honest |
|---|---|---|---|
| T-learner | 99%, ₹171,480 | 90%, ₹164,824 | yes / no |
| S-learner | 83%, ₹170,433 | 76%, ₹165,280 | yes / no |
| Class transformation (TO) | 98%, ₹171,030 | 85.5%, ₹163,048 | yes / no |
| CT standard | 100%, ₹169,813 | 91.5%, ₹163,814 | tie / no |
| Causal forest | 100%, ₹169,813 | 82%, ₹160,203 | tie / no |
| Naive | 100%, ₹169,813 | 99.5%, ₹168,066 | tie / no |

(source: reports/tables/profit_summary.csv, columns `optimistic_superseded_*` and `val_chosen_budget_median`, `test_profit_at_val_choice_mean`)

With test-chosen budgets, three uplift models appear to beat sending to everyone. With honest, validation-chosen budgets, **none** do. Same models, same data, opposite headline. The optimistic number is always at least as high as blanket send by construction (100% is one of the candidates and the max is taken on the very rows being scored).

On Criteo the effect is small (naive: optimistic 27%, ₹406,067; honest 29%, ₹404,879) because each test split has 839,061 rows and the curves are smooth.

### Stability rule

**Intuition.** If 30 different splits of the same data each recommend a wildly different budget, then "the best budget" is not a real property of the data.

**Definition.** For each strategy, take the 30 (or 5) per-seed chosen budgets; spread = 90th percentile minus 10th percentile (`src/simulate.py:spread`). If spread > 20 percentage points (`UNSTABLE_SPREAD_PP = 20` in src/simulate.py) the budget is labelled **unstable** (`val_chosen_stability`). With 30 seeds the p10 to p90 range is robust to one odd seed; with 5 seeds it is close to the old min-max rule (README section 8).

Worked example: Hillstrom B S-learner chose budgets from 51% to 100%, p10 to p90 spread 47.0 pp, so **unstable**. The naive model chose 88% to 100%, spread 4.6 pp, **stable**. On Criteo the T-learner is unstable (17% to 100%, spread 51.4 pp); the S-learner is stable (28% to 42%, 12.0 pp). (source: profit_summary.csv `val_chosen_budget_min/max`, `val_chosen_budget_spread_pp`)

In the figures, unstable strategies get "[budget unstable]" in the legend (`src/simulate.py:plot_profit`); PLAN.md section 15 describes the planner's "unstable, show the curve only" fallback.

---

## 5. Send to all vs targeting

**Intuition.** Targeting saves postage but loses the extra visits from the people you skip. When postage is cheap compared with what a visit is worth, skipping anyone who has a positive effect loses money, so you should send to everyone.

`src/simulate.py:blanket_vs_best` compares, per seed, each strategy at its validation-chosen budget against contacting 100% (on the same test rows), and counts in how many seeds the strategy was ahead.

| dataset (cost) | best strategy vs everyone | mean gain per split | p10 to p90 | splits ahead |
|---|---|---|---|---|
| Hillstrom A (₹5) | Naive | -₹749 | -₹2,827 to ₹0 | 0/30 |
| Hillstrom A (₹5) | S-learner | -₹867 | -₹2,364 to ₹0 | 1/30 |
| Hillstrom B (₹5) | Naive | -₹1,747 | -₹3,798 to +₹476 | 6/30 |
| Hillstrom B (₹5) | S-learner | -₹4,532 | -₹18,868 to +₹9,629 | 9/30 |
| Criteo visit ranking (₹0.2) | Naive | +₹81,375 | +₹73,830 to +₹91,198 | 5/5 |
| Criteo visit ranking (₹0.2) | S-learner | +₹66,715 | +₹57,915 to +₹76,302 | 5/5 |

(source: reports/tables/blanket_vs_best.csv)

So at the default prices:

- **Hillstrom (both)**: e-mail everyone. At ₹5 an e-mail costs about 0.9% of a ₹548 visit, far below the average uplift, so even "weak" customers are worth e-mailing.
- **Criteo**: targeting clearly beats showing the ad to everyone, but the **naive** model is the best targeter (it beats the S-learner by about ₹14,700 per split on average). On Criteo the naive and uplift rankings overlap heavily (Spearman 0.87 for visit, README section 5 Rank overlap), so a model of "who converts" is nearly the same list as "who is persuaded".

This is not a failure of uplift modelling. It is the point: uplift ranking only pays when (a) the effect really varies between customers and (b) contacts are expensive enough that you must skip some. Section 6 finds where that happens.

---

## 6. Cost crossover: when does uplift beat both?

**Intuition.** Slide the e-mail price from ₹1 to ₹50. At ₹1 you e-mail everyone. At ₹50 almost nobody is worth it. Somewhere in the middle, choosing *who* to e-mail matters most, and that is where an uplift model should win.

**Definition.** For every cost on the grid, `src/simulate.py:plans_at_cost` computes three plans per seed on test: blanket send, naive at its validation-chosen budget, and the best uplift plan (model and budget chosen on validation). The results per cost and seed are in reports/tables/cost_curve_by_seed.csv. `src/simulate.py:crossover` then reports the first grid cost where the **mean** uplift plan is ahead of both others (`src/simulate.py:first_crossing`), the last cost where it is still ahead (`ahead_window_end`), the peak advantage, and per-seed crossovers.

| dataset | ranking | ahead of both (mean curve) | peak advantage per split | splits ahead at peak | per-split crossover median (p10 to p90) |
|---|---|---|---|---|---|
| Hillstrom A | visit | ₹41 to ₹46 | ₹3,849 at ₹43 | 16/30 | ₹35.5 (₹7 to ₹46) |
| Hillstrom B | visit | **₹10 to ₹45** | **₹50,369 at ₹26** | **29/30** | ₹9 (₹1.9 to ₹14) |
| Criteo | visit | never on ₹0.05 to ₹2 | never ahead (best point -₹5,438 at ₹0.05) | 2/5 | ₹0.05 (₹0.05 to ₹1.45), 3/5 splits ever cross |
| Criteo | conversion (sensitivity) | ₹0.35 only | ₹2,129 at ₹0.35 | 4/5 | ₹0.25 (₹0.07 to ₹0.75) |

(source: reports/tables/cost_crossover.csv)

### Reading the Hillstrom B window honestly

Mean test profit per split from cost_curve_by_seed.csv (averaged over 30 seeds):

| cost per e-mail | blanket | naive plan | best uplift plan | uplift ahead in |
|---|---|---|---|---|
| ₹5 | ₹169,813 | ₹168,066 | ₹162,031 | 8/30 |
| ₹9 | ₹135,657 | ₹132,136 | ₹134,928 | 12/30 |
| ₹10 | ₹127,118 | ₹123,614 | ₹130,908 | 16/30 |
| ₹26 | -₹9,506 | ₹9,225 | ₹60,576 | 29/30 |
| ₹40 | -₹129,052 | -₹9,627 | ₹555 | 21/30 |
| ₹41 | -₹137,591 | -₹8,230 | -₹1,974 | 19/30 |
| ₹45 | -₹171,747 | -₹9,670 | -₹8,890 | 12/30 |

(means and "ahead" counts computed from reports/tables/cost_curve_by_seed.csv; the ahead count is the number of seeds where uplift_best > max(blanket, naive_best))

Three things to say in the viva:

1. **₹10 to ₹40 is where uplift makes money and beats both.** At ₹26 it earns ₹60,576 per split while blanket send loses ₹9,506 and naive makes only ₹9,225, ahead in 29 of 30 splits. This is the strongest business result in the project.
2. **₹41 to ₹45 is "loses less", not "makes money".** The mean uplift plan is negative there; it is "ahead" only because the alternatives lose more. README section 5 Headline item 4 and the product's About page (`web/app/about/page.tsx`) quote "₹10 to ₹45" without this nuance.
3. **The ₹10 crossover is fragile.** At ₹10 the uplift plan is ahead in only 16/30 splits, a coin flip. The per-split crossovers have a median of ₹9 with p10 to p90 ₹1.9 to ₹14. The robust statement is "from about ₹10 to ₹15 upward, and decisively by ₹20 to ₹30".

Hillstrom A's ₹41 to ₹46 window peaks at ₹3,849 per split with 16/30 splits ahead: indistinguishable from noise, consistent with "no model beats naive on Hillstrom A" (README section 5).

Criteo visit ranking: naive stays ahead everywhere on the grid (e.g. at ₹0.2: naive ₹404,879 vs best uplift ₹376,686 vs blanket ₹323,504, computed from cost_curve_by_seed.csv).

### Why the crossover depends only on cost / value

**Intuition.** Doubling the value of a visit and doubling the price of an e-mail is the same business with the currency changed. Every decision is identical; every profit is doubled.

**Algebra.** Write r = cost / value. Then

```
profit(k) = inc(k) x value - k x cost = value x ( inc(k) - k x r )
```

- The budget that maximises validation profit maximises `inc(k) - k x r`, which depends only on r.
- The model chosen on validation is chosen by comparing the same quantity, so it also depends only on r.
- Test profit at that choice is `value x (something that depends only on r)`, so it scales linearly with value.
- Whether one plan beats another is a sign comparison of two such numbers, so it depends only on r.

Therefore the crossover is really a **ratio**: for Hillstrom B, ₹10 / ₹548.24 = 1.82% of a visit's value; the window end ₹45 / ₹548.24 = 8.2%; the peak ₹26 / ₹548.24 = 4.74%. If you believe a visit is worth ₹1,096 instead of ₹548, the crossover moves to about ₹20.

I checked this numerically, read-only: `plans_at_cost` at (value ₹548.24, cost ₹10) and at (value ₹1,096.47, cost ₹20) gives the same chosen budgets and models in every seed and exactly double the profits (reproduced for this handbook with `src.simulate.plans_at_cost` on profit_curves.csv; not stored).

The product uses exactly this fact. `api/planning.py:measured_at` converts the user's (cost, value) into an equivalent cost on the stored grid, `c = cost x v0 / value`, interpolates the measured curve there, and rescales by `value / v0` (docstring of `api/planning.py`; the measured table is built by `api/engine.py:load_measured_table`).

**Why the peak is near ₹26.** Contacting everyone breaks even where cost / value equals the average uplift. Hillstrom B's blanket break-even is ₹24.89 (section 7), i.e. r = 24.89 / 548.24 = 4.539%, which is almost exactly the average measured uplift in the calibration bins (4.543%, `mean_measured` = 0.04543 in reports/tables/uplift_calibration_summary.json; the two are slightly different estimators of the same average effect). Near that cost, blanket send is about ₹0, and a plan that keeps only the high-uplift half captures their positive part. So uplift targeting is worth most when the contact price is close to the average effect.

---

## 7. Break-even cost

**Intuition.** How expensive can a contact get before this plan stops making money?

**Definition.** Set profit = 0 and solve for cost:

```
0 = inc(k) x value - k x cost   =>   break-even cost = value x inc(k) / k
```

i.e. value times the uplift rate in the contacted group (`src/simulate.py:break_even_costs`). Reported for fixed budgets and, separately, for the budget whose break-even is highest on validation (usually a tiny top slice, a different selection from the profit table).

### Worked example 3: break-even for one plan

**Hillstrom B, contact everyone.** Mean incremental visits at 100% on test: 387.62 over 8,539 customers (computed from profit_curves.csv). Break-even = 548.2356 x 387.62 / 8,539 = 548.2356 x 0.045394 = **₹24.89**. Stored: 24.8868 (reports/tables/break_even_cost.csv, hillstrom_b random/100%).

**Hillstrom B, S-learner at 20%.** Mean incremental 130.033 over 1,708 contacts (same in every seed): 548.2356 x 130.033 / 1,708 = 548.2356 x 0.076132 = **₹41.74**. Stored: 41.738 (`break_even_cost_20pct_mean`). Targeting the top fifth roughly doubles the price an e-mail can bear.

**Criteo, contact everyone: ₹0.59.** The five test-split ATEs for conversion are 0.0013108, 0.0011664, 0.0011216, 0.0010375 and 0.0012192 (incremental / contacts at 100%, profit_curves.csv). Their mean is 0.0058555 / 5 = 0.0011711. Break-even = 500 x 0.0011711 = **₹0.586**. Stored: 0.58555 (break_even_cost.csv, criteo random). Cross-check with the full sample: treated conversion 0.305% minus control 0.191% = 0.114 pp (README section 5 Data), and 500 x 0.00114 = ₹0.57, close to the test-split mean.

Targeted Criteo slices bear much higher prices: at 10% budget about ₹3.74 to ₹4.35 depending on the model; the best tiny slice up to ₹12.59 for naive (break_even_cost.csv). Even so, the old ₹5 default was above what a 10% slice could bear.

---

## 8. Calibrating predicted uplift to measured uplift

**Intuition.** A weather forecaster who says "70% chance of rain" is calibrated if it rains on about 70% of such days. Our model says "this customer's visit probability rises by 6 pp". Is that true on average for customers who got that score? We can check, because the experiment is randomised.

**Definition** (`api/calibration.py`). For each of the 30 Hillstrom B seeds:

1. Take that seed's S-learner predictions on its own **test** rows (never seen by that seed's model).
2. Cut the 8,539 rows into 10 equal-count bins by predicted uplift (`api/calibration.py:decile_bins`).
3. In each bin, measured uplift = treated visit rate - control visit rate. Randomisation makes this an unbiased estimate of the bin's true uplift.
4. Pool the 30 x 10 = 300 points (mean prediction, measured uplift, bin size n). The bins hold 256,170 rows in total (30 x 8,539) (source: reports/tables/uplift_calibration.csv).
5. Fit an **isotonic** (non-decreasing) map from predicted to measured, weighted by n (`api/calibration.py:fit_map`).
6. Also fit a weighted straight line measured = slope x predicted + intercept as a summary (`api/calibration.py:weighted_line`). Slope 1 and intercept 0 would mean perfectly calibrated.

The product applies the map to the 30-seed **mean** uplift (`api/scoring.py:Ensemble.calibrate` using `api/calibration.py:apply_map`, linear interpolation between knots, clipped at both ends).

**Results** (source: reports/tables/uplift_calibration_summary.json):

| quantity | value |
|---|---|
| pooled slope | 0.996 |
| intercept | +0.36 pp |
| per-seed slope median (p10 to p90) | 1.02 (0.72 to 1.38) |
| mean predicted vs measured | 4.20 pp vs 4.54 pp |
| top decile predicted vs measured | 8.70 pp vs 8.23 pp |
| bottom decile predicted vs measured | 0.08 pp vs 1.21 pp |
| verdict | "understates the average uplift by 0.34 pp; slope 1.00 (spread between customers about right)" |

**What the figure shows** (reports/figures/uplift_calibration_hillstrom_b.png): grey dots for the 300 bins, orange decile means, the green isotonic map, and the black 45-degree line. The deciles fall in two clusters: deciles 1 to 4 below about 2.5 pp and deciles 6 to 10 between 5 and 9 pp. That gap matches the model-free segment finding (+7.3 pp for past womens buyers vs +1.1 pp for the rest, README section 5 Headline 1): the model has mostly learned "did this customer buy womens items last year".

**Why rank by raw but value by calibrated?** The isotonic map is a staircase with flat steps (for example, every raw value between 1.16 pp and 1.55 pp maps to 1.13 pp, and every raw value between -0.24 pp and 1.15 pp maps to 1.11 pp, knots in uplift_calibration.csv). Ranking by the calibrated value would create big ties. Because the map never decreases, ranking by raw gives the same order with ties broken by the model (`api/planning.py` docstring; `api/planning.py:compute_plan` sorts by `uplift_raw`, sums `uplift_calibrated`).

---

## 9. Why raw model numbers mislead

There are two separate traps.

### Trap 1: the circular "uplift beats naive" comparison

The first product version showed a KPI "uplift plan vs naive plan" where **both** rankings were valued with the uplift model's own predicted uplifts (session notes, decision 15). That comparison is circular:

> For any score s, the k customers with the highest s have the largest possible sum of s.

So "sum of predicted uplift over the uplift model's top k" is always at least "sum of predicted uplift over naive's top k", for every k. Uplift wins by construction, whatever the truth. It was replaced by the **"Measured on the held-out experiment"** card, which reads cost_curve_by_seed.csv: real treated-minus-control outcomes on test rows, budgets chosen on validation. The code now says so explicitly: "The naive ranking is NOT valued with the uplift model here (that comparison is circular); it appears only in the measured part" (docstring of `api/planning.py`), and the API disclaimer "The naive ranking is compared only with measured held-out results, never valued with this model" (`api/engine.py`).

### Trap 2: raw uplift is biased at the bottom and top

The raw S-learner predicts 0.08 pp for its bottom decile, but 1.21 pp was measured; it predicts 8.70 pp for the top decile, but 8.23 pp was measured (uplift_calibration_summary.json). Raw scores therefore undervalue the "weak" customers and overvalue the best ones, which pushes the raw planner towards smaller budgets than the evidence supports. The calibrated planner adds 0.34 pp per customer on average.

On the 200 demo customers the mean raw uplift is 4.36 pp and the mean calibrated uplift is 4.76 pp (reproduced for this handbook by `GET /sample?n=200` then `POST /score` through FastAPI's TestClient; not stored in a repo file).

There is a related persona effect: raw negative predictions measured about +1.1 to +1.2 pp (the map sends raw values between -0.24 pp and +1.15 pp to +1.11 pp, uplift_calibration.csv knots; bottom decile measured 1.21 pp), so a "Sleeping dog" label on the raw scale was misleading. The product labels personas on the calibrated scale (session notes, decision 17; `api/scoring.py:Ensemble.label` calls `src/explain.py:persona_label`).

---

## 10. The product's recommendations at ₹5 and ₹26

The product (FastAPI + Next.js, [Chapter 12](12_product_ui.md)) gives two kinds of numbers for an uploaded customer list:

- **Model estimates**: calibrated expected extra visits, profit at each budget, "best budget" = the first budget with the highest estimated profit (`api/planning.py:compute_plan`, mirrored in `web/lib/plan.ts:planFromPrepared`).
- **Measured**: the held-out experiment's mean test profit per 1,000 customers for send-to-all, naive and best uplift plan at the equivalent cost (`api/planning.py:measured_at`, `web/lib/plan.ts:measuredAt`).

The acceptance test `tests/test_api.py:test_acceptance_recommendations_at_5_and_26` asserts, on 200 demo customers: at ₹5 the best budget is at least 90% and the measured best is "send_to_all"; at ₹26 the best budget is profitable and below 90%, and the measured best is "uplift". The exact values below were reproduced for this handbook by running that same request sequence read-only (TestClient, `/sample?n=200`, `/score`, `/plan` with value ₹548.2356); they match the session notes.

### At ₹5 per e-mail

| | contacts | extra visits (calibrated) | profit (model estimate) |
|---|---|---|---|
| best budget 97% | 194 | 9.5106 | 9.5106 x 548.2356 - 194 x 5 = 5,214.0 - 970 = **₹4,244.0** |
| send to all | 200 | 9.5184 | 9.5184 x 548.2356 - 200 x 5 = 5,218.3 - 1,000 = **₹4,218.3** |

The estimated gain of targeting is ₹25.7 on 200 customers: negligible. The measured card agrees: per 1,000 customers, send to all ₹19,887, naive ₹19,682, best uplift plan ₹18,975, so **best = send to all**. Check: ₹169,813 per split x 1,000 / 8,539 = ₹19,887 (cost_curve_by_seed.csv, ₹5 row means).

### At ₹26 per e-mail

| | contacts | extra visits (calibrated) | profit (model estimate) |
|---|---|---|---|
| best budget 58% | 116 | 8.5144 | 8.5144 x 548.2356 - 116 x 26 = 4,667.9 - 3,016 = **₹1,651.9** |
| send to all | 200 | 9.5184 | 5,218.3 - 5,200 = **₹18.3** |

Measured card per 1,000 customers: send to all -₹1,113, naive ₹1,080, best uplift plan ₹7,094, uplift budget median 53%, uplift ahead in **29/30** splits, so **best = uplift**. Check: -₹9,506 x 1,000 / 8,539 = -₹1,113; ₹60,576 x 1,000 / 8,539 = ₹7,094.

**The story for the examiner:** at cheap e-mail prices the product honestly tells the user to e-mail everyone; once an e-mail costs about 5% of a visit's value, it recommends e-mailing a little over half the list, and the held-out experiment backs that up in 29 of 30 splits.

---

## 11. Where it all lives

| file | what it holds |
|---|---|
| `src/simulate.py` | all business tables and figures (`src/simulate.py:main`) |
| reports/tables/sim_assumptions.json | FX, values per visit, Criteo value, cost defaults, cost grids |
| reports/tables/profit_curves.csv | 96,000 rows: incremental outcome per part x seed x strategy x budget (value-free) |
| reports/tables/profit_summary.csv | per strategy: test ₹ at 10/20/30/100%, validation-chosen budget, stability, optimistic columns |
| reports/tables/blanket_vs_best.csv | each strategy vs contacting everyone |
| reports/tables/cost_curve_by_seed.csv | per cost x seed: blanket, naive best, uplift best |
| reports/tables/cost_crossover.csv | crossover, window, peak, per-seed crossovers |
| reports/tables/break_even_cost.csv | break-even cost per contact |
| reports/business_summary.md | generated text summary |
| `api/calibration.py` | calibration map and figure |
| `api/planning.py` | product plan arithmetic (reference for `web/lib/plan.ts`) |

---

## In 3 sentences

Profit is incremental outcome times an assumed rupee value minus contacts times an assumed cost, with the budget (and, for the best uplift plan, the model) chosen on validation and scored on test, which reverses the optimistic Phase 6 impression that uplift beats e-mailing everyone at ₹5. On Hillstrom B, targeting by uplift pays only in a middle band of e-mail prices, from about ₹10 to ₹40 it makes money and beats both blanket send and naive (peak ₹50,369 per split at ₹26, 29/30 splits), and because every decision depends only on cost divided by value, that band is really "1.8% to about 7% of a visit's value". The product values plans with uplift calibrated against measured treated-minus-control rates and never values the naive ranking with the uplift model, so at ₹5 it recommends e-mailing everyone and at ₹26 it recommends 58% of the demo list, matching the held-out evidence.

## Viva traps

1. **"Your models beat naive by ₹15,000 at a 20% budget, so uplift wins?"** No. At a fixed small budget they do (S-learner ₹62,749 vs naive ₹47,739 at 20%, profit_summary.csv), but nobody should pick 20% at ₹5 per e-mail: the best plan is to e-mail everyone, and no strategy beats that on honest, validation-chosen budgets (blanket_vs_best.csv).
2. **"Why not just pick the budget with the highest test profit?"** Because that uses the test rows twice, for choosing and for scoring. On Hillstrom B the test-chosen numbers show three uplift models beating blanket send; validation-chosen numbers show none (profit_summary.csv `optimistic_superseded_*`).
3. **"Why is a visit worth ₹548 in B but ₹504 in A?"** Not because of the campaigns: both share the same no-e-mail customers. The difference comes only from which control customers fell into the seed-42 training rows, since spend is driven by a few buyers. Over all control customers it is ₹522.64 for both.
4. **"Uplift beats both up to ₹45, so use it there?"** From ₹41 to ₹45 the uplift plan loses money on average (-₹1,974 at ₹41, -₹8,890 at ₹45, cost_curve_by_seed.csv). It only loses less. At those prices the right answer is "do not send at all".

## Self-test

1. Using the numbers in this chapter, compute Hillstrom B's blanket-send break-even cost per e-mail and explain why it is close to the cost at which the uplift plan's advantage peaks.
2. If a visit were worth ₹274 instead of ₹548 (all else equal), at roughly what e-mail cost would the Hillstrom B crossover begin, and why?
3. Why does ranking customers by calibrated uplift give worse behaviour than ranking by raw uplift and valuing with calibrated uplift?
