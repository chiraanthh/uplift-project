# 16. Viva bank

This chapter is a drill book. It holds 98 questions an examiner could ask, grouped from easy to hostile. Each answer is 2 to 4 lines long, gives one number where a number helps, and names the file that backs it up. Read the answer out loud, then open the file and find the number yourself. If you can do that for every question, you can defend the project.

How to use it:

- **First pass:** read the Basic and Intermediate answers until you can say them without looking.
- **Second pass:** cover each answer, say your own version, then compare.
- **Third pass:** Hard and Hostile. These test whether you understand the *reasons* and the *limits*, not just the numbers.
- The deep explanations live in the other chapters. This chapter only points to them, for example [Chapter 6](06_evaluation.md) for metrics and [Chapter 7](07_statistics.md) for the tests.

A good viva answer has three parts: **the claim, the number, the file.** For example: "Uplift beats naive on Hillstrom B. The S-learner's Qini is higher by +0.0490 over 30 splits, Holm p 0.00139. It is in `reports/tables/vs_naive_30seed.csv`." Examiners trust an answer that ends with a file name.

## The twelve numbers to know by heart

Learn these twelve first. Most questions come back to one of them.

| # | Number | What it means | Source |
|---|---|---|---|
| 1 | +0.0490 [+0.0248, +0.0733] | Hillstrom B / visit, S-learner Qini minus naive Qini, mean over 30 splits, 95% corrected CI | reports/tables/vs_naive_30seed.csv |
| 2 | 30/30, p Holm 0.00139 | S-learner beat naive on every split; Holm-adjusted p | reports/tables/vs_naive_30seed.csv |
| 3 | 5 of 5 significant | all five uplift models beat naive on Hillstrom B / visit after Holm | README.md section 5 |
| 4 | -0.0127, p Holm 0.203 | Hillstrom A / visit, S-learner vs naive: noise | reports/tables/vs_naive_30seed.csv |
| 5 | +7.3 pp vs +1.1 pp | Womens e-mail visit lift for past womens buyers vs non-buyers (raw data, no model) | reports/explain_summary.md section 4 |
| 6 | Cochran's Q 94.2 | heterogeneity test on `womens`, Hillstrom B / visit, Holm p about 2e-21 | README.md section 5 headline |
| 7 | ρ 0.87 and 0.81 | Criteo rank correlation naive vs best uplift model (visit, conversion) | reports/phase5_summary.md section 3 |
| 8 | ₹10 to ₹45 | e-mail cost band where the best uplift plan beats both blanket send and naive (Hillstrom B) | reports/tables/cost_crossover.csv |
| 9 | ₹50,369 at ₹26 (29/30) | peak advantage per split, and share of splits ahead there | reports/tables/cost_crossover.csv |
| 10 | ₹548 per visit, ₹5 per e-mail | Hillstrom B value and cost assumptions | reports/business_summary.md |
| 11 | slope 0.996, 4.20 vs 4.54 pp | calibration of predicted uplift against measured uplift | reports/tables/uplift_calibration_summary.json |
| 12 | R² 0.998 and 0.86 | SHAP surrogate fidelity vs the seed-42 model and vs the 30-model mean | reports/explain_summary.md, `GET /meta` (`api/engine.py:Engine.meta`) |

---

## Basic

**Q1. In one sentence, what does this project do?**
It finds the customers whose behaviour an e-mail actually *changes*, instead of the customers who would buy anyway, and prices that choice in rupees. A normal model asks "who will visit"; this one asks "who will visit *because* we e-mailed them" (source: README.md, opening lines).

**Q2. Why not just build a click or response model?**
A response model ranks people who are likely to visit anyway (sure things), so part of the budget is wasted on people the e-mail does not change. We kept that model as the "naive" baseline because it is what a normal campaign uses. On Hillstrom B / visit its mean Qini is 0.0171 against 0.0661 for the S-learner (source: reports/tables/master_results_30seed.csv).

**Q3. What are the customer types?**
Persuadable (visits only if e-mailed), sure thing (visits anyway), lost cause (never visits), sleeping dog (the e-mail makes a visit *less* likely). The project also splits persuadables into "Persuadable" and "Persuadable (high base)" by their baseline visit rate (source: README.md section 4, `src/explain.py:persona_label`).

**Q4. Define uplift.**
Uplift for a customer with features x is P(visit | e-mail, x) minus P(visit | no e-mail, x), also called the CATE (conditional average treatment effect). Toy example: if 15 of 100 similar e-mailed customers visit and 10 of 100 similar non-e-mailed customers visit, uplift is 15% - 10% = 5 pp. See [Chapter 2](02_causal_basics.md).

**Q5. Why can't you just measure each person's uplift?**
Each person is either e-mailed or not, never both, so their personal uplift is never observed. This is the "fundamental problem of causal inference". We can only measure uplift on *groups*, which is why every metric compares treated and control customers inside a ranked slice (source: PLAN.md section 11, "Ground truth? None per person").

**Q6. Why does the project need randomised experiments?**
Random assignment makes the e-mailed and non-e-mailed groups alike on average, so the difference in their visit rates is caused by the e-mail. Without randomisation, a difference could come from *who* was chosen to be e-mailed. All three datasets are randomised experiments (source: README.md opening lines).

**Q7. How did you check the randomisation?**
With the standardised mean difference (SMD) of every feature between arms; below 0.1 means balanced. The largest |SMD| is 0.016 on Hillstrom A, 0.014 on Hillstrom B and 0.050 on Criteo, and no feature is flagged (source: reports/tables/hillstrom_a_smd.csv, hillstrom_b_smd.csv, criteo_smd.csv; `src/eda.py:smd_table`).

**Q8. What is the average effect (ATE) in each experiment?**
Visit rate treated minus control: Hillstrom A 18.28% - 10.62% = +7.66 pp, Hillstrom B 15.14% - 10.62% = +4.52 pp, Criteo 4.84% - 3.83% = +1.02 pp (source: reports/tables/hillstrom_a_ate.csv, hillstrom_b_ate.csv, criteo_ate.csv). Every campaign helps on average; the question is *for whom*.

**Q9. Which datasets did you use, and why these?**
Hillstrom (MineThatData 2008, 64,000 customers, three arms) because its features are readable, and Criteo Uplift v2.1 (13,979,592 rows, anonymised features) for scale. X5 RetailHero was optional and not used (source: reports/cleaning_log.md, PLAN.md section 15).

**Q10. Why split Hillstrom into A and B?**
Hillstrom has three arms: Mens e-mail, Womens e-mail, no e-mail. Each pair "one e-mail vs no e-mail" is a clean two-arm experiment. A keeps 42,613 rows (Mens vs none), B keeps 42,693 rows (Womens vs none); the other e-mail arm is dropped in each (source: reports/cleaning_log.md).

**Q11. Why a 30% sample of Criteo and not all of it?**
The full file has 13,979,592 rows; a seeded Bernoulli 30% sample gives 4,195,302 rows, which fits the 10 GB memory budget with the causal forest (peak 6.7 GB). The sample started at 10% and was raised to 30% once memory headroom was seen (source: reports/cleaning_log.md, README.md section 2 runtimes, `src/config.py`).

**Q12. Why is visit the main outcome and not purchase?**
Purchases are rare: the Hillstrom control conversion rate is 0.573%, so each test split has only 19 to 57 buyers per arm. Visit is frequent and stable, so model comparisons on it have power. Conversion and spend are reported as exploratory (source: README.md section 5 data table, reports/phase5_summary.md section 4).

**Q13. What cleaning did you do?**
Very little was needed: no missing values in any dataset. Duplicates were kept, the `Surburban` typo was kept, numeric columns were downcast, and Criteo's `exposure` column was excluded from features (source: reports/cleaning_log.md, `src/data.py:clean_hillstrom`).

**Q14. Why did you keep exact duplicate rows?**
Each row is a separate customer who happens to share coarse features (4,349 duplicates in A, 4,438 in B, 187,063 in Criteo). Dropping them would remove real customers unevenly and could bias the arms (source: reports/cleaning_log.md).

**Q15. Why is `exposure` not a feature?**
`exposure` records whether the Criteo ad was actually shown, which happens *after* treatment assignment. Using it would leak the treatment into the features. It is listed in `FORBIDDEN_FEATURES` together with treatment, segment and all outcomes (source: reports/cleaning_log.md, `src/config.py`).

**Q16. How are the data split?**
60% train, 20% validation, 20% test, stratified on treatment x outcome, with a fixed seed per split. Seeds 42 to 46 for every dataset, plus 47 to 71 for Hillstrom (source: README.md section 2, `src/split.py:make_split`).

**Q17. What is the naive model exactly?**
A LightGBM classifier trained on all training rows, treated and control alike, with no treatment column. Its score is P(visit | features), so it ranks likely visitors first (source: `src/models.py:NaiveResponseModel`).

**Q18. What is a T-learner?**
Two models: one trained only on e-mailed customers, one only on non-e-mailed customers. Uplift = prediction of the treated model minus prediction of the control model. Toy example: 0.16 - 0.10 = 0.06, so 6 pp (source: `src/models.py:TLearner`).

**Q19. What is an S-learner?**
One model with `treatment` as an extra feature. Uplift = f(x, t=1) - f(x, t=0): predict the same customer twice, once with the flag on and once off (source: `src/models.py:SLearner.predict_uplift`).

**Q20. What is class transformation?**
A trick that turns uplift into one ordinary learning problem. The transformed-outcome version regresses z = y(t - p) / (p(1 - p)), whose average for similar customers equals their uplift. The standard 50/50 version classifies "treated responder or control non-responder" and sets uplift = 2P - 1 (source: `src/models.py:transformed_outcome`, `src/models.py:ClassTransformationModel`).

**Q21. What is the causal forest?**
EconML `CausalForestDML`: a forest whose splits look for differences in the *effect*, not in the outcome, with nuisance models for outcome and treatment removed first (double machine learning). It was planned as the main method and reframed as an "advanced comparator" (source: `src/models.py:CausalForestModel`, PLAN.md section 1).

**Q22. What is a Qini curve?**
Sort customers by the model's score, then walk down the list. At each point, plot the extra visits caused so far: treated visitors minus control visitors scaled to the treated count. A good model rises steeply at the start. See [Chapter 6](06_evaluation.md) and `src/metrics.py:qini_curve`.

**Q23. What is the Qini coefficient?**
The area between the model's Qini curve and the random diagonal, divided by the same area for a perfect model. 0 means no better than random, 1 means perfect, negative means worse than random (source: `src/metrics.py:qini_coef`).

**Q24. What is uplift@k?**
The measured uplift (treated rate minus control rate) among the top k% of customers by score. On Hillstrom B / visit at 10%, S-learner 8.2 pp, naive 5.8 pp, random 4.1 pp, mean over 30 splits (source: reports/tables/master_results_30seed.csv, `src/metrics.py:uplift_at_k`).

**Q25. What is your headline result in one breath?**
On Hillstrom B / visit, over 30 pre-registered splits, all five uplift models beat the naive model after Holm correction. The best, the S-learner, gains +0.0490 Qini, wins 30 of 30 splits, p Holm 0.00139. On Hillstrom A and Criteo, uplift does not beat naive (source: README.md section 5).

---

## Intermediate

**Q26. Why repeat the split 30 times instead of using one test set?**
One test set is noisy: on seed 42 the naive Hillstrom B / visit Qini has a bootstrap band of [-0.0334, 0.0269], wider than many model differences. Repeating fresh splits and retraining each time shows how stable a difference is (source: reports/phase5_summary.md section 4).

**Q27. Why is a plain t-test across splits wrong?**
The 30 splits reuse the same 42,693 customers, so the 30 results are correlated and a plain t-test is overconfident. The Nadeau-Bengio correction inflates the variance to s² (1/k + n_test/n_train) and uses t with k - 1 degrees of freedom (source: `src/metrics.py:corrected_resampled_ci`). See [Chapter 7](07_statistics.md).

**Q28. How much does that correction widen the interval?**
With 30 seeds the factor is 1/30 + 0.2/0.6 = 0.367 instead of 1/30 = 0.033, so the variance is 11 times larger and the standard error about 3.3 times larger (computed from the formula in `src/metrics.py:corrected_resampled_ci`). With 5 seeds the factor is 0.2 + 0.333 = 0.533 vs 0.2, about 2.7 times, which matches reports/phase5_summary.md "How to read this".

**Q29. What is Holm-Bonferroni, and why use it?**
When you test 5 models against naive, the chance that at least one "wins" by luck is above 5%. Holm sorts the p-values, multiplies the smallest by 5, the next by 4, and so on, keeping the running maximum. It controls the family-wise error under any dependence (source: `src/metrics.py:holm_adjust`).

**Q30. Show Holm on your real numbers.**
5-seed Hillstrom B / visit raw p: S 0.01039, CT-standard 0.01354, T 0.01379, CT 0.02366, CF 0.02475. Adjusted: 0.01039 x 5 = 0.0519; 0.01354 x 4 = 0.0542; 0.01379 x 3 = 0.0414, but the running maximum keeps 0.0542; the rest also become 0.0542. That is exactly the 0.0519 and 0.0542 in the table (source: docs/handbook/appendix_numbers.md, reports/tables/vs_naive.csv).

**Q31. What do "significant", "marginal" and "noise" mean?**
Significant: the raw 95% CI excludes 0 *and* Holm p < 0.05. Marginal: the raw CI excludes 0 but Holm p >= 0.05. Noise: the raw CI includes 0 (source: README.md section 4 "Verdicts", `src/evaluate.py:verdict`).

**Q32. Why is the random model outside the Holm family?**
Random is a noise-floor baseline, not a candidate method. Putting it in the family would inflate the correction for the real candidates. Its verdict is reported uncorrected and labelled that way (source: reports/phase5_summary.md "How to read this").

**Q33. What did the 5-seed run show on Hillstrom B?**
Every uplift model beat naive on 5 of 5 seeds (raw p 0.010 to 0.025) but none survived Holm (p Holm 0.052 to 0.054), so all were "marginal" (source: reports/preregistration.md, reports/phase5_summary.md section 2).

**Q34. Why did you pre-register the 30-seed extension?**
Adding seeds after seeing a near-miss is a form of optional stopping, which can manufacture significance. Writing down the seeds, test, α and a promise to report any result *before* the new seeds existed limits that. Registered 2026-10-29T17:30:14+0530, sha256 in logs/preregistration.sha256 (source: reports/preregistration.md).

**Q35. Is it still optional stopping?**
Yes, partly, and the README says so. The number of seeds was fixed once (30), no further seeds will be added, and as a conservative check doubling every 30-seed Holm p still leaves all five Hillstrom B models below 0.05 (largest 0.0033 becomes 0.0066) (source: README.md section 6 item 2, reports/preregistration_deviations.md).

**Q36. Why 30 seeds and not 100?**
The correction term n_test/n_train = 1/3 does not shrink with more seeds, so extra seeds buy little: going 5 to 30 shrinks the corrected SE only about 17%. Most of the gain comes from the t critical value, 2.776 at 4 df to 2.045 at 29 df. Criteo was also about 23 minutes per seed (source: reports/preregistration.md; Criteo minutes summed from reports/phase5_summary.md section 6 and divided by 5).

**Q37. What changed after the pre-registration?**
Three files: `src/evaluate.py` (reporting only), `src/config.py` (cost defaults) and `src/metrics.py` (tie fix). Training files `src/models.py`, `src/train.py`, `src/features.py`, `src/split.py` still match their registered hashes, and the test functions were not edited (source: reports/preregistration_deviations.md).

**Q38. What was the tie-break bug?**
When many customers share the same score at a top-k cut, the code took "the first k" in file order. The Criteo file is sorted by treatment and outcome, so file order is not random and biased uplift@k, deciles and profit, mostly for the transformed-outcome model. The fix counts tied rows at their expected value under random order (source: README.md section 4, `src/metrics.py:_expected_cumsums`).

**Q39. Give a toy example of the tie fix.**
Toy example: 4 customers tie on the same score, 2 treated (1 visited) and 2 control (0 visited), and the cut falls after 2 of them. File order might take both treated rows (1 treated visit counted). Random order expects half of each: 1 treated row, 0.5 treated visits, 1 control row. The fix interpolates linearly inside the tie block (`src/metrics.py:_expected_cumsums`, tested in `tests/test_metrics.py:test_ties_count_at_expected_value_under_random_order`).

**Q40. Did the tie fix change any verdict?**
No. The Qini coefficient always grouped ties into one block, so every Qini-based verdict was unchanged. The 5-seed Hillstrom B results recomputed after the fix are identical (S-learner ΔQini +0.0658, p Holm 0.0519) (source: reports/preregistration_deviations.md).

**Q41. Why does uplift win on Hillstrom B?**
Because the effect really varies between customers and naive's ranking misses it. In the raw randomised data the Womens e-mail adds +7.3 pp for past womens buyers but only +1.1 pp for others (Cochran's Q 94.2). Naive and the S-learner only partly agree (Spearman ρ 0.35, top-10% overlap 40%) (source: reports/explain_summary.md section 4, reports/phase5_summary.md section 3).

**Q42. Why does uplift lose on Hillstrom A?**
There is no detectable heterogeneity: no segment variable differs after Holm (closest is `womens`, p Holm 0.334). If the e-mail helps everyone about equally, there is nothing to find, and uplift models only add noise; naive's 30-seed Qini is 0.0277 vs S-learner 0.0151 (source: reports/explain_summary.md section 4, README.md section 5).

**Q43. Why does uplift not win on Criteo?**
Naive and uplift rankings are almost the same: Spearman ρ 0.87 (visit) and 0.81 (conversion), top-10% overlap 66% and 91%. Naive "accidentally" inherits most of the uplift signal. Visit: S-learner +0.0059, marginal; conversion: naive is best and the T-learner is significantly worse (p Holm 0.008) (source: reports/phase5_summary.md sections 2 and 3).

**Q44. Is there a pattern across all three?**
Across 8 dataset/outcome pairs, the rank correlation between overlap and uplift's Qini advantage is -0.45: lower overlap goes with bigger gains. It is descriptive only, 8 points, no significance claimed (source: reports/phase5_summary.md section 3).

**Q45. How is profit computed?**
Profit = incremental visits x value per visit - contacts x cost per contact, where incremental = (treated rate - control rate in the top k) x k. Toy example: top 1,000, rates 15% and 10%, value ₹548, cost ₹5: 0.05 x 1,000 x 548 - 1,000 x 5 = ₹27,400 - ₹5,000 = ₹22,400 (source: README.md section 4 "Profit", `src/metrics.py:profit_curve`).

**Q46. Where does ₹548 per visit come from?**
Control-arm spend divided by control-arm visits on seed-42 train rows gives $6.45 per visit; times an assumed ₹85 per dollar gives ₹548 (Hillstrom A: ₹504). It is an assumption, stated everywhere (source: reports/business_summary.md, `src/simulate.py:value_per_visit_usd`).

**Q47. Why price Hillstrom on visits, not purchases?**
Buyers are too few (19 to 57 per arm per test split) to estimate incremental purchases reliably, so each extra visit is valued at the average spend per visit. Criteo is priced on conversions at an assumed ₹500 (source: reports/phase5_summary.md section 4, reports/business_summary.md).

**Q48. Why ₹0.2 per Criteo impression and not ₹5?**
₹5 per impression means ₹5,000 per thousand impressions (CPM), which is unrealistic for display ads. The default was changed to ₹0.2 and disclosed as a post-registration config change (source: reports/preregistration_deviations.md, `src/config.py`).

**Q49. Why choose the budget on validation and not test?**
Choosing the best budget by looking at test profit and then reporting that test profit is optimistic: you pick the luckiest point. Now each split picks its budget on validation and reports test profit there. Example, Hillstrom B S-learner: test-chosen 83% gave ₹170,433, validation-chosen median 76% gives ₹165,280 (source: reports/business_summary.md, `src/simulate.py:choose_on_validation`).

**Q50. At ₹5 per e-mail, what is the best plan?**
E-mail everyone, on both Hillstrom experiments. On Hillstrom B the best targeted plan (naive at its validation budget) is ₹-1,747 per split behind blanket send on average and ahead in only 6 of 30 splits (source: README.md section 5 business simulation).

**Q51. Why does blanket send win at ₹5?**
Because an e-mail is cheap compared with what an extra visit is worth. Break-even cost for e-mailing everyone on Hillstrom B is ₹24.89 per e-mail, so at ₹5 nearly every e-mail still pays and cutting the list loses visits (source: reports/business_summary.md break-even table).

**Q51b. E-mail is nearly free. When would a contact ever cost ₹10 to ₹45?**
For plain e-mail it would not, so the practical advice there is to e-mail everyone. The range is a what-if for contacts with real extra cost per customer. It scales with the value of a visit: ₹10 to ₹45 is about 2% to 8% of ₹548. The experiment tested e-mail only, so using it for post or calls would need its own randomised test, and unsubscribes or annoyance are not measured.

**Q52. What is the cost crossover?**
The range of e-mail costs at which the best uplift plan beats *both* blanket send and naive's plan on test. Hillstrom B: ₹10 to ₹45, peak ₹50,369 per split at ₹26 with 29 of 30 splits ahead. Hillstrom A: only ₹41 to ₹46, peak ₹3,849 at ₹43 (16/30). Criteo visit: never (source: reports/tables/cost_crossover.csv, `src/simulate.py:crossover`).

**Q53. What does "unstable" mean in the budget table?**
A strategy's budget is unstable if the 10th to 90th percentile range of its per-split chosen budgets exceeds 20 pp. Every uplift model on Hillstrom B is unstable (for example S-learner, median 76%, range 51 to 100%), so the planner shows the curve rather than one "optimal" number (source: reports/business_summary.md, `src/simulate.py:spread`).

**Q54. What is calibration here?**
Checking whether a predicted uplift of 5 pp really means 5 pp. For each of 30 seeds, test rows are cut into 10 deciles of predicted uplift and measured uplift is treated minus control visit rate per decile; an isotonic map is fitted on the 300 points. Slope 0.996, intercept +0.36 pp (source: reports/tables/uplift_calibration_summary.json, `api/calibration.py:build`).

**Q55. Is the model over- or under-confident?**
It slightly understates the average: mean predicted 4.20 pp vs measured 4.54 pp, so 0.34 pp too low. The spread between customers is about right (slope 1.00). Top decile: 8.70 pp predicted, 8.23 pp measured (source: reports/tables/uplift_calibration_summary.json).

**Q56. What is SHAP, and why a surrogate?**
SHAP splits a prediction into additive contributions from each feature. The S-learner's uplift is a difference of two predictions, which TreeExplainer cannot explain directly, so a LightGBM regressor is trained to imitate that uplift and SHAP explains the imitation. Fidelity on 8,539 test rows: R² 0.998 (source: reports/explain_summary.md section 1, `src/explain.py:fit_surrogate`).

**Q57. What drives uplift on Hillstrom B?**
`womens` by far: mean |SHAP| 2.52 pp, next is recency at 0.38 pp. Past womens buyers get +2.25 pp more predicted uplift than average, non-buyers -2.86 pp (source: reports/explain_summary.md section 1).

**Q58. Does the causal forest agree?**
Yes on the top feature: its own importance ranks `womens` first (0.534), then history and mens. Rank agreement with SHAP is Spearman ρ 0.60 over 8 features (source: reports/explain_summary.md section 2, `src/explain.py:cf_importance`).

**Q59. What is the segment uplift table, and why is it the causal evidence?**
It is computed straight from randomised data, no model: for each segment, treated visit rate minus control visit rate with a 95% CI, then Cochran's Q per variable with Holm across 7 variables. Because it uses the experiment directly, it is causal; SHAP only describes model associations (source: README.md section 6 item 7, `src/explain.py:segment_uplift`, `src/explain.py:heterogeneity_test`).

**Q60. How are personas assigned?**
Sleeping dog if uplift < 0. Otherwise high uplift = at least 5.11 pp (median among non-negative uplifts) and high base = baseline at least 10.7% (median). Shares on the seed-42 test set: Persuadable 21.8%, Persuadable (high base) 28.0%, Sure thing 21.6%, Lost cause 28.2%, Sleeping dog 0.4% (source: reports/tables/persona_thresholds.json, `src/explain.py:persona_thresholds`).

**Q61. Why did the persona rules change in Phase 8?**
The new median 2x2 rule guarantees balanced classes (acceptance check: no class above 45% unless forced; largest is 28.2%). The old (v1) rule is not kept in the repo; from the session transcript it was applied in order, first match wins, and put 58% of customers in Lost cause, see [Chapter 14](14_mistakes_and_fixes.md), mistake M06 (source: README.md section 7 check 4).

---

## Hard

**Q62. Naive's Qini on Hillstrom B seed 42 is negative (-0.0082). How can a working classifier be worse than random?**
Qini measures *uplift* ranking, not visit prediction. Naive puts high-baseline visitors first, and on Hillstrom B many of those are people the Womens e-mail barely changes (for example past non-womens buyers, +1.1 pp). So its top slice has *less* uplift than a random slice (source: reports/phase5_summary.md section 4, reports/explain_summary.md section 4).

**Q63. Holm is applied within each pair. Across A and B you ran 10 confirmatory tests. Does the result survive that?**
Yes. Multiplying each Hillstrom B raw p by 10 (Bonferroni over all 10) gives S-learner 0.000277 x 10 = 0.0028, and the worst Hillstrom B model 0.0026 x 10 = 0.026, all below 0.05 (computed from reports/tables/vs_naive_30seed.csv). The registered family is still within-pair; this is only a robustness check.

**Q64. The "best model" in each row is picked by mean test Qini. Isn't that selection on test?**
Yes, and the README says the labels are descriptive. The confirmatory claim does not depend on picking: all 5 models are tested and Holm-corrected together. For profit, the model and budget are chosen on validation (source: README.md section 6 item 3, reports/phase5_summary.md "How to read this").

**Q65. Validation rows were also used for tuning and early stopping. Doesn't that bias the budget choice?**
It makes the validation curves slightly optimistic, so the chosen budget may be a little off. It does not bias the reported *test* profits, because the test rows were never used for any choice (source: README.md section 6 item 3).

**Q66. Why does the transformed outcome work for Criteo's 85/15 split?**
z = y/p for treated rows and -y/(1 - p) for control rows. Its expected value given x is E[y | t=1, x] - E[y | t=0, x], the uplift, for any p. Dividing by p and 1 - p reweights the arms. The standard 50/50 version assumes p = 0.5 and is biased otherwise, so it runs only on Hillstrom (source: `src/models.py:transformed_outcome`, `src/config.py:models_for`, `tests/test_phase5.py:test_transformed_outcome_mean_is_ate_with_unequal_split`).

**Q67. The causal forest can learn a propensity model. Why use a constant?**
Treatment is randomised, so the true propensity is a constant by design; a learned one can only add noise. The tuning confirms it: LGBM propensity minus constant, validation Qini, averages between -0.0006 and +0.0031 across datasets (source: reports/phase5_summary.md section 5).

**Q68. Can the S-learner predict exactly zero uplift?**
Yes. If the trees never split on `treatment` for a customer, f(x,1) = f(x,0) and uplift is 0. That happens for 11% of seed-42 test customers on Hillstrom B / spend and 0% elsewhere; those ties are why the tie fix matters (source: reports/phase5_summary.md section 5).

**Q69. How was the Criteo forest size chosen?**
A scaling ladder: 200,000 rows (21 s, 2.0 GB) doubling up to the full train split of 2,517,180 rows (238 s, 4.9 GB, validation Qini 0.0945), with stop rules of 2 hours or 10 GB. It never hit a cap, so the full train split was used (source: reports/tables/cf_scaling.csv, `src/cf_scaling.py:ladder_rungs`).

**Q70. Your planned main method, the causal forest, did not win. What does that tell you?**
On Hillstrom B it is as good as the others (ΔQini +0.0422, significant); it is just not better than simpler meta-learners, and on Criteo conversion it is noise. Simple methods are enough when the signal is driven by one strong feature (`womens`). So it was reframed as a comparator, not hidden (source: README.md section 5, PLAN.md section 1).

**Q71. The S-learner's gain fell from +0.0658 at 5 seeds to +0.0490 at 30. Doesn't that show the effect is fragile?**
It shows the first 5 splits were on the lucky side, which is normal regression to the mean and part of why 5 seeds were marginal. The 30-seed estimate is the more honest one and is still clearly above zero, CI [+0.0248, +0.0733] (source: reports/tables/vs_naive.csv, reports/tables/vs_naive_30seed.csv).

**Q72. Bootstrap Qini bands and the corrected CI: which one is the evidence?**
The corrected CI over 30 splits. The bootstrap bands (200 resamples) show sampling noise on *one* test set (seed 42) and are never used for a verdict. Profit bands are 10th to 90th percentiles over overlapping splits, also not CIs (source: reports/phase5_summary.md "How to read this", README.md section 6 item 6).

**Q73. Holm is valid under any dependence. So why call it conservative here?**
Holm guarantees error control even in the worst case, so when the tests are strongly positively correlated, as here (the five models rank customers similarly), it corrects more than needed. That is why 5-seed "marginal" means "consistent direction, not proven after correction", not "no effect" (source: reports/phase5_summary.md "How to read this").

**Q74. The calibration map was learned on the same test rows that produced your evidence tables. Is that a problem?**
It is a disclosed limitation. The map is used only to value the product's KPIs, not for any verdict, and the README says so. Also, the map was learned on single-seed scores but applied to the 30-model mean, which is smoother (source: README.md section 2c "Read these numbers carefully", reports/tables/uplift_calibration_summary.json note).

**Q75. Why does the planner rank by raw score but value by calibrated score?**
The isotonic map is non-decreasing, so it never reverses the order, but it flattens many customers to the same value. On the 8,539 reference rows, calibrated uplift has p50 = p75 = 7.30 pp, a big tie. Ranking by raw keeps a strict order; valuing with calibrated keeps the money realistic (source: `GET /meta` uplift_pp_percentiles from `api/engine.py:Engine.meta`; `api/planning.py:compute_plan` docstring).

**Q76. Why does the product label sleeping dogs on the calibrated scale?**
The bottom decile of predicted uplift (0.08 pp) actually measures +1.21 pp, so customers with slightly negative raw predictions are not really harmed by the e-mail. Calling them "sleeping dogs" on the raw scale would mislead (source: reports/tables/uplift_calibration_summary.json, `api/scoring.py:Ensemble.label`).

**Q77. How do you know there is no leakage?**
The split happens before encoding, and the encoder is fitted on train rows only. Tuning, early stopping and budget choice use validation only. Treatment, segment, outcomes and exposure are blocked as features, and each saved model stores a fingerprint of its split, so a stale model is never reused on a new split (source: README.md section 4, `src/features.py:FeatureEncoder`, `src/split.py:split_fingerprint`, `src/train.py:load_current_artifact`).

**Q78. How do checkpoints and resume work?**
Every tuning candidate is saved with an atomic write, so a crash cannot leave a half-written file. Finished models are skipped on rerun because their fingerprint matches. The Criteo forest runs in a watched child process killed at 10 GB or 2 hours, and a disk guard aborts below 3 GB free (source: README.md section 2, `src/utils.py:save_checkpoint`, `src/utils.py:run_with_limits`, `src/utils.py:check_disk`).

**Q79. How do you know your own metrics are correct?**
They are cross-checked against scikit-uplift to 1e-9 on untied scores, and there are tests for perfect and random curves, the tie rule and the profit formula. `pytest --collect-only` finds 92 tests (source: README.md section 4, `tests/test_metrics.py:test_matches_sklift`, `tests/test_metrics.py:test_perfect_and_random`).

**Q80. How do you know the README numbers are not hand-typed?**
Section 5 sits between AUTO markers and is written by `python -m src.report` from the tables; a test regenerates it and checks it is unchanged (source: README.md section 7 check 5, `src/report.py:write_readme`, `tests/test_phase8.py:test_readme_block_is_generated_and_reproducible`).

---

## Hard: the product

**Q81. Why build a separate product UI instead of extending Streamlit?**
Streamlit is the evidence and statistics app (examiner route /story); it is good for tables and charts but not for a polished, fast marketer tool. The product (FastAPI + Next.js) serves the use case: upload customers, pick a budget, download a list. Both use one scoring module, so they agree (source: README.md section 2c).

**Q82. How does the product score a customer?**
Raw uplift = mean of the 30 pre-registered Hillstrom B S-learners, spread = their standard deviation; calibrated uplift = raw through the isotonic map; baseline = mean P(visit | no e-mail); persona from calibrated uplift; reasons = SHAP of the seed-42 surrogate (source: README.md section 2c "Model scope", `api/scoring.py:Ensemble`).

**Q83. How do you know Streamlit and the API give the same answer?**
Both import `api/scoring.py`, and tests check that the same customer gets the same label and calibrated uplift in both (source: `tests/test_app.py:test_streamlit_and_api_share_one_scorer`, `tests/test_app.py:test_same_customer_same_label_in_streamlit_and_api`).

**Q84. The slider maths run in the browser. How do you know they match Python?**
`web/lib/plan.ts` is a port of `api/planning.py:compute_plan`. Python writes 15 fixture cases to `web/tests/fixtures/plan_cases.json` and vitest checks the TypeScript result equals them to 1e-9 (source: README.md section 2b, `api/export.py:write_fixtures`, `web/lib/plan.ts:planFromPrepared`).

**Q85. The first product version showed "uplift beats naive by ₹X". Why was that removed?**
It valued naive's ranking with the uplift model's own estimates, which is circular: the uplift model always wins by its own measure. It was replaced by a "Measured on the held-out experiment" card that reads real test profits from `reports/tables/cost_curve_by_seed.csv` (source: `api/planning.py` module docstring, `tests/test_api.py:test_plan_kpis_use_calibrated_uplift`).

**Q86. Does the product work offline, and how fast is it?**
Yes: the font is self-hosted at build time and Swagger UI is served locally; an e2e test fails on any non-localhost request. For 50,000 customers: 5,554 ms upload to response, 5,846,748 bytes, slider step median 22.3 ms (source: README.md section 2c "Offline", reports/product_perf.json).

**Q87. How can someone run the product without retraining for 3 hours?**
`scripts/package_models.sh` bundles exactly what the API reads into `dist/uplift-models-v1.tar.gz` (134 files including a sha256 manifest, 6,179,392 bytes); `scripts/fetch_models.sh` verifies the checksum and extracts it. The GitHub release that would host it has not been created yet (source: README.md section 2d, `tar -tzf` count on the archive).

---

## Hostile

**Q88. Did an AI write this project?**
Honest answer: it was built with heavy AI assistance (Claude Code), and I do not hide that. What I can show is that I understand and can defend each choice: why uplift, why visit, why the corrected test, why pre-registration. The evidence does not rest on trust in me or the AI: it rests on tests, a hashed pre-registration and numbers generated from tables (source: logs/preregistration.sha256, `tests/`, `src/report.py:readme_block`).

**Q89. Then what did *you* decide?**
The planning-stage decisions were mine: marketing topic approved by faculty, uplift instead of click prediction with the click model kept as baseline, Criteo plus Hillstrom, the four method families, visit for comparison and money outcomes for pricing, raising Criteo to 30%, and the M4 with checkpoints after switching from the Victus. Later reversals (₹0.2 cost, validation budgets) I can explain one by one; see [Chapter 13](13_decision_log.md).

**Q90. How do I know these numbers aren't invented?**
Every number in README section 5 is written by code from `reports/tables/*.csv`, and a test checks the regeneration is identical. The tables come from saved predictions; runtimes and memory come from `logs/runs.csv` (2.9 h compute, 6.7 GB peak). You can rerun `python -m src.report` and diff (source: README.md sections 2 and 7).

**Q91. Why should anyone trust your rupee numbers?**
They should not be read as a forecast. They are a stated-assumption model: ₹85 per dollar, ₹548 per visit, ₹5 per e-mail, on US data. What *is* trustworthy is the comparison: at the same assumptions, which plan earns more on held-out test rows, and the cost band where that flips (₹10 to ₹45 on Hillstrom B). An Indian retailer would plug in its own costs and run its own test (source: README.md section 6 item 5, reports/tables/cost_crossover.csv).

**Q92. You found a win on one of three datasets. Isn't that cherry-picking?**
All three are reported in the same table, losses included: Hillstrom A is noise, Criteo conversion has a model significantly *worse* than naive. The pre-registration committed to reporting the 30-seed result whatever it was, including models that became worse. The consistent conclusion is "uplift helps where the effect varies", not "uplift always wins" (source: reports/preregistration.md "Commitment", README.md section 6 item 8).

**Q93. There is only one git commit. How is that version control?**
True: one commit, f4598c1 on 2026-11-01, and the product code (`api/`, `web/`, `scripts/`) is still uncommitted. That is a weakness in process. The pre-registration's integrity does not rely on git: its sha256 and the frozen code hashes are recorded in the file and in logs/preregistration.sha256 (source: `git log`, `git status`, reports/preregistration.md).

**Q94. README section 9 says the app was "not checked by eye in a browser". So you never looked at it?**
That flag was written for the Streamlit app at Phase 8. Since then automated browser QA loads every route in headless Chromium and saves 15 screenshots with 0 failures, and the product has 13 Playwright tests plus screenshots. Automated checks are not the same as a human review, so I keep the flag honest (source: logs/browser_qa.out, reports/screenshots/, web/tests/e2e/).

**Q95. Your demo customers come from the test set. Didn't the models see them?**
The demo customers come from the seed-42 test split. The seed-42 model never trained on them, but most of the other 29 models did, and the UI says so. The demo shows how the tool works; the evidence is the 30-seed table, not the demo (source: README.md section 2c "Read these numbers carefully").

**Q96. The effect is 4.5 pp on visits from a 2008 US retailer. Why should a business care?**
On its own it would not prove anything for today's market. The method is the point: randomised test, uplift ranking, held-out evaluation, cost crossover. The finding that uplift pays only in a cost band, and loses where effects do not vary, is general advice. Transfer to India is not tested (source: README.md section 6 items 5 and 8).

**Q97. Is this deployed in production?**
No. It runs locally (`scripts/dev.sh`, ports 3000, 8000, 8501); the GitHub repo is private and the model release does not exist yet. "Production-ready" would also need auth, monitoring and a live experiment, none of which exist (source: README.md sections 2c and 2d).

**Q98. If I give you a new dataset tomorrow, can your model score it?**
Only if it has the Hillstrom features; the product's scope is Hillstrom B, outcome visit, and Criteo is excluded because its features are anonymised. For a new business you would need to run a randomised campaign first and retrain (source: README.md section 2c "Model scope").

---

## In 3 sentences

The viva comes down to one finding with a reason: uplift models beat the naive response model on Hillstrom B / visit (S-learner ΔQini +0.0490, 30/30 splits, Holm p 0.00139) because the e-mail's effect truly varies by past womens buying, while on Hillstrom A and Criteo they do not, because the effect is flat or naive already ranks the same people. The statistics are defensible because the splits use a corrected t-test, Holm across models, and a pre-registered, disclosed 30-seed extension, and the money claims are defensible because budgets are chosen on validation and every rupee value is a stated assumption. When challenged on AI assistance or trust, point to things that do not depend on trust: the tests, the hashed pre-registration and the generated README.

## Viva traps

1. **"So uplift is better than response modelling?"** Not in general. It was better on one of three experiments, where the effect varies (Hillstrom B). On Hillstrom A it is noise and on Criteo conversion naive is best. Say "it helps where effects vary and naive's ranking misses them".
2. **"At ₹5 per e-mail, how much more money does uplift make?"** None: at ₹5 e-mailing everyone wins on both Hillstrom experiments. Uplift wins between ₹10 and ₹45 per e-mail on Hillstrom B (source: README.md section 5).
3. **"What is the sleeping dog share?"** It depends on the scale. 0.4% on the seed-42 raw S-learner (persona_thresholds.json); in the product, which uses calibrated 30-model uplift, 5 of the 200 demo customers (computed via `POST /score` on `/sample?n=200`). Never quote 0.4% for the product.
4. **"Calibration says the model is off by 0.36 pp?"** No: 0.36 pp is the intercept of the fitted line. The average gap is mean measured minus mean predicted, 4.54 - 4.20 = 0.34 pp (source: reports/tables/uplift_calibration_summary.json).

## Self-test

1. Explain, with the real raw p-values, how Holm turns the 5-seed Hillstrom B S-learner p of 0.0104 into 0.0519, and why that made it "marginal".
2. Give two separate reasons, each with a number and a file, why uplift modelling does not beat naive on Criteo and on Hillstrom A.
3. An examiner says "your ₹50,369 is made up". Give a three-part answer: what is assumed, what is measured, and which file shows it.
