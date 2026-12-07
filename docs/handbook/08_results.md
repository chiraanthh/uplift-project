# 08. Results: every verdict, and what it lets you say

This chapter collects every verdict the project produced, explains what each tier means for the claim you can make, and ends with a strict list of what you can and cannot say in the viva. The statistics behind the words "significant", "marginal" and "noise" are in [Chapter 7](07_statistics.md). The Qini coefficient is explained in [Chapter 6](06_evaluation.md). Rupee results are in [Chapter 10](10_business.md).

All numbers below were copied by script from the CSV files named in each heading, then spot-checked by hand.

```mermaid
flowchart LR
    S5[5 seeds, 42-46<br/>all datasets<br/>vs_naive.csv] --> H5[Hillstrom B visit: 5 marginal better<br/>Criteo visit: S-learner marginal better<br/>Criteo conversion: T-learner significantly worse<br/>everything else: noise or marginal]
    H5 -->|pre-registered extension<br/>Hillstrom only| S30[30 seeds, 42-71<br/>vs_naive_30seed.csv]
    S30 --> B30[Hillstrom B visit: 5 of 5 significant better]
    S30 --> A30[Hillstrom A visit: 4 noise, 1 marginal worse]
    S30 --> X30[conversion and spend: all noise, exploratory]
```

---

## 1. How to read a verdict row

Every row compares one uplift model with the naive response model on one dataset/outcome, over k seeds (source: `src/evaluate.py:vs_naive_table`).

| column | meaning |
|---|---|
| mean Qini | the model's Qini coefficient averaged over the k test sets |
| wins | number of seeds where the model's Qini beat naive's on the same test set |
| mean ΔQini [95% CI] | mean of (model Qini minus naive Qini), with the Nadeau-Bengio corrected CI |
| p raw | two-sided p of the corrected resampled t-test |
| p Holm | p adjusted across the uplift models of this dataset/outcome (random is not in the family) |
| tier | significant / marginal / noise / baseline, from `src/evaluate.py:verdict` and `src/evaluate.py:tier` |

Random is a seeded random score run through the same metrics. Its row shows the noise floor. It is labelled "baseline" when its CI excludes 0 (it is outside the Holm family, so it never earns "significant").

---

## 2. The 5-seed verdicts, every dataset (reports/tables/vs_naive.csv)

Seeds 42 to 46. This is the only evaluation Criteo has. For Hillstrom it is kept as history, superseded by section 3.

**Hillstrom A / visit** (naive mean Qini 0.0168, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0088 | 2/5 | -0.0081 [-0.0424, +0.0263] | 0.5499 | 1.0000 | noise |
| S-learner | 0.0062 | 1/5 | -0.0106 [-0.0373, +0.0161] | 0.3321 | 1.0000 | noise |
| CT (transformed outcome) | -0.0027 | 0/5 | -0.0196 [-0.0477, +0.0085] | 0.1254 | 0.6271 | noise |
| CT (standard 50/50) | 0.0021 | 1/5 | -0.0147 [-0.0620, +0.0326] | 0.4359 | 1.0000 | noise |
| Causal forest | 0.0031 | 1/5 | -0.0137 [-0.0526, +0.0251] | 0.3821 | 1.0000 | noise |
| Random | 0.0095 | 1/5 | -0.0073 [-0.0481, +0.0335] | 0.6445 | n/a | noise |

**Hillstrom A / conversion** (naive mean Qini 0.0552, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0381 | 1/5 | -0.0170 [-0.1346, +0.1006] | 0.7084 | 1.0000 | noise |
| S-learner | 0.0639 | 3/5 | +0.0088 [-0.1036, +0.1211] | 0.8393 | 1.0000 | noise |
| CT (transformed outcome) | 0.0165 | 2/5 | -0.0387 [-0.1526, +0.0752] | 0.3992 | 1.0000 | noise |
| CT (standard 50/50) | 0.0227 | 1/5 | -0.0325 [-0.2300, +0.1651] | 0.6719 | 1.0000 | noise |
| Causal forest | 0.0481 | 2/5 | -0.0071 [-0.1652, +0.1509] | 0.9066 | 1.0000 | noise |
| Random | 0.0203 | 1/5 | -0.0349 [-0.2386, +0.1689] | 0.6593 | n/a | noise |

**Hillstrom A / spend** (naive mean Qini 0.0506, Holm family of 3)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | -0.0450 | 0/5 | -0.0956 [-0.1801, -0.0110] | 0.0349 | 0.1046 | marginal |
| S-learner | 0.0029 | 1/5 | -0.0477 [-0.2663, +0.1710] | 0.5776 | 0.9711 | noise |
| Causal forest | 0.0079 | 1/5 | -0.0427 [-0.1970, +0.1116] | 0.4856 | 0.9711 | noise |
| Random | -0.0113 | 0/5 | -0.0619 [-0.1574, +0.0336] | 0.1465 | n/a | noise |

**Hillstrom B / visit** (naive mean Qini 0.0137, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0705 | 5/5 | +0.0568 [+0.0192, +0.0944] | 0.0138 | 0.0542 | marginal |
| S-learner | 0.0795 | 5/5 | +0.0658 [+0.0257, +0.1060] | 0.0104 | 0.0519 | marginal |
| CT (transformed outcome) | 0.0702 | 5/5 | +0.0566 [+0.0124, +0.1007] | 0.0237 | 0.0542 | marginal |
| CT (standard 50/50) | 0.0674 | 5/5 | +0.0537 [+0.0183, +0.0891] | 0.0135 | 0.0542 | marginal |
| Causal forest | 0.0703 | 5/5 | +0.0566 [+0.0118, +0.1014] | 0.0247 | 0.0542 | marginal |
| Random | -0.0070 | 0/5 | -0.0207 [-0.0412, -0.0001] | 0.0491 | n/a | baseline |

**Hillstrom B / conversion** (naive mean Qini 0.0167, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0726 | 4/5 | +0.0559 [-0.1722, +0.2840] | 0.5335 | 1.0000 | noise |
| S-learner | 0.0541 | 4/5 | +0.0375 [-0.1724, +0.2473] | 0.6460 | 1.0000 | noise |
| CT (transformed outcome) | 0.0584 | 3/5 | +0.0417 [-0.2695, +0.3529] | 0.7285 | 1.0000 | noise |
| CT (standard 50/50) | -0.0582 | 1/5 | -0.0748 [-0.2569, +0.1072] | 0.3174 | 1.0000 | noise |
| Causal forest | 0.1198 | 4/5 | +0.1031 [-0.0701, +0.2763] | 0.1738 | 0.8689 | noise |
| Random | 0.0013 | 2/5 | -0.0154 [-0.2776, +0.2469] | 0.8786 | n/a | noise |

**Hillstrom B / spend** (naive mean Qini 0.0682, Holm family of 3)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.1616 | 4/5 | +0.0934 [-0.0999, +0.2867] | 0.2507 | 0.7520 | noise |
| S-learner | 0.0879 | 2/5 | +0.0197 [-0.1930, +0.2324] | 0.8098 | 1.0000 | noise |
| Causal forest | 0.0937 | 2/5 | +0.0256 [-0.2064, +0.2576] | 0.7748 | 1.0000 | noise |
| Random | 0.0279 | 2/5 | -0.0403 [-0.2937, +0.2131] | 0.6817 | n/a | noise |

**Criteo / visit** (naive mean Qini 0.0821, Holm family of 4)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0821 | 2/5 | -0.00002 [-0.0091, +0.0090] | 0.9944 | 1.0000 | noise |
| S-learner | 0.0880 | 5/5 | +0.0059 [+0.0014, +0.0104] | 0.0214 | 0.0854 | marginal |
| CT (transformed outcome) | 0.0819 | 2/5 | -0.0002 [-0.0056, +0.0052] | 0.9115 | 1.0000 | noise |
| Causal forest | 0.0868 | 3/5 | +0.0047 [-0.0093, +0.0187] | 0.4052 | 1.0000 | noise |
| Random | 0.0011 | 0/5 | -0.0810 [-0.0913, -0.0708] | 2.56e-05 | n/a | baseline |

**Criteo / conversion** (naive mean Qini 0.1950, Holm family of 4)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.1453 | 0/5 | -0.0498 [-0.0689, -0.0306] | 0.0020 | 0.0079 | significant |
| S-learner | 0.1926 | 2/5 | -0.0025 [-0.0147, +0.0097] | 0.6034 | 0.6034 | noise |
| CT (transformed outcome) | 0.1484 | 0/5 | -0.0467 [-0.0880, -0.0054] | 0.0349 | 0.1047 | marginal |
| Causal forest | 0.1822 | 0/5 | -0.0128 [-0.0316, +0.0060] | 0.1321 | 0.2641 | noise |
| Random | 0.0158 | 0/5 | -0.1792 [-0.2292, -0.1293] | 5.71e-04 | n/a | baseline |

**5-seed tally.** Of 34 model-vs-naive comparisons (random excluded): 1 significant (worse), 6 marginal better, 2 marginal worse, 9 noise with a positive mean, 16 noise with a negative mean. Before Holm, 9 of 34 had a CI excluding 0 (counted from reports/tables/vs_naive.csv; the same tally is printed in README section 5 and reports/phase5_summary.md section 2).

Mean Qini ± standard deviation over the 5 seeds, every model (source: reports/tables/master_results.csv; "not run" means the model does not apply, see `src/config.py:models_for`):

| model | Hillstrom A visit | Hillstrom A conversion | Hillstrom A spend | Hillstrom B visit | Hillstrom B conversion | Hillstrom B spend | Criteo visit | Criteo conversion |
|---|---|---|---|---|---|---|---|---|
| Random | 0.0095 ± 0.0212 | 0.0203 ± 0.0431 | -0.0113 ± 0.0837 | -0.0070 ± 0.0167 | 0.0013 ± 0.0490 | 0.0279 ± 0.0451 | 0.0011 ± 0.0058 | 0.0158 ± 0.0098 |
| Naive | 0.0168 ± 0.0100 | 0.0552 ± 0.0834 | 0.0506 ± 0.0661 | 0.0137 ± 0.0133 | 0.0167 ± 0.1159 | 0.0682 ± 0.0840 | 0.0821 ± 0.0022 | 0.1950 ± 0.0192 |
| T-learner | 0.0088 ± 0.0116 | 0.0381 ± 0.0333 | -0.0450 ± 0.0807 | 0.0705 ± 0.0133 | 0.0726 ± 0.0869 | 0.1616 ± 0.0976 | 0.0821 ± 0.0039 | 0.1453 ± 0.0147 |
| S-learner | 0.0062 ± 0.0135 | 0.0639 ± 0.0550 | 0.0029 ± 0.0732 | 0.0795 ± 0.0163 | 0.0541 ± 0.0758 | 0.0879 ± 0.0695 | 0.0880 ± 0.0032 | 0.1926 ± 0.0215 |
| CT (transformed outcome) | -0.0027 ± 0.0074 | 0.0165 ± 0.0486 | not run | 0.0702 ± 0.0155 | 0.0584 ± 0.0836 | not run | 0.0819 ± 0.0016 | 0.1484 ± 0.0264 |
| CT (standard 50/50) | 0.0021 ± 0.0186 | 0.0227 ± 0.0384 | not run | 0.0674 ± 0.0119 | -0.0582 ± 0.0589 | not run | not run | not run |
| Causal forest | 0.0031 ± 0.0112 | 0.0481 ± 0.0389 | 0.0079 ± 0.0786 | 0.0703 ± 0.0140 | 0.1198 ± 0.1068 | 0.0937 ± 0.0937 | 0.0868 ± 0.0060 | 0.1822 ± 0.0185 |

---

## 3. The pre-registered 30-seed verdicts, Hillstrom only (reports/tables/vs_naive_30seed.csv)

Seeds 42 to 71. Visit is confirmatory (pre-registered); conversion and spend are exploratory (source: reports/preregistration.md).

**Hillstrom A / visit** (naive mean Qini 0.0277, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0077 | 5/30 | -0.0201 [-0.0431, +0.0030] | 0.0861 | 0.2035 | noise |
| S-learner | 0.0151 | 5/30 | -0.0127 [-0.0294, +0.0041] | 0.1322 | 0.2035 | noise |
| CT (transformed outcome) | 0.0049 | 3/30 | -0.0229 [-0.0461, +0.0004] | 0.0537 | 0.2035 | noise |
| CT (standard 50/50) | -0.0020 | 3/30 | -0.0297 [-0.0574, -0.0019] | 0.0370 | 0.1849 | marginal |
| Causal forest | 0.0090 | 2/30 | -0.0187 [-0.0376, +0.0001] | 0.0509 | 0.2035 | noise |
| Random | 0.0024 | 2/30 | -0.0253 [-0.0528, +0.0021] | 0.0692 | n/a | noise |

**Hillstrom A / conversion** (naive mean Qini 0.0442, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0117 | 6/30 | -0.0326 [-0.0950, +0.0299] | 0.2948 | 1.0000 | noise |
| S-learner | 0.0353 | 15/30 | -0.0090 [-0.0817, +0.0638] | 0.8030 | 1.0000 | noise |
| CT (transformed outcome) | 0.0107 | 10/30 | -0.0335 [-0.1147, +0.0476] | 0.4045 | 1.0000 | noise |
| CT (standard 50/50) | 0.0070 | 10/30 | -0.0372 [-0.1420, +0.0676] | 0.4734 | 1.0000 | noise |
| Causal forest | 0.0151 | 10/30 | -0.0292 [-0.1223, +0.0640] | 0.5272 | 1.0000 | noise |
| Random | -0.0052 | 9/30 | -0.0494 [-0.1654, +0.0666] | 0.3907 | n/a | noise |

**Hillstrom A / spend** (naive mean Qini 0.0566, Holm family of 3)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0022 | 7/30 | -0.0544 [-0.1870, +0.0781] | 0.4078 | 1.0000 | noise |
| S-learner | 0.0245 | 9/30 | -0.0322 [-0.1467, +0.0824] | 0.5702 | 1.0000 | noise |
| Causal forest | 0.0366 | 12/30 | -0.0200 [-0.1313, +0.0912] | 0.7152 | 1.0000 | noise |
| Random | -0.0240 | 8/30 | -0.0806 [-0.2295, +0.0683] | 0.2774 | n/a | noise |

**Hillstrom B / visit** (naive mean Qini 0.0171, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0606 | 30/30 | +0.0436 [+0.0201, +0.0671] | 7.02e-04 | 0.0028 | significant |
| S-learner | 0.0661 | 30/30 | +0.0490 [+0.0248, +0.0733] | 2.77e-04 | 0.0014 | significant |
| CT (transformed outcome) | 0.0607 | 30/30 | +0.0436 [+0.0184, +0.0688] | 0.0014 | 0.0033 | significant |
| CT (standard 50/50) | 0.0575 | 29/30 | +0.0405 [+0.0153, +0.0656] | 0.0026 | 0.0033 | significant |
| Causal forest | 0.0593 | 29/30 | +0.0422 [+0.0184, +0.0661] | 0.0011 | 0.0033 | significant |
| Random | -0.0001 | 6/30 | -0.0171 [-0.0437, +0.0094] | 0.1971 | n/a | noise |

**Hillstrom B / conversion** (naive mean Qini 0.0065, Holm family of 5)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0578 | 23/30 | +0.0512 [-0.0637, +0.1662] | 0.3693 | 1.0000 | noise |
| S-learner | 0.0509 | 23/30 | +0.0444 [-0.0837, +0.1725] | 0.4842 | 1.0000 | noise |
| CT (transformed outcome) | 0.0390 | 19/30 | +0.0324 [-0.1267, +0.1916] | 0.6799 | 1.0000 | noise |
| CT (standard 50/50) | -0.0268 | 11/30 | -0.0333 [-0.1617, +0.0950] | 0.5993 | 1.0000 | noise |
| Causal forest | 0.0850 | 25/30 | +0.0785 [-0.0540, +0.2110] | 0.2356 | 1.0000 | noise |
| Random | 0.0057 | 14/30 | -0.0008 [-0.1242, +0.1226] | 0.9891 | n/a | noise |

**Hillstrom B / spend** (naive mean Qini 0.0146, Holm family of 3)

| model | mean Qini | wins | mean ΔQini [95% CI] | p raw | p Holm | tier |
|---|---|---|---|---|---|---|
| T-learner | 0.0602 | 16/30 | +0.0456 [-0.1077, +0.1990] | 0.5476 | 1.0000 | noise |
| S-learner | 0.0237 | 13/30 | +0.0091 [-0.1513, +0.1696] | 0.9083 | 1.0000 | noise |
| Causal forest | 0.0827 | 20/30 | +0.0681 [-0.1026, +0.2387] | 0.4214 | 1.0000 | noise |
| Random | -0.0077 | 13/30 | -0.0223 [-0.1960, +0.1514] | 0.7947 | n/a | noise |

**30-seed tally.** Hillstrom B / visit: 5 significant better. Hillstrom A / visit: 1 marginal worse (standard CT), 4 noise (all with negative means). All 16 exploratory conversion/spend comparisons: noise (counted from reports/tables/vs_naive_30seed.csv; README section 5 gives the same summary).

Mean Qini ± standard deviation over the 30 seeds (source: reports/tables/master_results_30seed.csv):

| model | Hillstrom A visit | Hillstrom A conversion | Hillstrom A spend | Hillstrom B visit | Hillstrom B conversion | Hillstrom B spend |
|---|---|---|---|---|---|---|
| Random | 0.0024 ± 0.0169 | -0.0052 ± 0.0496 | -0.0240 ± 0.0769 | -0.0001 ± 0.0173 | 0.0057 ± 0.0753 | -0.0077 ± 0.1077 |
| Naive | 0.0277 ± 0.0143 | 0.0442 ± 0.0639 | 0.0566 ± 0.0709 | 0.0171 ± 0.0153 | 0.0065 ± 0.0720 | 0.0146 ± 0.0913 |
| T-learner | 0.0077 ± 0.0128 | 0.0117 ± 0.0508 | 0.0022 ± 0.0927 | 0.0606 ± 0.0133 | 0.0578 ± 0.0760 | 0.0602 ± 0.1033 |
| S-learner | 0.0151 ± 0.0121 | 0.0353 ± 0.0657 | 0.0245 ± 0.0813 | 0.0661 ± 0.0169 | 0.0509 ± 0.0766 | 0.0237 ± 0.0936 |
| CT (transformed outcome) | 0.0049 ± 0.0176 | 0.0107 ± 0.0696 | not run | 0.0607 ± 0.0154 | 0.0390 ± 0.0918 | not run |
| CT (standard 50/50) | -0.0020 ± 0.0175 | 0.0070 ± 0.0575 | not run | 0.0575 ± 0.0169 | -0.0268 ± 0.0818 | not run |
| Causal forest | 0.0090 ± 0.0115 | 0.0151 ± 0.0594 | 0.0366 ± 0.0745 | 0.0593 ± 0.0146 | 0.0850 ± 0.0900 | 0.0827 ± 0.1092 |

---

## 4. What is significant, marginal and noise, in one table

| dataset / outcome | seeds | significant | marginal | noise | headline |
|---|---|---|---|---|---|
| Hillstrom B / visit | 30 (confirmatory) | 5 better | 0 | 0 | uplift beats naive, every method |
| Hillstrom A / visit | 30 (confirmatory) | 0 | 1 worse | 4 | uplift does not beat naive; naive has the best mean Qini |
| Hillstrom A or B / conversion, spend | 30 (exploratory) | 0 | 0 | 16 | too few buyers to say anything |
| Criteo / visit | 5 | 0 | 1 better (S-learner) | 3 | small, consistent S-learner edge, not proven |
| Criteo / conversion | 5 | 1 worse (T-learner) | 1 worse (CT) | 2 | naive is best; two uplift models are worse |
| Hillstrom B / visit | 5 (history) | 0 | 5 better | 0 | same direction as 30 seeds, not proven at 5 |

---

## 5. Hillstrom A: a uniform effect, so nothing for an uplift model to find

**The effect exists.** The Mens e-mail lifts visits from 10.62% to 18.28%, an average treatment effect (ATE) of +7.66 pp [+7.00, +8.32] (source: reports/tables/hillstrom_a_ate.csv). So the campaign works on average.

**But it is about the same for everyone we can see.** The model-free segment test (Cochran's Q per variable, Holm across 7 variables, [Chapter 9](09_explanations.md)) finds no variable whose uplift differs after Holm, for visit or for conversion (source: reports/tables/segment_heterogeneity.csv). The smallest raw p for visit is womens (0.0477), which becomes 0.334 after Holm. Every visit segment's uplift sits between +6.1 pp and +9.9 pp (source: reports/tables/segment_uplift.csv).

**Why that sinks uplift models.** An uplift model's job is to *rank* customers by how much the e-mail changes them. If the change is roughly the same for everyone, there is no true ranking to learn. Whatever ranking the model produces is mostly fitted noise, and its Qini drifts around zero. That is exactly what we see: the uplift models' 30-seed mean Qini is between -0.0020 and 0.0151, while naive gets 0.0277 (source: reports/tables/master_results_30seed.csv).

**Why naive does slightly better here (hypothesis, not tested).** Segments with a higher visit rate show slightly larger absolute uplift in the raw table, for example recency 1-3 months +8.5 pp against 10-12 months +7.0 pp (source: reports/tables/segment_uplift.csv), although Cochran's Q says the differences are not significant. If uplift creeps up with baseline propensity, a model that ranks by visit probability (naive) would pick up a little of it for free. This would explain a small positive naive Qini, but the project does not test it directly.

**The one marginal result is a loss.** Standard 50/50 class transformation is worse than naive before Holm (-0.0297 [-0.0574, -0.0019], raw p 0.037) but not after (Holm p 0.185). The pre-registration committed to reporting such a result, and it is reported (source: reports/preregistration.md, "Commitment").

**Business consequence.** At ₹5 per e-mail, contacting everyone is the best plan on Hillstrom A (source: README section 5, business simulation; details in [Chapter 10](10_business.md)).

---

## 6. Hillstrom B: all five uplift models significantly beat naive

**The effect, and where it lives.** The Womens e-mail lifts visits from 10.62% to 15.14%, ATE +4.52 pp [+3.89, +5.16] (source: reports/tables/hillstrom_b_ate.csv). Unlike A, the effect differs sharply by segment: +7.3 pp [+6.4, +8.2] for customers who bought women's merchandise last year against +1.1 pp [+0.2, +2.0] for those who did not (Cochran's Q 94.2, Holm p 2e-21; source: reports/tables/segment_uplift.csv and segment_heterogeneity.csv). A large, real difference in effect is exactly what an uplift model can learn and a response model cannot.

**The verdict.** With 30 seeds every uplift model is significantly better than naive after Holm:

| model | mean Qini | ΔQini [95% CI] | wins | p Holm |
|---|---|---|---|---|
| S-learner | 0.0661 | +0.0490 [+0.0248, +0.0733] | 30/30 | 0.0014 |
| CT (transformed outcome) | 0.0607 | +0.0436 [+0.0184, +0.0688] | 30/30 | 0.0033 |
| T-learner | 0.0606 | +0.0436 [+0.0201, +0.0671] | 30/30 | 0.0028 |
| Causal forest | 0.0593 | +0.0422 [+0.0184, +0.0661] | 29/30 | 0.0033 |
| CT (standard 50/50) | 0.0575 | +0.0405 [+0.0153, +0.0656] | 29/30 | 0.0033 |
| naive (for reference) | 0.0171 | | | |

(source: reports/tables/vs_naive_30seed.csv)

**How big is that?** The Qini coefficient is normalised so that 0 is random and 1 is a perfect oracle that knows every customer's response (see [Chapter 6](06_evaluation.md)). The S-learner reaches about 0.066 of that scale, naive about 0.017. In plain words: ranked by the S-learner, the top of the list collects clearly more incremental visits than when ranked by naive, on 30 of 30 splits. Do not translate 0.066 into "6.6% of customers": it is a ratio of areas.

**The 5-seed history.** At 5 seeds the same five models were all "marginal": 5 of 5 wins each, raw p 0.010 to 0.025, Holm p 0.052 to 0.054 (source: reports/tables/vs_naive.csv). The direction never changed; only the evidence grew. The 30-seed gap is smaller (S-learner 0.0490 against 0.0658), which is the regression to the mean discussed in [Chapter 7](07_statistics.md).

**Sanity check.** Random's 30-seed mean Qini is -0.0001, and its gap to naive is noise (source: reports/tables/vs_naive_30seed.csv). At 5 seeds random was "significantly worse than naive (uncorrected)" on this pair, a reminder that naive does carry a little signal.

**Business consequence, briefly.** Statistical significance of the ranking does not automatically mean profit. At ₹5 per e-mail, contacting everyone still wins on Hillstrom B. The best uplift plan beats both blanket send and naive only for contact costs from ₹10 to ₹45 per e-mail, peaking at ₹26 where it is ahead in 29 of 30 splits (source: README section 5, cost crossover). See [Chapter 10](10_business.md).

---

## 7. Criteo: visit marginal, conversion naive wins

**Setting.** Criteo is a 30% seeded sample, 4,195,302 rows, 85% treated (source: reports/tables/dataset_stats.json). The ATE on visit is +1.02 pp [+0.97, +1.07] and on conversion +0.113 pp (source: reports/tables/criteo_ate.csv). Only 5 seeds were run: the logged Criteo training time is about 116 minutes for 10 runs (5 seeds x 2 outcomes), roughly 23 minutes per seed (sum of the Criteo rows of the runtime table in reports/phase5_summary.md section 6, from logs/runs.csv). The pre-registration kept Criteo at 5 seeds (source: reports/preregistration.md).

**Visit.** The S-learner beats naive on 5 of 5 seeds, +0.0059 [+0.0014, +0.0104], raw p 0.021, Holm p 0.085 in a family of 4: **marginal**. The other three uplift models are noise. Read it as "a small, consistent edge in this sample, not proven".

**Conversion.** Naive has the highest mean Qini (0.1950). The S-learner is level with it (0.1926, noise). The T-learner is **significantly worse** (-0.0498, Holm p 0.0079), and transformed-outcome CT is marginally worse (Holm p 0.105) (source: reports/tables/vs_naive.csv). This is the one Holm-surviving result in the 5-seed table, and it is a loss for uplift modelling. It stays visible on purpose: "No cherry-picking: every model, seed and outcome is reported, wins and losses alike" (source: src/evaluate.py module docstring).

**Business consequence.** On the ₹0.05 to ₹2 grid of costs per impression, the best uplift plan never beats both blanket send and naive (this is for plans ranked by the visit models; at the default ₹0.2 naive's plan is ahead). For plans ranked by the conversion models, the cost-crossover table shows a single grid point, ₹0.35, where the best uplift plan is ahead of both (₹2,129 at ₹0.35, 4 of 5 splits) (source: README section 5). See [Chapter 10](10_business.md).

---

## 8. The mechanism: rank overlap between naive and uplift

**Intuition.** Two teachers rank the same class. If their rankings are nearly identical, it does not matter which one you follow. Uplift modelling can only beat naive if it ranks customers *differently* and the difference is correct.

**Definition.** For each dataset/outcome, on the seed-42 test set, `src/evaluate.py:overlap_rows` computes the Spearman rank correlation between the naive score and each uplift model's score, and the share of naive's top 10% (and top 30%) that the uplift model also puts in its top 10% (30%). The "best uplift model" is the one with the highest *5-seed* mean test Qini, so it is descriptive, not a validated choice.

Best uplift model per pair (source: reports/tables/overlap.csv, rows with `is_best_uplift_model = True`):

| dataset / outcome | best uplift model | Spearman ρ vs naive | top-10% overlap | 5-seed tier | 30-seed tier |
|---|---|---|---|---|---|
| Hillstrom A / visit | T-learner | 0.41 | 52% | noise | noise |
| Hillstrom A / conversion | S-learner | 0.50 | 49% | noise | noise |
| Hillstrom A / spend | Causal forest | 0.27 | 32% | noise | noise |
| Hillstrom B / visit | S-learner | 0.35 | 40% | marginal | significant |
| Hillstrom B / conversion | Causal forest | 0.17 | 46% | noise | noise |
| Hillstrom B / spend | T-learner | 0.08 | 40% | noise | noise |
| Criteo / visit | S-learner | 0.87 | 66% | marginal | not run |
| Criteo / conversion | S-learner | 0.81 | 91% | noise | not run |

**Reading it.**

- **Criteo: high overlap.** ρ = 0.87 (visit) and 0.81 (conversion). Naive and the best uplift model put largely the same people on top (91% of naive's top 10% on conversion). Naive "inherits" most of the uplift signal, so there is little left to gain, and on conversion the uplift models that rank differently (T-learner ρ 0.46, CT ρ 0.48) are the ones that lose.
- **Hillstrom B / visit: low-to-moderate overlap with a real gain.** ρ = 0.35, 40% top-10% overlap. The S-learner picks substantially different customers, and the 30 seeds show those different choices are better.
- **Hillstrom A / visit: moderate overlap, no gain.** The rankings differ, but since the true effect is uniform (section 5) the difference is noise.
- **Low overlap alone proves nothing.** Hillstrom B / spend has the lowest ρ (0.08) and is noise. Different is necessary, not sufficient.

Across the 8 pairs, the Spearman correlation between ρ and the best model's mean ΔQini is -0.45 (source: reports/phase5_summary.md section 3; re-computed from overlap.csv for this handbook, -0.452). That is 8 points with no test, so it is descriptive only, but its sign fits "the lower the overlap, the more uplift modelling can gain".

**Hypothesis for why Criteo overlaps so much (not tested).** If, in display advertising, the people most likely to visit anyway are also the ones whom an ad nudges most in absolute terms, then ranking by visit probability and ranking by uplift give similar lists. The project does not test this directly; it only measures the overlap.

**Note on the overlap table's columns.** The `verdict` and `tier` columns inside reports/tables/overlap.csv are the 5-seed verdicts, also for Hillstrom. The 30-seed tier column above comes from vs_naive_30seed.csv. reports/phase5_summary.md section 3 labels this correctly ("5-seed verdicts" plus a separate "30-seed tier" column); if you open overlap.csv directly, remember it says "marginal" for Hillstrom B / visit.

---

## 9. The causal forest reframing

**The plan.** At the planning stage the causal forest (EconML `CausalForestDML`) was meant to be the main method, with T-, S-learner and class transformation as simpler alternatives (planning decision by the author; PLAN.md section 1 "Locked decisions", row "Methods").

**What happened.** PLAN.md now reads "Causal forest = **advanced comparator** (reframed 2026-10-29: it never significantly beats naive)", and README calls the meta-learners the "Main result". The reasons, all visible in the tables:

| evidence | numbers | source |
|---|---|---|
| Never the significant winner at 5 seeds | best tier: marginal (Hillstrom B / visit); noise everywhere else | vs_naive.csv |
| Below the S-learner where it matters | Hillstrom B / visit 30-seed mean Qini 0.0593 against S-learner 0.0661 | master_results_30seed.csv |
| Below the S-learner on Criteo visit (5-seed mean) | 0.0868 against 0.0880 | master_results.csv |
| Much more expensive | Hillstrom B: 10.8 min total over 90 runs against 2.3 min for the S-learner; Criteo: 60.8 min and 6.69 GB peak against 18.2 min and 2.65 GB | reports/phase5_summary.md section 6 (logs/runs.csv) |
| Harder to explain | split-based importance only; the S-learner gets a SHAP surrogate with R² 0.998 | reports/explain_summary.md |

**After 30 seeds the forest is also significant.** On Hillstrom B / visit it is significantly better than naive (+0.0422, Holm p 0.0033, 29/30 wins). So "it never significantly beats naive" is true of the 5-seed evidence it was written about, but not of the 30-seed result (see the mismatch list in section 11). The honest framing today: the causal forest works, it agrees with the meta-learners about what drives the effect ([Chapter 9](09_explanations.md)), but it is slower and never better than the S-learner, so it is a comparator, not the headline.

**What you must not claim.** All tests are against naive. There is *no* direct test of S-learner against causal forest (or against any other uplift model). "The S-learner has the highest mean Qini" is a description; "the S-learner is significantly better than the causal forest" is not supported by any table.

---

## 10. What I can and cannot claim

**I can claim:**

1. On Hillstrom B / visit (Womens e-mail), all five uplift methods rank customers significantly better than the naive response model, by a pre-registered corrected resampled t-test over 30 splits with Holm across the five models (largest Holm p 0.0033; source: vs_naive_30seed.csv).
2. This survives a conservative correction for the interim look: doubling every Holm p leaves the largest at 0.0066 (source: reports/preregistration_deviations.md).
3. The raw randomised data show why: the Womens e-mail's effect is +7.3 pp for past women's-merchandise buyers and +1.1 pp for others (source: segment_uplift.csv), and the models' explanations rank the same feature first ([Chapter 9](09_explanations.md)).
4. On Hillstrom A / visit (Mens e-mail), uplift modelling does not beat naive over 30 splits, and no segment variable shows a different effect after Holm. The e-mail works (+7.66 pp ATE) but roughly uniformly.
5. On Criteo (5 splits), the S-learner has a small, consistent visit edge that is not significant after Holm, and on conversion naive is best, with the T-learner significantly worse.
6. Where naive and uplift rankings overlap strongly (Criteo, ρ 0.81 to 0.87), uplift modelling has little room to help (descriptive, 8 points).

**I cannot claim:**

1. That any uplift method is better than any other. Every test is model vs naive.
2. That uplift modelling "works" in general. It helped on one of two Hillstrom experiments and not on Criteo.
3. Anything confirmatory about conversion or spend. They are exploratory, with few buyers per test set, and all noise at 30 seeds.
4. That the Criteo visit edge is real. It is marginal at 5 seeds, and Criteo was never extended.
5. That a significant ranking gain means more money. At ₹5 per e-mail blanket send still wins on both Hillstrom experiments ([Chapter 10](10_business.md)).
6. That the 5-seed and 30-seed results are independent confirmations. The 30 seeds include the first 5.
7. That Hillstrom A and B are two independent experiments. They share one control group (21,306 customers, control visit rate 10.62% in both; source: hillstrom_a_ate.csv, hillstrom_b_ate.csv), so they are two treatment arms compared with the same controls.
8. That results transfer to Indian customers. All data is US/EU (source: README).
9. That the "best model" labels were chosen fairly. They are picked by mean *test* Qini and are descriptive only (source: reports/phase5_summary.md, "How to read this").

---

## 11. Cross-check log: numbers checked and mismatches found

Every table in this chapter was generated by script from the CSVs. Then these claims in the prose documents were checked against the tables:

| claim | where | table value | status |
|---|---|---|---|
| Hillstrom B / visit 30-seed S-learner +0.0490 [+0.0248, +0.0733], 30/30, p raw 0.000277, p Holm 0.00139 | README section 5 headline | same | match |
| 5-seed Hillstrom B / visit raw p 0.010 to 0.025, Holm 0.052 to 0.054 | reports/preregistration.md | 0.0104 to 0.0247; 0.0519 to 0.0542 | match |
| S-learner 5-seed +0.0658, p raw 0.0104, Holm 0.0519; others Holm 0.0542 | reports/preregistration_deviations.md | same | match |
| largest 30-seed Holm p 0.0033, doubled 0.0066 | reports/preregistration_deviations.md | 0.003296 | match |
| 5-seed tally: 1 significant worse, 6 marginal better, 2 marginal worse, 9 noise better, 16 noise worse | README section 5 | same | match |
| Hillstrom A / visit 30 seeds: 1 marginal worse, 4 noise worse | README section 5 | same | match |
| Spearman of overlap vs Qini advantage, -0.45 | reports/phase5_summary.md | -0.452 | match |
| corrected variance about 2.7x plain at 5 seeds | reports/phase5_summary.md | (1/5 + 1/3)/(1/5) = 2.67 | match |
| 5 to 30 seeds shrinks corrected SE by about 17% | reports/preregistration.md | 1 - 0.606/0.730 = 17.1% | match |
| "Causal forest ... it never significantly beats naive" | PLAN.md section 15 and section 1 ("Locked decisions", row Methods) | 30-seed Hillstrom B / visit causal forest: significant, Holm p 0.0033 | **MISMATCH**: true for the 5-seed evidence the sentence was written on (2026-10-29), false after the 30-seed run; the same PLAN.md section says all five models are significant |
| overlap.csv `tier` = "marginal" for Hillstrom B / visit | reports/tables/overlap.csv | 30-seed tier is significant | **stale column**, not an error: overlap.csv carries 5-seed verdicts by design (phase5_summary labels it), but it can mislead if read alone |

No numeric mismatch was found between README section 5, reports/phase5_summary.md and the CSVs.

---

## In 3 sentences

On the pre-registered 30-seed test, all five uplift methods rank Hillstrom B (Womens e-mail) customers significantly better than the naive response model, while on Hillstrom A (Mens e-mail) none does, because A's effect is roughly the same for everyone and B's is concentrated in past women's-merchandise buyers. On Criteo (5 seeds only) the S-learner's visit edge is marginal and on conversion naive is best, with the T-learner significantly worse, which fits the high rank overlap (ρ 0.81 to 0.87) between naive and uplift scores there. The causal forest works but is slower and never better than the S-learner, so it is a comparator, and since every test is against naive you cannot claim any uplift method beats another.

## Viva traps

**Q: Your 5-seed table shows no significant wins at all. Why should I believe the 30-seed table?**
A: The 5-seed test had 4 degrees of freedom and a corrected variance 2.67 times the plain one, so even 5 of 5 wins could not clear Holm (best p Holm 0.052). The 30-seed test was pre-registered and hash-locked before the new seeds existed, the direction never changed (30/30 wins for the S-learner), and it survives doubling the p-values for the interim look.

**Q: The causal forest is the most sophisticated method. Why is it not your main result?**
A: Because the evidence does not put it first: its mean Qini on Hillstrom B / visit is 0.0593 against the S-learner's 0.0661, it costs several times more compute (60.8 min and 6.69 GB on Criteo against 18.2 min and 2.65 GB), and its explanations are less direct. It is significantly better than naive at 30 seeds, so it is not a failure, but I have no test showing it beats the S-learner, or the reverse.

**Q: Uplift is significant on Hillstrom B but you still recommend e-mailing everyone at ₹5. Isn't that a contradiction?**
A: No. The Qini test says the uplift model *ranks* customers better. Whether ranking pays depends on cost: at ₹5 per e-mail almost everyone with any positive uplift is worth contacting, so blanket send wins. Only at ₹10 to ₹45 per e-mail does skipping the low-uplift customers save more than it loses (source: README section 5 cost crossover).

**Q: Hillstrom A's naive model beats the uplift models. Does that mean the Mens e-mail does not work?**
A: No, the Mens e-mail has the biggest average visit effect in the project (+7.66 pp, against +4.52 pp for the Womens e-mail and +1.02 pp on Criteo). What fails is *targeting* by uplift: when everyone responds about equally, there is no ranking to learn.

## Self-test

1. For Criteo / visit, the S-learner won on 5 of 5 seeds and its raw CI excludes 0. What is its tier, and what exactly stops it from being "significant"?
2. Explain in two sentences how rank overlap (Spearman ρ between naive and uplift scores) helps explain why uplift modelling gains on Hillstrom B / visit but not on Criteo / conversion.
3. Name three things you cannot claim from these results, with the reason for each.
