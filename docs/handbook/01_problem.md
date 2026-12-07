# 01. The business problem

This chapter explains what problem the project solves, in business words first. It introduces the four customer types that every uplift talk starts with. It is honest about what our own data shows, because an examiner will compare your story with your tables. It ends with a map of what the project delivers.

---

## 1. Two different questions

**Intuition.** A shop owner hands out free samples at the door. A clerk who wants a good-looking number gives the samples to people already walking towards the till. They were going to buy anyway, so the sample changed nothing. A smarter clerk gives samples to people who are hesitating at the shelf. That is the whole idea of this project.

A normal marketing model answers: **"Who will buy?"**
This project answers: **"Who will buy *because* we contacted them?"** (source: README.md, first paragraph).

The first question is a prediction question. The second is a **causal** question: it asks what the contact *changes*. The two questions often pick different customers. The gap between them is where marketing money is wasted.

| | Response model ("naive") | Uplift model |
|---|---|---|
| Question | Will this customer respond? | Will contacting this customer *raise* the chance they respond? |
| What it learns | P(respond given features) | P(respond if contacted) minus P(respond if not contacted) |
| Needs | Any past data with outcomes | A randomised experiment (treated and control groups) |
| Picks first | People who respond a lot, for any reason | People whose response moves most when contacted |
| In our code | `src/models.py:NaiveResponseModel` | `src/models.py:TLearner`, `src/models.py:SLearner` and others |

In the project the response model is kept as the **baseline to beat**, because it is what a normal campaign uses (planning decision from the author; PLAN.md section 1 calls it "ad-click-style 'who will respond'"). The naive model in our code trains on all rows and never sees the treatment column (docstring of `src/models.py:NaiveResponseModel`).

---

## 2. Why targeting "likely buyers" wastes money

**Intuition.** Paying to remind someone who was already going to buy is like paying a taxi to drive you to a place you are already standing in. You pay, nothing moves.

A response model ranks customers by how likely they are to buy. The top of that list is full of loyal, frequent buyers. Many of them buy whether or not they get the e-mail. Every contact spent on them costs money and produces no *extra* sale.

**Toy example (made-up numbers).** A retailer has 1,000 customers and budget for 100 e-mails at ₹5 each.

| Plan | Who gets the 100 e-mails | Buy rate if e-mailed | Buy rate if not e-mailed | Extra buyers caused by the e-mail |
|---|---|---|---|---|
| Response model | 100 most loyal customers | 40% | 38% | 100 x (0.40 - 0.38) = **2** |
| Uplift model | 100 most "movable" customers | 15% | 5% | 100 x (0.15 - 0.05) = **10** |

Both plans cost 100 x ₹5 = ₹500. The response plan shows a beautiful 40% buy rate on its list, but only 2 of those 40 buyers were caused by the e-mail. The uplift plan's list looks worse (15% buy rate) but creates five times as many extra buyers. **The buy rate of the targeted list is the wrong scoreboard; the extra buyers are the right one.**

This is why the project's evaluation never scores a model by "how many of the contacted people bought". It scores by **incremental** outcomes measured against a control group (Qini curves, see [Chapter 6](06_evaluation.md)).

---

## 3. The four customer types

**Intuition.** Imagine you could run the world twice for each customer: once where you send the e-mail and once where you do not. Comparing the two runs sorts every customer into one of four boxes.

**Precise definition.** For a customer, let Y(1) = 1 if they would buy when contacted and Y(0) = 1 if they would buy when not contacted. These two quantities are called **potential outcomes** ([Chapter 2](02_causal_basics.md) makes this formal).

| | Buys if NOT contacted: Y(0) = 1 | Does not buy if NOT contacted: Y(0) = 0 |
|---|---|---|
| **Buys if contacted: Y(1) = 1** | **Sure thing**: buys anyway. Contact wasted. | **Persuadable**: buys only because of the contact. Target these. |
| **Does not buy if contacted: Y(1) = 0** | **Sleeping dog**: the contact *stops* them buying (annoyed, unsubscribes). Never contact. | **Lost cause**: never buys. Contact wasted. |

Individual effect = Y(1) - Y(0):
- Persuadable: 1 - 0 = **+1**
- Sure thing: 1 - 1 = **0**
- Lost cause: 0 - 0 = **0**
- Sleeping dog: 0 - 1 = **-1**

Only persuadables give a positive return. Sleeping dogs give a negative one.

### Toy table: 8 customers (made-up numbers)

| Customer | Y(1) if e-mailed | Y(0) if not | Effect | Type | Response model sees |
|---|---|---|---|---|---|
| Asha | 1 | 1 | 0 | Sure thing | buys a lot: rank high |
| Bala | 1 | 0 | +1 | Persuadable | buys sometimes: rank middle |
| Chitra | 0 | 0 | 0 | Lost cause | never buys: rank low |
| Dev | 0 | 1 | -1 | Sleeping dog | buys a lot (when left alone): rank high |
| Esha | 1 | 1 | 0 | Sure thing | rank high |
| Farhan | 1 | 0 | +1 | Persuadable | rank middle |
| Gita | 0 | 0 | 0 | Lost cause | rank low |
| Hari | 1 | 0 | +1 | Persuadable | rank middle |

Toy arithmetic:
- If we e-mail everyone, buyers = sum of Y(1) = 1+1+0+0+1+1+0+1 = **5**.
- If we e-mail nobody, buyers = sum of Y(0) = 1+0+0+1+1+0+0+0 = **3**.
- So the campaign as a whole causes 5 - 3 = **2** extra buyers. This is 8 x the average effect: (0+1+0-1+0+1+0+1)/8 = 2/8 = 0.25.
- If we have budget for 3 e-mails, the response model picks Asha, Dev and Esha (the frequent buyers). Effects 0 + (-1) + 0 = **-1**: we *lose* one sale.
- The perfect uplift plan picks Bala, Farhan and Hari. Effects +1 +1 +1 = **+3**.

The punchline: **the response model's favourite customers are exactly the sure things and sleeping dogs**, because both of them buy a lot when left alone.

### The catch

You can never see both columns for a real customer. Asha either got the e-mail or she did not. This is the "fundamental problem of causal inference", and [Chapter 2](02_causal_basics.md) explains how a randomised experiment gets around it **for groups**, never for one person. So the four types are a thinking tool. No row in our data is labelled "persuadable".

### How the project turns the four types into labels

In the project a customer gets a persona from two *estimated* numbers: predicted uplift and predicted baseline (chance of visiting without the e-mail). The rule (`src/explain.py:persona_label`, thresholds in reports/tables/persona_thresholds.json):
- uplift below 0: **Sleeping dog**;
- otherwise a 2x2 split on uplift (median among customers with uplift of 0 or more, 5.11 pp) and baseline (median, 10.65%): Persuadable, Persuadable (high base), Sure thing, Lost cause.

On the Hillstrom B seed-42 test set (8,539 customers) the raw-scale shares are: Persuadable 21.8%, Persuadable (high base) 28.0%, Sure thing 21.6%, Lost cause 28.2%, Sleeping dog 0.4% (source: reports/tables/persona_thresholds.json). [Chapter 9](09_explanations.md) covers this in depth.

---

## 4. What our own data says (be honest about this)

A viva examiner will hold the slogan "targeting likely buyers wastes money" against your own tables. Here is what the tables actually say. Learn this section well.

### 4.1 The effect really does differ between customers (Hillstrom B)

In the Womens e-mail experiment, split customers by whether they bought womens merchandise in the past year (raw randomised data, no model):

| Group | Visit rate e-mailed | Visit rate not e-mailed | Uplift |
|---|---|---|---|
| womens = 1 (11,765 e-mailed, 11,668 not) | 18.45% | 11.14% | **+7.31 pp** [95% CI +6.41, +8.22] |
| womens = 0 (9,622 e-mailed, 9,638 not) | 11.09% | 9.98% | **+1.11 pp** [95% CI +0.24, +1.97] |

(source: reports/tables/segment_uplift.csv). The difference is very unlikely to be chance: Cochran's Q 94.2, Holm-adjusted p 2e-21 (source: README.md section 5 headline, from reports/tables/segment_heterogeneity.csv).

Look at the "not e-mailed" column: 11.14% vs 9.98%. The two groups have **almost the same baseline**, so a model that predicts "who visits anyway" can barely tell them apart. But the e-mail works about six times better on one group. This is exactly the situation where uplift modelling beats response modelling.

### 4.2 The models: uplift beats naive on B, not on A

- **Hillstrom B / visit, 30 pre-registered splits**: all five uplift models beat the naive model on the Qini coefficient after Holm correction. Best: S-learner, difference +0.0490, wins 30 of 30 splits, Holm p 0.00139 (source: reports/tables/vs_naive_30seed.csv).
- **Hillstrom A / visit, 30 splits**: no uplift model beats naive. S-learner difference -0.0127, wins 5 of 30, Holm p 0.203, verdict "noise" (source: reports/tables/vs_naive_30seed.csv). No segment variable shows a different effect after Holm (source: reports/tables/segment_heterogeneity.csv).
- **Criteo / visit, 5 splits**: S-learner +0.0059, "marginal"; on conversion naive is best (source: README.md section 5, from reports/tables/vs_naive.csv).

So uplift helps **where the effect truly varies and the naive ranking misses it** (README.md section 6, limitation 8). It is not a universal win.

### 4.3 The money: at cheap e-mail prices, e-mail everyone

With the project's assumed costs (₹5 per e-mail), **contacting everyone is the best plan on both Hillstrom experiments**. Example, Hillstrom B: e-mailing everyone earns ₹169,813 per test split; the best validation-chosen plan, naive's, earns ₹1,747 less on average (source: reports/tables/blanket_vs_best.csv, reports/business_summary.md).

Uplift targeting pays on Hillstrom B only when an e-mail costs between **₹10 and ₹45**. The biggest advantage is ₹50,369 per split at ₹26 per e-mail, ahead in 29 of 30 splits (source: reports/tables/cost_crossover.csv). On Hillstrom A the window is ₹41 to ₹46 with a peak of only ₹3,849 (16/30 splits). On Criteo (visit ranking) the uplift plan never beats both blanket send and naive on the ₹0.05 to ₹2 grid (README.md section 5).

**Why cost matters (intuition).** When contacts are nearly free, even a tiny positive effect pays for itself, so you contact everyone. Targeting only earns money when each contact is expensive enough that wasting it on sure things and lost causes hurts. So the honest slogan is: **"targeting likely buyers wastes money when contacts are costly; when they are cheap, send to all."**

### 4.4 Sleeping dogs are rare here

The sleeping dog is a real concept, but our data barely shows it. Only 0.4% of Hillstrom B test customers get a negative raw uplift (source: reports/tables/persona_thresholds.json). And when the bottom decile of predicted uplift is measured against the control group, it still shows **+1.2 pp** (bottom decile measured 0.0121, source: reports/tables/uplift_calibration_summary.json). So even the "worst" customers were, on average, helped a little by the e-mail. Say this plainly if asked.

---

## 5. Why this matters for an Indian retailer

**The framing.** The project is pitched as: an Indian retailer plans an e-mail or ad campaign and wants to know whom to contact (PLAN.md section 1 "Indian retailer scenario, data stated as international"; README.md section 2c). Profits are shown in rupees.

**The honesty rule.** The data is **not Indian**. Hillstrom is a US e-mail experiment and Criteo is a display-advertising experiment; README.md says "Data is international (US/EU)" and limitation 5 says "The data is from the US/EU, not from an Indian retailer". There is no public Indian randomised marketing dataset that the author could find (planning-stage note from the author). So every rupee number is an **assumption**, clearly labelled:

| Assumption | Value | Source |
|---|---|---|
| Exchange rate | ₹85 per US$ | reports/tables/sim_assumptions.json |
| Value of one extra visit, Hillstrom A | ₹504 (US$5.93 control-arm spend per control-arm visit on seed-42 train rows x ₹85) | reports/tables/sim_assumptions.json |
| Value of one extra visit, Hillstrom B | ₹548 (US$6.45 x ₹85) | reports/tables/sim_assumptions.json |
| Value of one extra conversion, Criteo | ₹500 (pure assumption) | reports/tables/sim_assumptions.json |
| Cost per e-mail (Hillstrom) | ₹5 | `src/config.py:DEFAULT_COST_PER_CONTACT` |
| Cost per display impression (Criteo) | ₹0.2 | `src/config.py:DEFAULT_COST_PER_CONTACT` |

The Criteo cost was first ₹5 per impression. That equals a ₹5,000 CPM (cost per thousand impressions), which is unrealistic, so it was changed to ₹0.2 (author's planning notes; session notes decision 10; reports/preregistration_deviations.md lists the config change).

**Why the framing is still useful.** The *method* does not care about the country. What changes between markets is the cost per contact and the value per response, and those are exactly the sliders the apps expose. The cost-crossover result in section 4.3 is the part that transfers: it tells a retailer *at what contact cost* targeting starts to pay. A marketer with real Indian costs can plug them in.

**Why Hillstrom is priced on visits, not purchases.** Buyers are too few. In Hillstrom A the control arm has 0.57% conversion (source: reports/tables/dataset_stats.json). PLAN.md section 15 says there are only 19 to 57 buyers per arm per test split, so conversion and spend are treated as noise. Visits are frequent enough to measure, so the money model values an extra visit at the average spend per visit (section 5 table above). This is a stated assumption, not a measured fact.

---

## 6. What the project delivers

The project has three layers. Each answers a different audience.

```mermaid
flowchart LR
    subgraph P["1. Pipeline (src/, python -m src.*)"]
      D[data.py: download, clean] --> E[eda.py: ATE, SMD]
      E --> S[split.py: 60/20/20]
      S --> T[train.py: naive + 5 uplift models]
      T --> V[evaluate.py: Qini, Holm]
      V --> SIM[simulate.py: rupee profit]
      V --> X[explain.py: SHAP, segments, personas]
      SIM --> R[report.py: README section 5]
      X --> R
    end
    subgraph A["2. Evidence app (app/, Streamlit :8501)"]
      ST["/story walkthrough"]
      AN["/analyst-* pages"]
    end
    subgraph U["3. Product (api/ FastAPI :8000 + web/ Next.js :3000)"]
      API[api/scoring.py, api/planning.py]
      WEB["/plan, /customer, /about"]
    end
    P -->|reports/tables, models/| A
    P -->|30 Hillstrom B models + tables| U
```

### 6.1 The pipeline (the science)

Run as `python -m src.data`, `src.eda`, `src.split`, `src.cf_scaling`, `src.train`, `src.evaluate`, `src.simulate`, `src.explain`, `src.report` (README.md section 2). It:
- builds three clean datasets ([Chapter 3](03_data.md));
- checks the randomisation ([Chapter 2](02_causal_basics.md));
- trains a naive model and five uplift methods: T-learner, S-learner, two class-transformation versions, causal forest ([Chapter 5](05_models.md));
- evaluates them on repeated splits with corrected tests and a Holm correction ([Chapter 6](06_evaluation.md), [Chapter 7](07_statistics.md));
- prices strategies in rupees with budgets chosen on validation ([Chapter 10](10_business.md));
- explains drivers with SHAP and randomised segment tables ([Chapter 9](09_explanations.md));
- writes README section 5 from the tables, so no number there is typed by hand (`src/report.py`).

Total logged compute is 2.9 h with a highest peak of 6.7 GB RAM (source: README.md section 2 runtimes, generated from logs/runs.csv).

### 6.2 The evidence app (for the examiner)

A Streamlit app (`app/streamlit_app.py`) with an examiner walkthrough at `/story` (problem, experiment, finding, models, money), a persona route, a glossary and analyst pages (README.md section 2a). It shows statistics and evidence; it is not meant as a polished product. [Chapter 11](11_streamlit_app.md) covers it.

### 6.3 The product (for the marketer)

A separate FastAPI back end (`api/`) and Next.js front end (`web/`) for the use case "an Indian retailer plans an e-mail campaign" (README.md section 2c). It scores uploaded customers with the mean of the 30 Hillstrom B S-learners, calibrates the uplift to measured uplift (`api/calibration.py`), and lets the marketer move budget, cost and value sliders (`api/planning.py:compute_plan`, mirrored in `web/lib/plan.ts:planFromPrepared`). It shows a "Measured on the held-out experiment" card so that the naive plan is never valued with the uplift model's own numbers. [Chapter 12](12_product_ui.md) covers it.

Why two apps: Streamlit is good for evidence pages but cannot give a polished product UI, and keeping them separate leaves the evidence app unchanged (author's planning decision; session notes decision 13).

---

## 7. Where this chapter's ideas live in code

| Idea | Where |
|---|---|
| "Who will buy" baseline | `src/models.py:NaiveResponseModel` |
| "Who will buy because contacted" | `src/models.py:TLearner`, `src/models.py:SLearner` |
| Four customer types as labels | `src/explain.py:persona_thresholds`, `src/explain.py:persona_label` |
| Raw segment uplift (womens +7.3 pp) | `src/explain.py:segment_uplift`, `src/explain.py:heterogeneity_test` |
| Rupee assumptions | `src/config.py:DEFAULT_COST_PER_CONTACT`, `src/simulate.py:value_per_visit_usd` |
| Cost crossover | `src/simulate.py:crossover` |

---

## In 3 sentences

A response model asks who will buy, but a campaign only earns money from customers who buy *because* they were contacted, so the project ranks customers by estimated uplift (effect of the contact) instead of by purchase probability. The four customer types (persuadable, sure thing, lost cause, sleeping dog) explain why likely buyers are a poor target, and our Hillstrom B data shows real differences in effect (+7.3 pp vs +1.1 pp) that a response model cannot see. The honest business result is that at a cheap ₹5 per e-mail sending to everyone wins, while uplift targeting pays on Hillstrom B only when a contact costs between ₹10 and ₹45, and all rupee values are stated assumptions on international data.

## Viva traps

1. **"So your project proves targeting likely buyers wastes money?"**
   Only partly, and say so. On Hillstrom B uplift models beat naive in ranking (30/30 splits for the S-learner, Holm p 0.00139), but at ₹5 per e-mail contacting everyone earns the most on both Hillstrom experiments. Targeting pays when contacts are costly: on Hillstrom B between ₹10 and ₹45 per e-mail (reports/tables/cost_crossover.csv). On Hillstrom A no model beats naive.

2. **"Show me a sleeping dog in your data."**
   I cannot point at one person, because no customer has both outcomes observed. As a group, they are nearly absent: 0.4% of Hillstrom B test customers get a negative raw uplift, and the lowest predicted decile still measures about +1.2 pp (reports/tables/uplift_calibration_summary.json). Sleeping dog is a concept we keep in the label set; our e-mail data barely shows it.

3. **"Why rupees if the data is American?"**
   The method is country-independent; only costs and values change. Every rupee number is a labelled assumption (₹85 per US$, ₹5 per e-mail, ₹0.2 per impression, ₹500 per Criteo conversion; reports/tables/sim_assumptions.json), and the apps let the user change them. No Indian randomised dataset was available.

4. **"Isn't the naive model a straw man?"**
   No. It is a tuned LightGBM on the same features and it wins in places: on Hillstrom A it beats every uplift model on Qini, and on Criteo conversion it has the best Qini (README.md section 5). Keeping a strong baseline that sometimes wins is what makes the Hillstrom B result believable.

## Self-test

1. Using the four customer types, explain why a response model's top-ranked customers are often the worst ones to contact. Which two types does it confuse, and why?
2. In Hillstrom B, why does the womens = 1 vs womens = 0 comparison (baseline 11.14% vs 9.98%, uplift +7.31 pp vs +1.11 pp) show that a response model and an uplift model will rank customers differently?
3. At ₹5 per e-mail, which plan earns the most on Hillstrom B, and why does that change at ₹26 per e-mail?
