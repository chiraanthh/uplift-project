# 18. Presentation

This chapter is everything you need to *present* the project: two spoken pitches, a 15-slide outline with one sourced number per slide and speaker notes, a timed demo script, and a backup plan for when something breaks. It builds on the slide list in PLAN.md section 10 and updates it for what was actually built (Phases 0 to 8, the product UI and calibration).

Two rules for the whole talk:

1. **Say the honest version first.** The strongest moment in this project is the twist: at ₹5 per e-mail, e-mailing everyone still wins. Examiners trust a speaker who says that before they ask.
2. **Every number on a slide must have a file behind it.** Put the source in small text in the slide footer. If you are asked "where is that from?", you point at the footer.

## 1. The 30-second pitch

Use this for an elevator, a viva opening, or the first line of a demo.

> Most marketing models e-mail the customers most likely to buy, but many of them would buy anyway. I built uplift models that find the customers an e-mail actually *changes*, and tested them on real randomised experiments. On the Hillstrom Womens e-mail test, all five uplift models ranked customers better than the standard response model after a pre-registered 30-split test, the best one in 30 of 30 splits. The honest twist: plain e-mail is so cheap that you should e-mail everyone; targeting would pay only if each contact had an all-in cost of ₹10 to ₹45. I also built a planner where a marketer can see that for their own list.

Numbers: 30 of 30 and "all five" (source: reports/tables/vs_naive_30seed.csv); ₹10 to ₹45 (source: reports/tables/cost_crossover.csv). The ₹ figures are assumptions on US data, so if there is time add: "rupee values are stated assumptions".

## 2. The 2-minute pitch

Use this when someone says "tell me about your project".

> **The problem.** A normal campaign model predicts who will respond. That sounds right, but it targets "sure things": people who would have visited anyway. The money is in the persuadables, people who visit *only because* we contacted them. Measuring that needs a randomised experiment, because you never see the same person both e-mailed and not.
>
> **The data.** I used two public randomised experiments. Hillstrom is a US retailer's e-mail test with 64,000 customers in three arms, which I split into two experiments: Mens e-mail vs nothing, and Womens e-mail vs nothing. Criteo is a display-ad experiment; I used a seeded 30% sample, 4.2 million rows.
>
> **The method.** I compared a naive response model with five uplift methods: T-learner, S-learner, two class transformations and a causal forest. Each was retrained on 30 fresh train/validation/test splits for Hillstrom, using a corrected t-test because the splits overlap, and Holm correction because I tested five models. After 5 splits the Hillstrom B result was a near miss, so I pre-registered a 30-split extension before running it, with a hash, and committed to report whatever came out.
>
> **The result.** On the Womens e-mail, all five uplift models beat naive after correction; the S-learner wins 30 of 30 splits. The reason is visible in the raw data, with no model: the e-mail lifts visits by 7.3 points for past womens buyers and 1.1 points for everyone else. On the Mens e-mail and on Criteo, uplift does *not* beat naive, and I report that: there the effect is flat, or naive already ranks the same people.
>
> **The money.** With budgets chosen on validation and profit measured on test, at ₹5 an e-mail it is best to e-mail everyone. As a what-if, uplift targeting pays when a contact costs ₹10 to ₹45 all-in, with a peak of about ₹50,000 more per campaign at ₹26.
>
> **The product.** There is a Streamlit evidence app with a 5-step walkthrough for examiners, and a separate planner (FastAPI plus Next.js) where a marketer uploads customers, sets the cost, and downloads an e-mail list. It uses the 30 pre-registered models, calibrated against measured uplift, and shows the held-out measured result next to every model estimate.

Every number above appears in README.md section 5 (generated from reports/tables/) except the dataset sizes, which are in reports/cleaning_log.md.

## 3. The 15 slides

PLAN.md section 10 planned: title, problem, 4 customer types, uplift idea, data on screen, randomization check, EDA, methods, Qini results, deciles, ₹ simulation, SHAP drivers, second dataset, live demo, limits + future work.

What changed and why:

| PLAN.md slide | This deck | Why |
|---|---|---|
| Problem + 4 customer types (2 slides) | merged into slide 2 | frees one slide for "how we test fairly" |
| EDA | "the finding in the raw data" (slide 6) | the segment table is the causal evidence; generic EDA charts are not |
| (none) | "how we test fairly" (slide 8) | corrected t, Holm and pre-registration are the project's strongest defence |
| Qini results | 30-seed pre-registered table (slide 9) | the 5-seed table is now history |
| ₹ simulation | money + crossover (slide 11) | Phase 8 moved budgets to validation and added the crossover |
| SHAP drivers | SHAP + calibration (slide 12) | calibration was added in the product phase |
| Second dataset | "where uplift does not win" (slide 13) | Hillstrom A and Criteo are honest negatives |
| Live demo | Streamlit /story then the product (slide 14) | the product UI did not exist when PLAN.md was written |

Each slide below lists: the title, what to show, **the key number** with its source, and speaker notes (about 30 to 45 seconds of speech each, so the 15 slides take about 10 minutes plus the demo).

### Slide 1. Title

- **Show:** "Who changes because we contacted them? Uplift modelling for targeted marketing." Your name, course (AIML Lab EL), date.
- **Key number:** none. A small footer line: "Data: Hillstrom (US, 2008), Criteo (EU). Rupee values are assumptions."
- **Speaker notes:** "This project is about one question a marketer should ask and usually doesn't: not 'who will buy', but 'who will buy *because* we e-mailed them'. The data is international, so every rupee figure you will see is a stated assumption, and I will show you exactly which ones."

### Slide 2. The problem and the four customer types

- **Show:** a 2x2 grid: Persuadable, Sure thing, Lost cause, Sleeping dog. One line each. Arrow: "a response model targets the top row, sure things included".
- **Key number:** on the seed-42 Hillstrom B test set the persona rule gives Persuadable 21.8%, Persuadable (high base) 28.0%, Sure thing 21.6%, Lost cause 28.2%, Sleeping dog 0.4% (source: reports/tables/persona_thresholds.json).
- **Speaker notes:** "A response model ranks people by how likely they are to visit. That puts sure things at the top: people who visit anyway, so the e-mail is wasted on them. Uplift modelling ranks by how much the e-mail *changes* the chance of a visit. In our model about half the customers come out as persuadable in some form. Sleeping dogs, people the e-mail would put off, are almost absent here."

### Slide 3. The uplift idea

- **Show:** the formula uplift(x) = P(visit | e-mail, x) - P(visit | no e-mail, x). Below it: "never observed for one person; measured on groups in a randomised test".
- **Key number:** toy example on the slide, labelled "toy example": 15% of e-mailed vs 10% of not-e-mailed similar customers visit, uplift = 5 pp.
- **Speaker notes:** "Uplift is a difference between two worlds, e-mailed and not, and for any one person we only see one of them. So we can never check a single prediction. What we *can* check is a group: if a model says these 1,000 people have high uplift, then among them, e-mailed people should visit much more than non-e-mailed people. Every metric in this project is built that way. That only works because the data comes from randomised experiments."

### Slide 4. The data

- **Show:** a three-row table (dataset, rows, treatment share, visit rate treated / control).
- **Key number:** Hillstrom A 42,613 rows, 18.28% vs 10.62%; Hillstrom B 42,693 rows, 15.14% vs 10.62%; Criteo 30% sample 4,195,302 rows, 85.0% treated, 4.84% vs 3.83% (source: README.md section 5 "Data", reports/cleaning_log.md).
- **Speaker notes:** "Hillstrom has 64,000 customers split three ways. I use it as two clean experiments: Mens e-mail versus nothing, and Womens e-mail versus nothing. Criteo is a display-ad test with anonymised features; I use a seeded 30% sample of its 14 million rows to stay inside 10 GB of memory. The outcome for comparing models is the website visit, because purchases are too rare: the control conversion rate on Hillstrom is 0.57%."

### Slide 5. Randomisation check

- **Show:** the SMD bar chart (from the Streamlit explorer page or `reports/figures/eda_hillstrom_b_4_smd.html`) with the 0.1 line.
- **Key number:** largest |SMD| between arms: 0.016 (Hillstrom A), 0.014 (Hillstrom B), 0.050 (Criteo); none above 0.1 (source: reports/tables/hillstrom_a_smd.csv, hillstrom_b_smd.csv, criteo_smd.csv).
- **Speaker notes:** "Before trusting any comparison I checked that the coin flip worked: for every feature, the e-mailed and non-e-mailed groups have nearly the same average. The standard threshold is 0.1 standardised difference; the worst feature here is 0.05. So differences in outcomes between arms are caused by the e-mail, not by who got it."

### Slide 6. The finding in the raw data

- **Show:** `reports/figures/segment_uplift_hillstrom_b_visit.png`, or the two bars from /story step 3.
- **Key number:** Womens e-mail visit lift +7.3 pp [+6.4, +8.2] for past womens buyers vs +1.1 pp [+0.2, +2.0] for others; Cochran's Q 94.2, Holm p about 2e-21 (source: README.md section 5 headline 1, reports/explain_summary.md section 4).
- **Speaker notes:** "This is the most important slide, and it uses no model at all. Just the experiment, cut by one variable: did the customer buy womens clothing last year? For those who did, the Womens e-mail adds 7.3 points of visits. For everyone else, 1.1. That gap is far beyond chance. So *who* you e-mail matters, and a model that finds this pattern should beat one that just ranks likely visitors. On the Mens e-mail, I ran the same test on seven variables and none differs after correction."

### Slide 7. Methods

- **Show:** six boxes: Naive (baseline), T-learner, S-learner, Class transformation (transformed outcome), Class transformation (standard 50/50, Hillstrom only), Causal forest (EconML, comparator). All LightGBM except the forest.
- **Key number:** Criteo causal forest fitted on the full train split of 2,517,180 rows (238 s, 4.9 GB peak) after a scaling ladder (source: reports/tables/cf_scaling.csv).
- **Speaker notes:** "The naive model is what a normal campaign uses. The T-learner trains two models, one per arm, and subtracts. The S-learner trains one model with the e-mail flag as a feature and predicts each customer twice. Class transformation rewrites the target so one model learns uplift directly; the standard version assumes a 50/50 split, so it only runs on Hillstrom. The causal forest was my planned main method; I reframed it as a comparator because it never beat the simpler models."

### Slide 8. How we test fairly

- **Show:** a flow: 30 splits (60/20/20) -> tune on validation -> score test once -> ΔQini per split -> corrected t-test -> Holm across 5 models. Side box: "Pre-registered 2026-10-29 17:30, sha256 recorded".
- **Key number:** the corrected variance factor 1/30 + 0.2/0.6 = 0.367 vs 0.033 for a naive t-test, so standard errors are about 3.3 times wider (computed from the formula in `src/metrics.py:corrected_resampled_ci`); pre-registration time from reports/preregistration.md.
- **Speaker notes:** "The 30 splits share customers, so a normal t-test would be overconfident; I use the Nadeau-Bengio correction, which widens the error about threefold. Testing five models at once raises the chance of a lucky win, so I apply Holm. After the first 5 splits Hillstrom B was a near miss, p Holm 0.052. Adding splits after a peek can manufacture significance, so I wrote the plan down first, hashed it, and promised to report any outcome."

### Slide 9. Results: the pre-registered 30-split test

- **Show:** `reports/figures/qini_bands_hillstrom_b_visit.png` plus a 10-row table (5 models x Hillstrom A and B) with ΔQini, wins, p Holm, tier.
- **Key number:** Hillstrom B / visit S-learner ΔQini +0.0490 [+0.0248, +0.0733], 30/30 wins, p Holm 0.00139; all 5 significant. Hillstrom A S-learner -0.0127, p Holm 0.203, noise (source: reports/tables/vs_naive_30seed.csv).
- **Speaker notes:** "Here is the registered result. On the Womens e-mail, all five uplift models beat naive after Holm, and the S-learner wins every one of the 30 splits. On the Mens e-mail, no model beats naive. As a stress test, doubling every p-value for the two looks still leaves Hillstrom B below 0.05. Note the effect estimate fell from +0.066 at 5 splits to +0.049 at 30: the first splits were on the lucky side, which is exactly why I didn't stop there."

### Slide 10. Deciles: does the ranking separate people?

- **Show:** `reports/figures/deciles_hillstrom_b_visit.png` (S-learner vs naive).
- **Key number:** mean over 30 splits of the measured uplift per decile: S-learner top decile 8.2 pp, bottom decile 1.2 pp; naive top decile 5.8 pp, bottom 3.4 pp (computed: mean over seeds of `observed_uplift` in reports/tables/deciles_all.csv).
- **Speaker notes:** "Split the test customers into ten equal groups by score and measure the real uplift in each. The S-learner's top half sits around 7 to 8 points and its bottom half around 1 point: it has found the womens-buyer split. The naive model's deciles are much flatter, because the people most likely to visit are not the people the e-mail changes most."

### Slide 11. The money (with the twist)

- **Show:** `reports/figures/cost_crossover_hillstrom_b_visit.png`; caption "budgets chosen on validation, profit measured on test; ₹548 per visit, cost per e-mail on the x-axis (assumptions)".
- **Key number:** at ₹5 per e-mail, e-mailing everyone is best on both Hillstrom experiments; on Hillstrom B the best uplift plan beats both blanket send and naive between ₹10 and ₹45, peak ₹50,369 per split at ₹26 (29/30 splits ahead) (source: README.md section 5 business simulation, reports/tables/cost_crossover.csv).
- **Speaker notes:** "Now money. Each e-mail is assumed to cost ₹5 and each extra visit is worth ₹548, which is the control group's spend per visit converted at ₹85 a dollar. At ₹5, e-mailing everyone wins: an extra visit is worth so much that almost every e-mail pays. Sending a plain e-mail costs far less than even ₹5, so for e-mail alone the advice is simply to send to everyone. As a what-if, if each contact had real extra cost, targeting starts to pay: between ₹10 and ₹45 the uplift plan beats both alternatives. The budget is always picked on validation data and scored on test, so this is not a best-case number."

### Slide 12. Why the model decides what it decides, and is it calibrated?

- **Show:** left: `reports/figures/shap_bar_hillstrom_b.png`; right: `reports/figures/uplift_calibration_hillstrom_b.png`.
- **Key number:** `womens` mean |SHAP| 2.52 pp vs at most 0.38 pp for any other feature; surrogate R² 0.998; causal forest also ranks `womens` first (0.53). Calibration slope 0.996, mean predicted 4.20 pp vs measured 4.54 pp (source: reports/explain_summary.md sections 1 and 2, reports/tables/uplift_calibration_summary.json).
- **Speaker notes:** "Two checks on the model. First, what drives it: SHAP on a near-perfect imitation of the S-learner puts past womens buying far ahead of every other feature, and the causal forest independently agrees. That matches the raw-data finding on slide 6. Second, are its numbers right: predicted uplift deciles line up with measured uplift with a slope of almost exactly 1; it understates the average by about a third of a point."

### Slide 13. Where uplift does not win

- **Show:** two small panels: Hillstrom A segment test (no variable differs) and Criteo rank overlap (ρ 0.87 visit, 0.81 conversion).
- **Key number:** Hillstrom A: no segment variable differs after Holm; all 5 models noise or marginal *worse*. Criteo: ρ 0.87 / 0.81, top-10% overlap 66% / 91%; on conversion the T-learner is significantly worse than naive (p Holm 0.008) (source: reports/explain_summary.md section 4, reports/phase5_summary.md sections 2 and 3).
- **Speaker notes:** "Uplift is not magic, and two of my three experiments show it. On the Mens e-mail, the effect is about the same for everyone, so there is nothing to target and uplift models only add noise. On Criteo, naive and uplift models rank almost the same people first, so naive already gets the benefit. The general lesson: uplift helps where the effect really varies *and* naive's ranking misses that variation."

### Slide 13b. Where this is useful

- **Show:** the Streamlit page `localhost:8501/use-cases`, or three rows from it: telecalling, discounts and coupons, WhatsApp campaigns.
- **Key number:** with only 20% of customers contacted on Hillstrom B, the S-learner earns ₹62,749 per split vs ₹47,739 for naive, about 31% more; contacting everyone earns ₹169,813 (source: reports/tables/profit_summary.csv; ₹ values are assumptions).
- **Speaker notes:** "If you can contact everyone for almost nothing, you don't need this. It matters when contact is limited. Say a bank can call only 2,000 of its 10,000 customers: a normal model picks those likely to buy anyway, an uplift model picks those the call would change. The same applies to coupons and WhatsApp campaigns. I tested e-mail only, so each channel would need its own small randomised test first."

### Slide 14. Live demo

- **Show:** the URLs: `localhost:8501/story` and `localhost:3000/plan`. Then switch to the browser (script in section 4).
- **Key number:** at ₹5 the planner recommends 97% of the 200 demo customers (194) and the measured card says "e-mail everyone"; at ₹26 it recommends 58% (116) and the measured best is the uplift plan, ahead in 29 of 30 splits (source: web/tests/fixtures/plan_cases.json case `sample_200_scored` for ₹5; ₹26 computed with `api/planning.py:compute_plan` on `GET /sample?n=200`, checked in `tests/test_api.py:test_acceptance_recommendations_at_5_and_26`).
- **Speaker notes:** "I'll show the evidence app first, then the tool a marketer would actually use." Then follow section 4.

### Slide 15. Limits and future work

- **Show:** five bullets: rupee model is an assumption; US/EU data, not Indian; optional stopping disclosed; Criteo only 5 splits; explanations are model associations. Future: a randomised test on an Indian retailer's list, X5 RetailHero, a public model release.
- **Key number:** Hillstrom conversion and spend rest on 19 to 57 buyers per arm per test split, so they are exploratory only (source: reports/phase5_summary.md section 4, README.md section 6).
- **Speaker notes:** "The biggest limit is that the rupee numbers are a model of a business, not a measurement of one: the data is a US retailer from 2008. The 30-split test was decided after a first look, which I disclosed and stress-tested. Purchases are too rare here to say anything about revenue. The next real step is not a fancier model; it is running a small randomised e-mail test on an Indian customer list and plugging its own costs into the planner."

## 4. Demo script (about 7 minutes)

### Before the talk (15 minutes ahead)

1. Plug in power. Close other apps (the M4 throttles; see README.md section 1).
2. In the project folder: `scripts/dev.sh --prod`. The production build is needed for the offline part, and **building needs the internet once** (npm packages, the font file; README.md section 2c). `scripts/dev.sh` refuses to start if port 8000, 3000 or 8501 is busy.
3. Check the three URLs load: `http://localhost:8000/health` should return `{"status": "ok", "models_loaded": 60, "dataset": "hillstrom_b"}` (the value asserted in `tests/test_api.py:test_health_and_meta`), `http://localhost:8501/story`, `http://localhost:3000/plan`.
4. Open the three tabs in this order: /story, /plan, /customer. Zoom the browser to about 125% so the room can read.
5. Have `reports/screenshots/` and `reports/screenshots/web/` open in Finder as a fallback.

### Part A: the evidence app, /story (about 2.5 minutes)

Open `http://localhost:8501/story`. It has 5 steps with Next and Back buttons and deep links `?step=1` to `?step=5` (source: `app/routes/story.py`).

| Step | What appears | What you say |
|---|---|---|
| 1. The problem | four customer-type cards with their share on the Hillstrom B model | "A response model would e-mail the sure things. We want the persuadables." |
| 2. The experiment | 21,387 e-mailed vs 21,306 not, 15.1% vs 10.6% visited, +4.5 pp | "This is a coin-flip experiment, so this gap is caused by the e-mail." (source: reports/tables/hillstrom_b_ate.csv) |
| 3. The finding | +7.3 pp for past womens buyers vs +1.1 pp for others, Holm p | "No model yet. Who you e-mail matters." |
| 4. The models | S-learner beat naive in 30 of 30 splits, p Holm 0.001, verdict "significant" | "That is the pre-registered test." |
| 5. The money | a cost slider and three plans | Move the slider (see below). |

On step 5, the slider starts at ₹5. The three plan metrics are mean test profit per campaign of about 8.5K customers (source: `app/components/data.py:cost_curves`, which averages reports/tables/cost_curve_by_seed.csv):

- **At ₹5:** e-mail everyone ₹169,813, naive's best plan ₹168,066, uplift's best plan ₹162,031. Say: "At ₹5, just e-mail everyone."
- **Drag to ₹26:** e-mail everyone about -₹9,506, naive ₹9,225, uplift ₹60,576 (computed: mean of reports/tables/cost_curve_by_seed.csv at ₹26 for Hillstrom B). Say: "If a contact cost ₹26 all-in, e-mailing everyone loses money and the uplift plan is clearly best."

Trap: the gap on screen at ₹26 (₹60,576 - ₹9,225 = ₹51,351) is not the ₹50,369 on slide 11. The slide's number is the *mean of the per-split advantage* over the better of the two other plans; the screen shows the difference of the *means* (source: `src/simulate.py:crossover`). If asked, say exactly that.

### Part B: the product, /plan (about 3 minutes)

Open `http://localhost:3000/plan`.

1. Click **"Try with sample data"** (`web/components/plan/upload-panel.tsx`). This loads 200 demo customers from the seed-42 test split. Say: "These are real held-out customers from the experiment; the UI says most of the other 29 models saw them in training, so this is a demo of the tool, not new evidence" (source: README.md section 2c).
2. Leave **All-in cost per contact** at ₹5 and **Value of one extra visit** at the default (₹548.24 from `GET /meta`). Point at:
   - the model's **best budget: 97% (194 customers)** (source: web/tests/fixtures/plan_cases.json, case `sample_200_scored`);
   - the **"Measured on the held-out experiment"** card: the best plan is **E-mail everyone**. Per 1,000 customers: e-mail everyone ₹19,887, naive plan ₹19,682, best uplift plan ₹18,975 (computed: `api/planning.py:measured_at` on reports/tables/cost_curve_by_seed.csv at ₹5).
   - Say: "The model and the measured experiment agree: at ₹5, e-mail almost everyone."
3. Drag the cost to **₹26**. Point at:
   - **best budget: 58% (116 customers)**; model-estimated profit for these 200 customers about ₹1,652 vs about ₹18 for e-mailing all of them (computed: `api/planning.py:compute_plan` on `GET /sample?n=200`);
   - the measured card now says **Best uplift plan**: ₹7,094 per 1,000 customers at a median budget of 53%, vs naive ₹1,080 and e-mail everyone -₹1,113; "the best uplift plan beat both others in 29 of 30 splits" (computed as above; the 29/30 also appears in reports/tables/cost_crossover.csv).
   - **Do not compare the two scales.** The KPI tiles are model estimates for *the 200 uploaded customers*; the measured card is *per 1,000 customers* of the held-out experiment. Say "two different things: what the model expects for your list, and what actually happened in the experiment".
   - The note under it says the model's 58% and the measured 53% agree within 10 points (`web/components/plan/kpis.tsx`, GapNote).
4. Scroll to **Ranked customers** and open the top row. Three reasons appear, for example the past womens purchase. Say: "Reasons come from SHAP on a surrogate model. It imitates the seed-42 model almost perfectly but the 30-model average only approximately, R² about 0.86, so treat reasons as a guide" (source: `GET /meta` model.surrogate_r2_vs_30_model_mean 0.865).
5. Optional: the persona bars, and the e-mail-list CSV download.

### Part C: one customer, /customer (about 1 minute)

1. Open `http://localhost:3000/customer`. It starts with one of the demo customers (`web/app/customer/page.tsx`).
2. Toggle the past **womens** purchase between 0 and 1 and watch the calibrated uplift, the gauge, the persona and the reasons change live. Say: "This is the slide-6 finding, live: past womens buyers are worth e-mailing."
3. Optional: type an out-of-range value (for example a very large recency) to show the warning (screenshot `reports/screenshots/web/08_customer_out_of_range.png`).

### Part D: offline (30 seconds)

1. Turn off Wi-Fi.
2. Reload `/plan` and click "Try with sample data" again. It still works: the font is self-hosted and nothing calls the internet; `web/tests/e2e/offline.spec.ts` fails if any page requests a non-localhost URL (source: README.md section 2c "Offline").
3. Optional: open `http://localhost:8000/docs` (Swagger UI served from `api/static/swagger/`).
4. Turn Wi-Fi back on.

### Closing line

"The model finds the right customers where the effect varies; the measured card tells you whether targeting is worth it at your cost. At ₹5 it isn't; at ₹26 it clearly is."

## 5. Backup plan

### If you have no working laptop at all

Show the screenshots. They were made by automated browser runs (`tests/browser_qa.py` for Streamlit, `web/tests/e2e/screenshots.spec.ts` for the product).

| Part of the demo | Screenshot |
|---|---|
| Streamlit landing | reports/screenshots/00_landing.png |
| /story steps 1 to 5 | reports/screenshots/01_story_step1.png to 05_story_step5.png |
| /story-persona | reports/screenshots/06_story_persona.png |
| glossary, tooltip | reports/screenshots/07_glossary.png, 14_story_tooltip.png |
| analyst pages | reports/screenshots/08_analyst_explorer.png to 13_analyst_persona_csv_upload.png |
| product landing | reports/screenshots/web/01_landing.png |
| /plan empty, with sample, row reasons, laptop width | reports/screenshots/web/02_plan_empty.png, 03_plan_sample.png, 04_plan_row_reasons.png, 05_plan_laptop_1280.png |
| bad CSV handling | reports/screenshots/web/06_plan_bad_csv.png |
| /customer, out-of-range warning | reports/screenshots/web/07_customer.png, 08_customer_out_of_range.png |
| /about | reports/screenshots/web/09_about.png |
| API-down banner | reports/screenshots/web/10_api_down.png |

PLAN.md section 10 also planned a 2-minute screen recording of the demo. No recording is in the repo: UNKNOWN whether one exists (it would be a video file outside `reports/`). Record one during rehearsal and keep it on the desktop and a USB stick.

### If the API will not start

Work down this list. Each step takes under a minute.

1. **Port busy.** `scripts/dev.sh` stops with "port 8000 is already in use". Run `lsof -nP -iTCP:8000 -sTCP:LISTEN`, stop that process, start again. Same for 3000 and 8501.
2. **See the real error.** Start the API alone: `.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000` (the same command `scripts/dev.sh` runs). Read the traceback.
3. **Models missing** (for example on a fresh clone, where `models/` is not in git). Restore them from the local bundle: `MODELS_URL=./dist/uplift-models-v1.tar.gz scripts/fetch_models.sh`. It checks the sha256 against `scripts/uplift-models-v1.sha256` and the per-file manifest, and refuses to overwrite existing files without `--force` (source: README.md section 2d). The bundle holds 134 files including the manifest, 6,179,392 bytes.
4. **Wrong Python.** The venv must be native arm64 Python 3.11 (README.md section 1). Check with `.venv/bin/python -c "import platform; print(platform.machine())"`.
5. **Still broken.** The web UI shows "The planning service is not running." (screenshot 10_api_down.png). Say so calmly, switch to Streamlit (`streamlit run app/streamlit_app.py`), which does not need the API, and show the product through its screenshots.

### If the web app will not build

- `next build` needs the internet once. If you are offline and never built, use `scripts/dev.sh` without `--prod`, or go to screenshots.
- Node must be 20 or newer (`scripts/dev.sh` checks this).

### If Streamlit fails

- Its persona pages need only the bundle, but the other pages need the full pipeline outputs (README.md section 2d). On a machine without them, use screenshots 00 to 14.

## 6. Rehearsal checklist

- [ ] Say the 30-second pitch in under 35 seconds, three times.
- [ ] Run the full demo once with Wi-Fi off from step 2 of Part B.
- [ ] Time the 15 slides: target 10 minutes, hard stop 12.
- [ ] For every slide, point at its source file without looking it up.
- [ ] Practise the three traps in "Viva traps" below out loud.
- [ ] Read [Chapter 16](16_viva_bank.md) Hostile section the night before.

## In 3 sentences

The talk has one story: uplift modelling beats a response model on the Hillstrom Womens e-mail because the e-mail's effect truly varies, it does not win on the Mens e-mail or Criteo, and at ₹5 an e-mail it is still best to e-mail everyone. Fifteen slides carry that story, each with one number and its source file, and the demo shows it twice: in the /story walkthrough and in the planner at ₹5 then ₹26, where the model and the held-out measured card agree. The backup plan is screenshots of every route, the local model bundle with a checksum, and a clear order for fixing a failed API start.

## Viva traps

1. **"Your planner says ₹1,652 profit but the measured card says ₹7,094. Which is right?"** Both, for different things. ₹1,652 is the model's estimate for the 200 uploaded demo customers; ₹7,094 is the measured test profit per 1,000 customers in the held-out experiment. They are on different scales and should not be compared directly.
2. **"At ₹26 the screen shows uplift ahead by ₹51,351, your slide says ₹50,369. Which is it?"** The screen shows the difference of the mean profits across 30 splits; the slide is the mean of each split's advantage over the better of blanket and naive (`src/simulate.py:crossover`). The two summaries differ slightly; the slide's is the stricter one.
3. **"Your demo customers were in the training data."** For 29 of the 30 models, mostly yes; the seed-42 model never saw them. The UI says so. The demo shows the tool; the evidence is the 30-split test on held-out rows.

## Self-test

1. Without notes, give the 30-second pitch and name the file behind each of its two numbers.
2. During the demo the API will not start. List, in order, the first three things you do and the exact command for each.
3. Which slide replaced PLAN.md's "EDA" slide, what number does it show, and why is it the strongest causal evidence in the deck?
