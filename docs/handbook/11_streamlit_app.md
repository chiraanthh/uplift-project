# 11. The Streamlit evidence app

The Streamlit app is the **evidence app**: it shows the statistics, the tables and the charts behind every
claim, plus a 5-step walkthrough written for an examiner. It is separate from the product UI for marketers
([Chapter 12](12_product_ui.md)). This chapter goes through every route, what it reads, what you can click,
and then gives a speaking script for the 5-step story.

---

## 1. How the app is built

**Intuition.** A museum: the pipeline built the exhibits (tables and charts in `reports/`), and the app is
the building with signposted rooms. The app never makes new exhibits; it only displays them.

**Definition.** One Streamlit app with several URL routes, using `st.navigation` and `st.Page(..., url_path=...)`.
The router is `app/streamlit_app.py`. Every route is a short file in `app/routes/`; the five analyst pages
call a `render()` function in `app/views/` (logic kept from the earlier 5-page app); shared loaders, charts
and plain-language text live in `app/components/`.

```mermaid
flowchart LR
    R["app/streamlit_app.py<br/>st.navigation router"] --> L["/ landing"]
    R --> ST["/story (steps 1-5)"]
    R --> SP["/story-persona"]
    R --> G["/glossary"]
    R --> AE["/analyst-explorer"]
    R --> AC["/analyst-comparison"]
    R --> AP["/analyst-planner"]
    R --> APE["/analyst-persona"]
    R --> AS["/analyst-segments"]
    ST --> C1["components/data.py:story_numbers<br/>reads reports/tables"]
    SP --> SC["api/scoring.py<br/>30-seed mean + calibration"]
    APE --> SC
    AC --> V["views/comparison.py"]
    AP --> V2["views/planner.py<br/>+ src/simulate.py functions"]
```

What happens on every page load (`app/streamlit_app.py`):

1. `st.set_page_config(layout="wide")`.
2. The router builds three sidebar groups: "" (Home), "Examiner" (Walkthrough, Try a customer, Glossary),
   "Analyst" (five pages).
3. A blue banner shows `ASSUMPTION_NOTE`: "Rupee values are assumptions. Data is international (US/EU)."
4. `app/views/common.py:missing_outputs` checks that the required files exist: nine tables
   (`reports/tables/master_results.csv`, `reports/tables/vs_naive.csv`, `reports/tables/overlap.csv`, `reports/tables/dataset_stats.json`, `reports/tables/profit_curves.csv`,
   `reports/tables/sim_assumptions.json`, `reports/tables/segment_uplift.csv`, `reports/tables/segment_heterogeneity.csv`, `reports/tables/persona_thresholds.json`),
   the seed-42 prediction file of each dataset, and the Hillstrom B surrogate
   `models/explain/hillstrom_b_visit_surrogate.joblib`. If anything is missing it shows a red error listing the
   files and stops, instead of crashing halfway through a chart.
5. The chosen page runs.

Two Streamlit caching tools are used:

| tool | used for | why |
|---|---|---|
| `st.cache_data` | tables, JSON, predictions (`app/views/common.py:load_table`, `app/views/common.py:load_json`, `app/views/common.py:load_predictions`) | reading a CSV once per session instead of on every slider move |
| `st.cache_resource` | the scorer (`app/views/persona.py:_ensemble`) | the 60 seed models are loaded once per server, not copied per user |

---

## 2. Every route

### 2.1 `/` landing (`app/routes/landing.py`)

![Landing](../../reports/screenshots/00_landing.png)

- **Shows:** title "Uplift targeting: who is worth e-mailing?", one sentence, and two bordered cards:
  *Examiner walkthrough* (links to `/story?step=1`, `/story-persona`, `/glossary`) and *Analyst dashboard*
  (links to explorer, comparison, planner).
- **Reads:** nothing.
- **Widgets:** `st.page_link` links only.

### 2.2 `/story` the examiner walkthrough (`app/routes/story.py`)

Five steps, one chart and two plain sentences each, deep-linkable as `/story?step=1` to `?step=5`. Details
and a speaking script are in section 3 below.

- **Reads:** everything through `app/components/data.py:story_numbers`, which loads
  `reports/tables/hillstrom_b_ate.csv`, `reports/tables/segment_uplift.csv`, `reports/tables/segment_heterogeneity.csv`, `reports/tables/vs_naive_30seed.csv`,
  `reports/tables/master_results_30seed.csv`, `reports/tables/cost_crossover.csv`, `reports/tables/sim_assumptions.json`, `reports/tables/persona_thresholds.json`; step 5
  also uses `app/components/data.py:cost_curves`, which reads `reports/tables/cost_curve_by_seed.csv`.
- **Widgets:** Back / Next buttons (they set `st.query_params["step"]` and rerun), progress dots, a "See full
  analysis" link per step, jargon tooltips (`help=` text from the glossary), and on step 5 a cost slider.
- **Safety:** `app/routes/story.py:current_step` clamps the step to 1-5 and falls back to 1 for a non-number
  (tested in `tests/test_app.py`).
- **Design rule** (docstring): every number is read from a table, never typed into the page. That is
  checked by `test_story_numbers_come_from_tables` in `tests/test_app.py`.

### 2.3 `/story-persona` "Who is this customer?" (`app/routes/story_persona.py`)

![Story persona](../../reports/screenshots/06_story_persona.png)

- **Shows:** a big coloured label (Persuadable, Persuadable (high base), Sure thing, Lost cause, Sleeping dog),
  one line of advice (`app/components/plain.py` `ADVICE`), three plain reasons ("Customer bought womens
  clothing last year → the e-mail helps more (+x percentage points)"), and an expander explaining the
  thresholds.
- **Widgets:** three toggles (bought womens, bought mens, new customer), a recency slider 1-12 months
  (default 2), a "$ spent last year" number input (default 600), area and channel select boxes (defaults
  Suburban and Web; "Surburban" in the data is displayed as "Suburban").
- **Scoring:** `app/views/persona.py:_ensemble`, which returns the shared scorer
  `api/scoring.py:get_ensemble`. So this page uses **the mean of the 30 Hillstrom B seed S-learners,
  calibrated to measured uplift**, exactly like the product API. The page caption says so.
- **Reads:** `reports/tables/persona_thresholds.json` for the expander; the models through `api/scoring.py:Ensemble`.

Worked example (real, computed with `api/scoring.py:Ensemble.score_frame` on the page defaults: womens = 1,
mens = 0, newbie = 0, recency 2, history 600, Suburban, Web):

| quantity | value |
|---|---|
| raw 30-model mean uplift | +5.91 pp |
| calibrated uplift | +7.30 pp |
| spread (std across 30 models) | 1.19 pp |
| baseline P(visit, no e-mail) | 17.9% |
| label | Persuadable (high base) |

Why that label: calibrated uplift 7.30 pp ≥ 5.11 pp (the "high effect" threshold, `uplift_median_nonneg`
0.0511 in `reports/tables/persona_thresholds.json`), and baseline 17.9% ≥ 10.7% (`baseline_median` 0.1065).
High effect + high base = Persuadable (high base).

### 2.4 `/glossary` (`app/routes/glossary.py`)

![Glossary](../../reports/screenshots/07_glossary.png)

- **Shows:** ten terms, one line each, from `app/components/plain.py` (`GLOSSARY`): Uplift, Treated /
  control, Randomised experiment, Naive response model, S-learner / T-learner, Causal forest, Qini
  coefficient, Confidence interval (CI), Holm correction, Crossover cost. The same text is reused as the
  tooltips on `/story` (`TERMS = dict(GLOSSARY)`).
- **Reads:** nothing. **Widgets:** one link back to the walkthrough. Tested: `test_glossary_has_ten_terms`.

### 2.5 `/analyst-explorer` dataset explorer (`app/views/explorer.py:render`)

![Explorer](../../reports/screenshots/08_analyst_explorer.png)

- **Shows:** four metric tiles (rows, columns, treatment share, test rows per split), the table of outcome
  rates by arm with raw uplift and 95% CI, a horizontal bar chart of the standardised mean difference (SMD)
  per feature with dashed ±0.1 lines, a caption ("all features balanced, consistent with randomisation" when
  the largest |SMD| is below 0.1), and a preview of the first 10 processed rows.
- **Reads:** `reports/tables/dataset_stats.json`, `reports/tables/seed_results.csv` (test-row count of seed 42), `<dataset>_ate.csv`,
  `<dataset>_smd.csv`, and the first 10 rows of `data/processed/<dataset>.parquet`.
- **Widgets:** the sidebar dataset select box (`app/components/data.py:dataset_selector`, default
  Hillstrom A) and the preview expander.

### 2.6 `/analyst-comparison` model comparison (`app/views/comparison.py:render`)

![Comparison](../../reports/screenshots/09_analyst_comparison.png)

- **Shows, top to bottom:**
  1. Qini curves of every chosen model with bootstrap 95% bands on the seed-42 test set, plus the dashed
     random line.
  2. For Hillstrom, a green box "Pre-registered 30-seed verdicts", then the 30-seed mean ± std table
     (Qini, AUUC, uplift@10/20/30%) and the vs-naive table with badges (🟢 significant, 🟡 marginal, ⚪ noise,
     and the red/orange "worse" versions), wins, mean difference, 95% CI, raw and Holm p. The 5-seed tables
     are in a "History" expander. For Criteo, only the 5-seed tables, with a note that Criteo was not
     extended because one seed takes about 25 minutes.
  3. **Hillstrom B only: the calibration plot** (`app/views/comparison.py:_calibration`): grey dots = one
     decile of one split (300 points), red dots = decile means over splits, purple line = the isotonic map
     the product planner uses, black diagonal = perfect calibration. The caption reads the fit from
     `reports/tables/uplift_calibration_summary.json`: measured = 1.00 × predicted +0.36 pp, per-split slopes 0.72 to 1.38,
     mean predicted 4.20 pp vs measured 4.54 pp.
  4. Rank overlap: Spearman ρ between naive and uplift scores, top-10% overlap, mean ΔQini (5 seeds), and a
     scatter of 5,000 seed-42 test customers coloured by arm.
- **Reads:** `qini_bands_<dataset>_<outcome>.csv`, `reports/tables/master_results_30seed.csv`, `reports/tables/vs_naive_30seed.csv`,
  `reports/tables/master_results.csv`, `reports/tables/vs_naive.csv`, `reports/tables/uplift_calibration.csv`, `reports/tables/uplift_calibration_summary.json`,
  `reports/tables/overlap.csv`, and the seed-42 predictions parquet.
- **Widgets:** dataset (sidebar), outcome select box, "Models on the chart" multiselect, the History
  expander, the overlap model select box.

Note on the screenshot: `09_analyst_comparison.png` was taken with the default dataset, Hillstrom A, so the
calibration plot (Hillstrom B only) is not in it. The same plot as a static image is
`reports/figures/uplift_calibration_hillstrom_b.png`, written by `api/calibration.py:plot`:

![Calibration figure](../../reports/figures/uplift_calibration_hillstrom_b.png)

### 2.7 `/analyst-planner` campaign planner (`app/views/planner.py:render`)

![Planner](../../reports/screenshots/10_analyst_planner.png)

- **Shows:**
  1. Metric tiles: mean test profit at the chosen budget for every strategy, with the difference vs random.
  2. Test profit vs budget curve per strategy with 10th-90th percentile bands over splits; a dot at each
     strategy's validation-chosen budget (only for strategies whose budget is "stable"); "(budget unstable)"
     in the legend otherwise.
  3. "Plans chosen on validation, scored on test": contact everyone, naive with its validation-chosen budget,
     best uplift plan (model and budget chosen on validation), and which uplift model each split chose. A
     warning appears when every uplift model's budget is unstable.
  4. A summary table, including a `superseded*` column with the old Phase 6 test-chosen budget (kept for
     reference only, marked optimistic).
  5. The cost crossover chart: profit vs cost per contact for the three plans, with the crossover line and a
     "your cost" line, and a caption with the window and peak advantage.
  6. A download button for a target list of the top budget% of seed-42 test customers.
- **Reads:** `reports/tables/sim_assumptions.json`, `reports/tables/profit_curves.csv`; it **recomputes** profits live with functions from
  `src/simulate.py` (`src/simulate.py:summarise`, `src/simulate.py:add_profit`,
  `src/simulate.py:plans_at_cost`, `src/simulate.py:cost_curve`, `src/simulate.py:crossover`,
  `src/simulate.py:target_list`). `reports/tables/profit_curves.csv` stores incremental outcomes, which do not depend on
  rupees, so moving a slider re-prices them and redoes the validation budget choice. Nothing on this page
  looks at test rows to pick a budget (docstring of `app/views/planner.py`).
- **Widgets:** dataset (sidebar, default Hillstrom B on this page), for Criteo a radio "rank with models
  trained on visit / conversion", a budget slider 1-100% (default 20), a value-per-outcome number input
  (default ₹548 for Hillstrom B), a cost-per-contact number input (default ₹5 e-mail, ₹0.2 for Criteo), a
  strategies multiselect, a list-strategy select box (default S-learner) and the download button.

A bug fixed here (session notes): Streamlit keeps a widget's value per *key*. With one shared key, the
Hillstrom cost of ₹5 carried over when you switched to Criteo, whose default is ₹0.2. The fix is the
per-dataset keys `plan_value_<dataset>` and `plan_cost_<dataset>` (comment in the code).

### 2.8 `/analyst-persona` customer persona tool (`app/views/persona.py:render`)

![Analyst persona](../../reports/screenshots/11_analyst_persona.png)

- **Shows:** an expanded box with the label rules (from `reports/tables/persona_thresholds.json`), a form, three metric
  tiles (calibrated uplift with the raw mean and spread in the tooltip, baseline P(visit | no e-mail),
  persona), a coloured label with the suggestion, three SHAP reasons with their pp effects, and a note that
  `history_segment` is derived from `history`.
- **CSV upload:** "Or score a CSV of customers" accepts a file with the columns recency, history, mens,
  womens, newbie, zip_code, channel; shows a table with calibrated and raw uplift, label and action; offers
  "Download scored CSV" (personas_scored.csv) with extra columns (spread, baseline, naive probability,
  three reasons). Screenshot of an upload:

![Persona CSV upload](../../reports/screenshots/13_analyst_persona_csv_upload.png)

- **Scoring:** `api/scoring.py:Ensemble.score_frame`, the same function the API uses
  (section 4 below). Reasons come from SHAP on the seed-42 surrogate, R² 0.998 against that seed's model
  (source: `ens.bundle["r2_test"]`, the same 0.998 printed in README section 5).
- **Widgets:** recency slider, history number input, area and channel select boxes, three checkboxes,
  file uploader, download button.

### 2.9 `/analyst-segments` segment insights (`app/views/segments.py:render`)

![Segments](../../reports/screenshots/12_analyst_segments.png)

- **Shows:** model-free uplift per segment (treated rate minus control rate, all rows) with 95% CI error
  bars; a green box naming the variables whose segments differ after Holm (Cochran's Q), or a blue box "No
  detectable heterogeneity" (Hillstrom A); a warning that conversion rests on few buyers; the heterogeneity
  table; for Hillstrom B / visit the two driver images (SHAP bar chart and causal-forest importance); and the
  rank-overlap table for every dataset with 5-seed badges plus a generated sentence about the 30-seed
  Hillstrom B verdict.
- **Reads:** `reports/tables/segment_uplift.csv`, `reports/tables/segment_heterogeneity.csv`, `reports/tables/overlap.csv`, `reports/tables/vs_naive_30seed.csv` (or
  `reports/tables/vs_naive.csv`), `reports/figures/shap_bar_hillstrom_b.png`, `reports/figures/cf_importance_hillstrom_b.png`.
- **Widgets:** experiment select box (Hillstrom A or B, default B) and outcome select box (visit,
  conversion).

### 2.10 The tooltip screenshot

`14_story_tooltip.png` is the browser QA's proof that hovering a jargon term on `/story` shows its glossary
text (`tests/browser_qa.py`):

![Tooltip](../../reports/screenshots/14_story_tooltip.png)

---

## 3. The examiner story, step by step, with a speaking script

The story follows **Hillstrom B / visit**, the pre-registered headline (`STORY_KEY = "hillstrom_b"` in
`app/components/data.py`). Open `http://localhost:8501/story?step=1`. Each script is about 30-45 seconds.
Numbers in brackets are what the page shows and where they come from.

### Step 1: The problem

![Step 1](../../reports/screenshots/01_story_step1.png)

**On screen.** Two sentences and four cards: Persuadable 49.8%, Sure thing 21.6%, Lost cause 28.2%, Sleeping
dog 0.4% "of test customers (Hillstrom B model)". The Persuadable card adds the two persuadable groups:
21.8% + 28.0% = 49.8% (source: `reports/tables/persona_thresholds.json`, `shares`, seed-42 S-learner on the
8,539 seed-42 test customers).

**Script.**
"A shop can e-mail every customer, but some would visit anyway and some never will, so part of the budget
is wasted. A normal response model ranks people by how likely they are to visit. I want something
different: who visits *because* of the e-mail. That difference is called uplift. It splits customers into
four kinds: persuadables, who come only if e-mailed; sure things, who come anyway; lost causes, who never
come; and sleeping dogs, whom the e-mail puts off. On the women's e-mail experiment my model puts about
half of the test customers in the persuadable groups and almost nobody, 0.4%, in sleeping dogs."

**If asked.** "Are these shares measured?" No: they are model labels from the seed-42 model's raw scores
with median thresholds ([Chapter 9](09_explanations.md)). Note that the persona pages now label with the
*calibrated* 30-model mean, which on the same 8,539 customers gives a different mix (for example Sleeping
dog 1.1%; computed by `api/engine.py:Engine.meta`, field `personas.shares_reference`). The story step still
shows the seed-42 shares from `reports/tables/persona_thresholds.json`.

### Step 2: The experiment

![Step 2](../../reports/screenshots/02_story_step2.png)

**On screen.** "In Hillstrom B, 21,387 customers got the Womens e-mail and 21,306 got nothing, chosen by a
coin flip." "15.1% of e-mailed customers visited the website vs 10.6% without it: the e-mail added +4.5
percentage points on average (95% CI +3.9 to +5.2)." A two-bar chart with 95% CI whiskers. (source:
`reports/tables/hillstrom_b_ate.csv`, visit row: treated_mean 0.1514, control_mean 0.1062, ate 0.0452,
ci95 0.0389 to 0.0516.)

**Script.**
"The data is a real randomised experiment. A US retailer flipped a coin for each customer: about 21,000 got
the women's e-mail and about 21,000 got nothing. Because of the coin flip, the two groups differ only by the
e-mail, so the gap in visit rates is the e-mail's causal effect: 15.1% against 10.6%, so plus 4.5
percentage points on average, and the confidence interval is far from zero. That is the *average*. The
question for targeting is whether the effect is the same for everyone."

**If asked.** "How do you know the coin flip worked?" The dataset explorer shows the SMD check: every
feature is balanced (|SMD| < 0.1), see [Chapter 3](03_data.md).

### Step 3: The finding

![Step 3](../../reports/screenshots/03_story_step3.png)

**On screen.** "For customers who bought womens clothing last year the e-mail adds +7.3 percentage points
(CI +6.4 to +8.2); for everyone else only +1.1 percentage points (CI +0.2 to +2.0)." "The gap is very
unlikely to be chance (Holm-corrected p = 2e-21), so who you e-mail matters." (source:
`reports/tables/segment_uplift.csv`, Hillstrom B / visit / womens levels 1 and 0;
`reports/tables/segment_heterogeneity.csv`, womens p_holm 1.98e-21.)

**Script.**
"Before any machine learning, I split the experiment by one simple attribute: did the customer buy women's
clothing last year? For those who did, the e-mail adds 7.3 points; for the rest, 1.1 points. These are
measured straight from the randomised data, no model involved. A heterogeneity test across seven variables,
corrected with Holm for testing several at once, says this gap is essentially impossible by chance. So the
effect really differs between customers, and that is exactly the situation in which uplift targeting can
pay."

**If asked.** "Is womens the only variable?" No: `mens` is also significant after Holm (p_holm 6.0e-15 in
the same table); the other five are not. The story shows the strongest one.

### Step 4: The models

![Step 4](../../reports/screenshots/04_story_step4.png)

**On screen.** "On 30 fresh train/test splits the S-learner ranked persuadable customers better than the
naive model in 30 of 30." "After correcting for testing 5 uplift models at once the gain stays significant
(p = 0.001); verdict: 🟢 significant ▲ better." Chart: Qini of naive 0.017 ± 0.015 vs S-learner 0.066 ± 0.017.
Caption with the other four models, all significant. (source: `reports/tables/vs_naive_30seed.csv`,
Hillstrom B / visit / slearner: wins 30, p_holm 0.00139, holm_family_size 5;
`reports/tables/master_results_30seed.csv`: naive 0.0171 ± 0.0153, slearner 0.0661 ± 0.0169.)

**Script.**
"Then I asked: can a model find those persuadable customers for people we have not seen? I compared a naive
model, which predicts who visits, with five uplift models. The score is the Qini coefficient: how much
extra response you collect by contacting people in the model's order, zero for random. I retrained and
tested on 30 different random splits, a design I pre-registered before running the extra 25 seeds. The
S-learner beat the naive model on all 30 splits. Because I tested five uplift models, I applied the Holm
correction; the result is still significant at p of about 0.001. All five uplift models are significantly
better than naive here."

**If asked.** "Why 30 seeds and not 5?" With 5 seeds the same result was only marginal after Holm
(README section 5: 5-seed Hillstrom B visit, p Holm 0.0519); the 30-seed extension was pre-registered and
disclosed as an extension after an interim look ([Chapter 7](07_statistics.md)).

### Step 5: The money

![Step 5](../../reports/screenshots/05_story_step5.png)

**On screen.** A slider "Cost of sending one e-mail (₹, assumption)" from ₹1 to ₹50, default ₹5. At ₹5: "the
best plan is e-mail everyone (₹169,813 per campaign of ~8.5K customers)", three tiles E-mail everyone
₹169,813, Naive model's best plan ₹168,066, Uplift model's best plan ₹162,031, and "Uplift targeting wins when
an e-mail costs between ₹10 and ₹45". A chart of profit vs cost for the three plans with 10th-90th
percentile bands, a shaded "uplift wins" window, and a dotted "your cost" line. (source:
`reports/tables/cost_curve_by_seed.csv`, Hillstrom B / visit, means over 30 splits at cost 5;
`reports/tables/cost_crossover.csv`: crossover_cost_mean_curve 10, ahead_window_end 45.)

**Script.**
"Finally, money. Rupee values are assumptions: a visit is worth about ₹548, and I vary the cost of one
e-mail. Each plan's budget is chosen on validation customers and scored on test customers it never saw. At
₹5 an e-mail is almost free, so e-mailing everyone wins: ₹169,813 per test group, against ₹162,031 for the
uplift plan. Move the slider to ₹26 and the picture flips: e-mailing everyone loses money, about minus
₹9,500, naive makes about ₹9,200 and the uplift plan about ₹60,600. Uplift targeting is the best plan between
₹10 and ₹45 per e-mail. So my conclusion is not 'uplift always wins'. It is: when contacts are cheap, send to
everyone; when they cost something, target by uplift."

(Numbers at ₹26 from `reports/tables/cost_curve_by_seed.csv`: blanket mean -9,506, naive_best 9,225,
uplift_best 60,576.)

**If asked.** "Why is the peak advantage ₹50,369 and not 60,576 - 9,225 = ₹51,351?" Because
`peak_advantage_mean` in `reports/tables/cost_crossover.csv` is the mean of each split's advantage over the better of the
other two plans *in that split*; the difference of means is a different average. "Why ₹548 a visit?"
Control-arm spend per visit on seed-42 training rows, $6.45, × ₹85/$ (`reports/tables/sim_assumptions.json`).

### Story flow

```mermaid
flowchart LR
    S1["1 Problem<br/>4 customer types"] --> S2["2 Experiment<br/>+4.5 pp average"]
    S2 --> S3["3 Finding<br/>+7.3 pp vs +1.1 pp"]
    S3 --> S4["4 Models<br/>30/30 wins, Holm p 0.001"]
    S4 --> S5["5 Money<br/>uplift wins at ₹10 to ₹45"]
    S1 -.-> A1["analyst persona"]
    S2 -.-> A2["dataset explorer"]
    S3 -.-> A3["segment insights"]
    S4 -.-> A4["model comparison"]
    S5 -.-> A5["campaign planner"]
```

The dotted arrows are the "See full analysis" links (`FULL` in `app/routes/story.py`), so an examiner who
doubts a number can jump straight to the full table.

---

## 4. Persona pages now use the product's scorer

**Intuition.** Two shop counters that must quote the same price. If the evidence app and the product app
labelled the same customer differently, an examiner would rightly stop trusting both.

**What changed** (session notes, decision 18; uncommitted, see [Chapter 4](04_engineering.md)). Before,
the persona pages scored with the single seed-42 S-learner. Now `/story-persona` and `/analyst-persona` both
call `api/scoring.py:get_ensemble`, the one scoring source for the API too:

| quantity | definition | code |
|---|---|---|
| raw uplift | mean over the 30 seeds of f(x, 1) - f(x, 0) | `api/scoring.py:Ensemble.score_arrays` |
| spread | standard deviation (ddof 1) of the 30 raw uplifts | same |
| calibrated uplift | raw uplift through the isotonic map from held-out rows | `api/scoring.py:Ensemble.calibrate` |
| baseline | mean over 30 seeds of f(x, 0) = P(visit, no e-mail) | same |
| label | `src/explain.py:persona_label` on calibrated uplift and baseline | `api/scoring.py:Ensemble.label` |
| reasons | top-3 SHAP of the seed-42 surrogate | `api/scoring.py:Ensemble.reasons` |

Why calibrated for the label: raw negative predictions were measured at about +1.2 pp
(`bottom_decile_measured` 0.0121 vs predicted 0.0008 in `reports/tables/uplift_calibration_summary.json`),
so calling them "sleeping dogs" on the raw scale was misleading ([Chapter 12](12_product_ui.md)).

Parity is tested: `test_streamlit_and_api_share_one_scorer` and
`test_same_customer_same_label_in_streamlit_and_api` (3 customers) in `tests/test_app.py`.

One honest caveat. The thresholds (5.11 pp, 10.7%) were set on the seed-42 model's *raw* scores, and are
now applied to the *calibrated* 30-model mean. Both persona pages say so ("Thresholds were set on the
seed-42 model's raw scores"). Another: the Streamlit form lets you switch off both "bought womens" and
"bought mens"; that combination never occurs in the training data. The API flags it (`mens+womens` in
`api/validation.py:out_of_range`), but the Streamlit pages do not show a warning. Toy check: the page
defaults with womens switched off (mens 0, womens 0) score Sure thing, +1.11 pp calibrated, from a
combination the models never saw.

---

## 5. Tests for the app

- `tests/test_app.py` (25 cases) uses `streamlit.testing.v1.AppTest` to run each page headlessly: every route
  loads with the banner, each story step deep link works, Next/Back work, story numbers match the tables,
  planner sliders update live, planner defaults (Hillstrom B, S-learner, 20%, ₹5), glossary has ten terms,
  and the persona parity tests above.
- `tests/browser_qa.py` drives a real Chromium against the running app and produced the 15 screenshots used
  in this chapter, with 0 failures at the last run (`logs/browser_qa.out`).

---

## In 3 sentences

The Streamlit app is a read-only evidence app with nine routes: a landing page, a 5-step examiner story, a
"try a customer" page, a glossary, and five analyst pages for data, model comparison (including the
calibration plot for Hillstrom B), planning, personas and segments. Every number it shows is read from
`reports/tables/` (the story through `story_numbers`), and the planner re-prices stored incremental outcomes
with the same `src/simulate.py` functions, so budgets are always chosen on validation rows. The two persona
pages now score through `api/scoring.py` (30-seed mean, calibrated), so a customer gets the same label in
Streamlit and in the product API.

## Viva traps

1. **"Does the app retrain or choose anything on test data when I move a slider?"** No. It reads
   `reports/tables/profit_curves.csv` (incremental outcomes per split, part, strategy and budget) and re-runs the
   validation budget choice with `src/simulate.py:plans_at_cost`; test rows only provide the reported profit.
2. **"Step 5 says e-mailing everyone is best at ₹5. Doesn't that mean your uplift model failed?"** No. The
   ranking is significantly better (step 4), but when an e-mail costs ₹5 and a visit is worth about ₹548,
   contacting a customer pays even at a very small uplift, so the best budget is nearly everyone. Targeting
   pays from ₹10 to ₹45 per e-mail (`reports/tables/cost_crossover.csv`).
3. **"Step 1 says 0.4% sleeping dogs, the product says more. Which is right?"** Both are model labels on the
   same 8,539 customers with different scores: step 1 uses seed-42 raw scores (`reports/tables/persona_thresholds.json`);
   the persona pages use the calibrated 30-model mean (1.1% sleeping dogs, `/meta`). Neither is a measured
   share; individual uplift is never observed.
4. **"Why two apps?"** Streamlit is good for statistics pages but not for a polished product with a fast
   browser-side planner; keeping them separate left the evidence app unchanged
   ([Chapter 12](12_product_ui.md)).

## Self-test

1. Which tables does `story_numbers()` read, and which step uses `reports/tables/cost_curve_by_seed.csv`?
2. A customer has calibrated uplift +4.0 pp and baseline 12%. Using `reports/tables/persona_thresholds.json`, what label
   does the persona page give, and why?
3. Why do the planner's cost and value inputs have the dataset name in their widget key?
