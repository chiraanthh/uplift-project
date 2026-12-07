# 12. The product UI: FastAPI + Next.js

The Streamlit app ([Chapter 11](11_streamlit_app.md)) proves the claims. This chapter is about the second
front end, built for the **use case**: an Indian retailer planning an e-mail campaign uploads its customers,
sets a budget, a cost per e-mail and a value per visit, and downloads who to e-mail. It covers the
architecture, every API endpoint, the scoring path, calibration, validation, the plan maths and its
browser twin, the measured held-out card, performance, the offline demo, the model bundle, the four web pages
and the honest limits.

Scope (README section 2c): **Hillstrom B (Womens e-mail vs no e-mail), outcome visit.** Criteo is excluded
because its 12 features are anonymised (f0 to f11), so nobody could fill in a customer form or read the
reasons (`/meta`, field `excluded`).

Status: all of `api/`, `web/` and `scripts/` are **uncommitted** (see [Chapter 4](04_engineering.md)).

---

## 1. Architecture

**Intuition.** A restaurant. The browser is the dining room (Next.js on port 3000), the API is the kitchen
(FastAPI on port 8000), the model files are the pantry, and the Streamlit app (port 8501) is the inspection
report pinned by the door.

```mermaid
flowchart LR
    subgraph Browser["Browser"]
        W["Next.js :3000<br/>/ /plan /customer /about<br/>lib/plan.ts (slider maths)"]
    end
    subgraph API["FastAPI :8000 (api/)"]
        M["main.py<br/>endpoints, CORS, size limits"]
        E["engine.py<br/>columnar /score, sample pool, /meta"]
        SC["scoring.py<br/>ONE scoring source"]
        V["validation.py"]
        P["planning.py<br/>reference plan maths"]
        M --> V
        M --> E
        M --> P
        E --> SC
    end
    subgraph Files["Files on disk"]
        MOD["models/s42..s71/hillstrom_b/<br/>visit/slearner, naive, encoder"]
        SUR["models/explain/<br/>hillstrom_b_visit_surrogate.joblib"]
        TAB["reports/tables/<br/>uplift_calibration*, evidence tables"]
        DAT["data/processed/hillstrom_b.parquet<br/>+ split files"]
    end
    ST["Streamlit :8501 (app/)<br/>persona pages"]
    W -- "JSON over HTTP" --> M
    SC --> MOD
    SC --> SUR
    SC --> TAB
    E --> DAT
    E --> TAB
    ST --> SC
    W -. "See the evidence link" .-> ST
```

The key design choice is the line from Streamlit to `api/scoring.py`: both apps import the same scorer, so a
customer gets the same numbers in both (tested in `tests/test_app.py`).

How the pieces start: `scripts/dev.sh` launches all three ([Chapter 4](04_engineering.md)). The API loads
every model once at startup in a FastAPI `lifespan` hook (`api/main.py:lifespan` creates
`api/engine.py:Engine`), so the first request is not slow. Scoring endpoints are plain `def` functions, which
FastAPI runs in a thread pool, so `/health` stays responsive during a big upload (docstring of `api/main.py`).

---

## 2. Why FastAPI + Next.js instead of more Streamlit

| need | Streamlit | FastAPI + Next.js |
|---|---|---|
| move a budget slider over 50,000 customers instantly | every widget change reruns the whole Python script on the server | the maths runs in the browser (`web/lib/plan.ts`), about 22 ms per step (section 8) |
| a clean, branded product page (layout, fonts, tables with expandable rows) | limited layout control | full control (Tailwind, shadcn components, Recharts) |
| a documented, testable interface other tools could call | none | OpenAPI schema, Swagger UI at `/docs`, typed client generated from it |
| row-level validation messages for an uploaded file | possible but ad hoc | typed request/response models (`api/schemas.py`) |
| keep the evidence app stable | adding product features would change it | evidence app unchanged; only its persona pages switched scorer |

The planning-stage decision was: Streamlit = evidence and statistics app with an examiner route; a separate
FastAPI + Next.js product for the use case (session notes, decision 13). The cost of the choice: two
languages and a parity problem (the plan maths exists in Python *and* TypeScript), solved in section 7.

---

## 3. Every endpoint

Source: `api/main.py`, response models in `api/schemas.py`. The API is titled "Uplift campaign planner API",
version 2.0.0.

| method and path | input | output (schema) | limits and errors |
|---|---|---|---|
| `GET /health` | none | `Health`: status "ok", models_loaded (30 S-learners + 30 naive = 60), dataset | |
| `GET /meta` | none | `Meta`: feature schema with training ranges, defaults (₹548.24 per visit, ₹5 per e-mail, cost range ₹1 to ₹50, budget 20%), persona thresholds, definitions and reference shares, model info (seeds, surrogate R²), calibration summary, the measured table, 30-seed verdicts, evidence (crossover, segments), limits, disclaimers, links | computed once at startup |
| `GET /template.csv` | none | CSV with the 8 template columns (`id` + 7 features) and 3 example rows | |
| `GET /sample?n=200` | n, default 200 | `SampleOut`: customers + label "Demo customers from the experiment; scores slightly optimistic." | n from 1 to 8,539 (the seed-42 test rows), else 422 |
| `POST /score` | JSON list of `CustomerIn` | `ScoreOut` (columnar, section 4.6) + `validation` | at most 50,000 rows (413) |
| `POST /score/csv` | multipart file upload | `ScoreOut` | at most 10 MB (413), unreadable file (400), at most 50,000 rows (413) |
| `POST /reasons` | JSON list of customers (id + features) | `ReasonsOut`: id to three reasons, plus row errors | at most 500 rows (413) |
| `POST /plan` | `PlanIn`: rows (id, uplift_raw, uplift_calibrated), budget (pct **or** count), cost, value | `PlanOut`: contacts, uplift option, send-to-all option, difference, 100-point curve, best budget, targeted ids, measured block | at most 50,000 rows; duplicate ids give 422 |
| `GET /docs` | none | Swagger UI from local files | not in the schema |

Cross-cutting rules in `api/main.py`:

- **Size guard middleware** (`api/main.py:limit_body`): refuses a request whose `Content-Length` exceeds
  10 MB + 64 KB (CSV route) or 64 MB (JSON routes) before reading it.
- **CORS** allows only `http://localhost:3000`, methods GET and POST. The CORS middleware is added last so
  even a 413 from the size guard carries CORS headers (comment in the code); otherwise the browser would
  show a confusing network error instead of "too large".
- **Pydantic validation**: a JSON body that does not fit the schema gets HTTP 422
  (`test_json_schema_errors_are_422`).

```mermaid
sequenceDiagram
    participant B as Browser /plan
    participant A as FastAPI
    B->>A: GET /meta (once)
    B->>A: POST /score/csv (file)
    A-->>B: ScoreOut: columnar scores, validation, reasons for top 500
    Note over B: lib/plan.ts: sort once, cumulative sums
    B->>B: slider moves: planFromPrepared (no network)
    B->>A: POST /reasons (row 501+ expanded)
    A-->>B: three reasons
```

---

## 4. The scoring path

All in `api/scoring.py` (docstring: "The ONE scoring source for the product API and the Streamlit persona
pages").

### 4.1 Thirty models, averaged

**Intuition.** Ask 30 doctors who each trained at a slightly different hospital, and report the average
opinion and how much they disagree.

**Definition.** For each of the 30 pre-registered seeds 42-71, the Hillstrom B / visit S-learner gives
u_s(x) = f_s(x, 1) - f_s(x, 0) and baseline b_s(x) = f_s(x, 0) (`src/explain.py:slearner_parts`). Then

- uplift_raw(x) = (1/30) Σ_s u_s(x)
- uplift_std(x) = standard deviation of the 30 values u_s(x), with ddof = 1
- baseline(x) = (1/30) Σ_s b_s(x)
- naive_score(x) = mean of the 30 naive models' P(visit)

(`api/scoring.py:Ensemble.score_arrays`, `api/scoring.py:Ensemble.per_seed`.) Each seed has its own
train-only encoder; encoders with identical categories give identical matrices, so the matrix is built once
per distinct encoder (`_signature`).

**What std means.** It is model disagreement across 30 models trained on *overlapping* splits, **not** a
confidence interval (disclaimer in `/meta`). Over the 8,539 seed-42 test customers the mean spread is
0.86 pp (`uplift_std_pp_mean`, `/meta`).

**Tests.** `test_each_seed_member_matches_saved_predictions` (seeds 42, 57, 71): each loaded model
reproduces the predictions saved by the pipeline to 1e-6; and the ensemble is checked to be their mean, then
calibrated.

### 4.2 Calibration: from model score to measured uplift

**Intuition.** A bathroom scale that reads 2 kg light. You weigh known weights, draw "reading vs truth",
and correct every future reading with that line.

**Definition** (`api/calibration.py`, run once with `python -m api.calibration`):

1. For each of the 30 seeds, take that seed's **own test rows** (never seen by that seed's model).
2. Sort them by the seed's predicted uplift and cut into 10 equal-count deciles
   (`api/calibration.py:decile_bins`).
3. In each decile, *measure* uplift = treated visit rate - control visit rate. Because treatment was
   randomised, this is an unbiased estimate of the decile's true average uplift.
4. Pool the 30 × 10 = 300 points (mean predicted, measured, n) and fit an **isotonic** (monotone
   non-decreasing) regression, weighted by n (`api/calibration.py:fit_map`).
5. Save its knots to `reports/tables/uplift_calibration.csv` (`kind = curve`, 24 knots). Applying it =
   linear interpolation between knots, clipped at the ends (`api/calibration.py:apply_map`).

**Results** (source: `reports/tables/uplift_calibration_summary.json`):

| quantity | value |
|---|---|
| weighted fit, measured on predicted | slope 0.996, intercept +0.36 pp |
| per-seed slopes, 10th to 90th percentile | 0.72 to 1.38 |
| mean predicted vs measured uplift | 4.20 pp vs 4.54 pp ("understates the average uplift by 0.34 pp") |
| top decile, predicted vs measured | 8.70 pp vs 8.23 pp |
| bottom decile, predicted vs measured | 0.08 pp vs 1.21 pp |

**Worked example** (real knots from `reports/tables/uplift_calibration.csv`). A customer with raw uplift 0.050 lies between
knots (0.047871, 0.069443) and (0.053193, 0.069443); both have the same measured value, so the calibrated
uplift is 0.0694 = 6.94 pp. A customer with raw 0.020 lies between (0.015828, 0.012887) and
(0.023271, 0.012887): calibrated 1.29 pp. The map has flat stretches ("plateaus").

**Why the planner ranks by raw but values with calibrated.** Because of those plateaus, many customers
share the same calibrated value; on the 8,539 reference customers the calibrated 50th and 75th percentiles
are both 7.30 pp (`uplift_pp_percentiles`, `/meta`). Ranking by calibrated would create huge ties. The map
is non-decreasing, so ranking by raw gives the same order with ties broken by the model; the money is then
added up with the calibrated values (docstring of `api/planning.py`).

### 4.3 Personas on calibrated uplift

The label is `src/explain.py:persona_label(uplift_calibrated, baseline, thresholds)` with the thresholds from
`reports/tables/persona_thresholds.json`: Sleeping dog if calibrated uplift < 0; otherwise high effect =
≥ 5.11 pp and high base = ≥ 10.7%, giving Persuadable, Persuadable (high base), Sure thing, Lost cause.

Why calibrated: on the raw scale, customers with *negative* predicted uplift were measured at about +1.2 pp
(bottom decile above), so the raw scale would call people "sleeping dogs" whom the experiment shows the
e-mail helps (session notes, decision 17). Reference shares with the calibrated 30-model mean on the 8,539
seed-42 test customers: Persuadable 25.6%, Persuadable (high base) 29.2%, Sure thing 19.6%, Lost cause
24.5%, Sleeping dog 1.1% (`/meta`, `personas.shares_reference`).

### 4.4 Reasons from the seed-42 surrogate

**Intuition.** A translator. The S-learner's uplift is a difference of two predictions and is hard to
explain directly, so a simpler LightGBM model (the surrogate) is trained to imitate it, and SHAP explains the
surrogate.

**Definition.** `api/scoring.py:Ensemble.contributions` runs the existing seed-42 surrogate
(`models/explain/hillstrom_b_visit_surrogate.joblib`, from `src/explain.py`) with LightGBM's
`pred_contrib=True`, which is TreeSHAP, identical to `shap.TreeExplainer` on that model (tested). One-hot
columns are summed back to original features (`src/explain.py:group_values`), and the three with the largest
absolute value become the reasons (`api/scoring.py:top_k_contributions`), worded by
`api/scoring.py:reason_text` ("Bought women's items in the past year: raises the e-mail effect").

**Fidelity** (`/meta`): surrogate R² 0.998 against the seed-42 model, but only **0.865 against the 30-model
mean** (Spearman 0.87). So reasons explain the seed-42 model and *approximate* the score the product
actually uses. The `/customer` page says "approximate the 30-model average (R² 0.86)".

### 4.5 Lazy reasons: top 500 only, POST /reasons for the rest

The first version computed SHAP reasons for every row; a 50,000-row upload took about 41 s and 37 MB
(session notes; not stored in a repo file). Now:

- `/score` returns reasons only for the 500 best-ranked customers (`REASONS_TOP = 500` in `api/engine.py`,
  ranking = stable sort by raw uplift).
- When the user expands a row beyond the top 500, the table calls `POST /reasons` with that customer's id
  and features (`web/components/plan/ranked-table.tsx`). The endpoint is stateless: the server keeps no
  memory of the upload, which is why the client must resend the features.
- Tested: `test_score_returns_reasons_for_the_top_500_only_and_reasons_endpoint_fills_the_rest` (700 sample
  rows: exactly the top 500 get reasons; the others' reasons from `/reasons` equal the scorer's).

### 4.6 Columnar JSON

`api/engine.py:Engine.score` returns one array per field (`ids`, `uplift_raw`, `uplift_calibrated`,
`uplift_std`, `baseline`, `naive_score`, `persona`, `features.recency`, ...) instead of 50,000 objects that
repeat every key. Probabilities are rounded to 8 decimals (`DECIMALS = 8`; the models agree with the saved
scores to about 1e-8 anyway). Together with lazy reasons this brought the 50,000-row response to 5,846,748
bytes (section 8).

---

## 5. Validation rules

**Intuition.** A customs desk that checks each parcel separately: one bad parcel is sent back with a note,
the rest go through.

Source: `api/validation.py`. Every row is checked on its own (`api/validation.py:validate_records`):

| level | code | rule | effect |
|---|---|---|---|
| file | (FileError) | not UTF-8, empty file, unreadable header, duplicate column names (`api/validation.py:parse_csv`) | HTTP 400, nothing scored |
| file | missing columns | any of recency, history, mens, womens, newbie, zip_code, channel absent | nothing scored, message points to the template |
| file warning | `extra_columns` | columns not used by the model are ignored (history_segment is derived from history) | rows still scored |
| row error | `missing_value` | empty cell | row not scored |
| row error | `wrong_type` | not a number; recency not a whole number | row not scored |
| row error | `out_of_bounds` | binary not 0/1; negative recency; negative history | row not scored |
| row error | `unseen_category` | zip_code not Rural / Surburban / Urban; channel not Multichannel / Phone / Web | row not scored |
| row error | `duplicate_id` | id seen earlier in the file | row not scored |
| row error | `wrong_field_count` | CSV row has a different number of fields from the header (`api/validation.py:add_shape_errors`) | row not scored |
| warning | `alias` | "Suburban" read as the dataset's spelling "Surburban" | row scored |
| warning | `out_of_range` | recency or history outside the training min/max (tolerance 1e-3), or mens = womens = 0, a combination never in the training data (`api/validation.py:out_of_range`) | row **scored** but flagged "less reliable" |

Up to 1,000 errors are listed (`MAX_ERRORS_LISTED`); every rejected row is returned with its original values
so the UI can offer "Download rejected rows". Training ranges come from the union of training rows of the
30 seeds (`api/engine.py:Engine`); the `/customer` page shows them as "Training customers: 1 to 12" months and
"29.99 to 3,345.93" US$ (screenshot `07_customer.png`).

Real example (screenshot `06_plan_bad_csv.png`, from the e2e test): a 5-row file. Row 2 has recency 2.5,
history -3, mens "yes", zip_code "Metro" (4 problems); row 4 has an empty recency and channel "Email"; row 5
repeats id A1. Result: "Scored 2 of 5 customers", "3 rows were rejected (7 problems)", plus the alias and
out-of-range warnings, and the plan runs on the 2 good rows.

![Bad CSV](../../reports/screenshots/web/06_plan_bad_csv.png)

---

## 6. The measured held-out card, and why the old comparison was removed

### 6.1 What was wrong

The first product version showed a KPI "uplift plan vs naive plan" in which **both** plans were valued with
the uplift model's own predicted uplift (session notes, decision 15).

**Why that is circular.** For any budget k, the uplift plan contacts the k customers with the highest
predicted uplift. By definition, no other set of k customers (including naive's top k) can have a larger
*sum of predicted uplift*. So "uplift plan beats naive plan, valued by the uplift model" is true for every
dataset, every cost and every model, even a useless one. It measures nothing. Calibrating the values does
not fix it, since a non-decreasing map keeps the same top k.

Toy example: 4 customers with predicted uplift A 0.09, B 0.05, C 0.02, D 0.01 and naive order D, A, C, B.
Budget 2: uplift picks A, B (sum 0.14); naive picks D, A (sum 0.10). Uplift "wins" by construction, whatever
the real effects are.

### 6.2 What replaced it

The model-valued vs-naive KPI was removed. The naive ranking now appears **only** in the card "Measured on
the held-out experiment" (`web/components/plan/kpis.tsx:MeasuredCard`), which reads real test-set profits:
from `reports/tables/cost_curve_by_seed.csv` (via `api/engine.py:load_measured_table`), for each cost on the
grid ₹1 to ₹50, the mean test profit over 30 splits of (a) e-mailing everyone, (b) the naive plan, (c) the best
uplift plan, each with its budget chosen on validation rows. These are real visits of test customers, not
model numbers.

The vitest suite pins this: "has no model-valued naive comparison" checks that the plan output has no
`naive` or `vs_naive_inr` field (`web/tests/plan.test.ts`).

### 6.3 Translating the user's cost and value

The table was computed at the experiment's value v0 = ₹548.24 per visit. The user can type any value. Every
validation choice depends only on the ratio cost / value, and profit scales linearly with value at a fixed
ratio, so (`api/planning.py:measured_at`):

- equivalent cost c = cost × v0 / value
- profit(cost, value) = value / v0 × P(c), with P linearly interpolated on the grid
- scaled to per 1,000 customers: × 1,000 / n_rows, with n_rows = 8,539 (mean test-split size,
  `reports/tables/profit_summary.csv`)
- outside the ₹1 to ₹50 grid, nothing is reported ("No measured result at this cost and value").

Worked example (real): cost ₹26, value ₹548.24, so c = 26. Uplift plan mean test profit at ₹26 is ₹60,575.73
(`reports/tables/cost_curve_by_seed.csv`). Per 1,000 customers: 60,575.73 × 1,000 / 8,539 = ₹7,094. That is exactly
`uplift_per_1000` returned by the API at ₹26. Toy extension: cost ₹13 with value ₹274.12 has the same ratio
(c = 26), so the card would show half: ₹3,547.

### 6.4 What the demo customers show

Real numbers for the first 200 `/sample` customers (computed with `api/planning.py:compute_plan` on the
engine's scores; asserted in `test_acceptance_recommendations_at_5_and_26`):

| | at ₹5 per e-mail | at ₹26 per e-mail |
|---|---|---|
| model estimate: best budget | 97% (194 customers), profit ₹4,244 | 58% (116 customers), profit ₹1,652 |
| model estimate: e-mail all 200 | ₹4,218 | ₹18 |
| measured: e-mail everyone, per 1,000 | ₹19,887 (best) | ₹-1,113 |
| measured: naive plan, per 1,000 | ₹19,682 (median budget 99.5%) | ₹1,080 (38.5%) |
| measured: best uplift plan, per 1,000 | ₹18,975 (83%) | ₹7,094 (best, 53%) |
| splits where uplift beat both | 8 of 30 | 29 of 30 |

So the model and the experiment agree: at ₹5 send to (nearly) everyone, at ₹26 target. When they disagree by
more than 10 budget points, `web/components/plan/kpis.tsx:GapNote` shows a warning that explains the gap and
tells the user to trust the measured result for strategy.

Do not confuse the "8 of 30" above (best uplift plan vs both others) with the "/about" page's "ahead in only
9 of 30 splits" at ₹5, which is the S-learner plan vs e-mailing everyone only (`reports/tables/blanket_vs_best.csv`:
seeds_better_than_everyone 9, gain_vs_everyone_mean ₹-4,532).

---

## 7. The plan maths and its TypeScript twin

### 7.1 The formulas (`api/planning.py:compute_plan`)

| step | rule |
|---|---|
| ranking | stable sort by uplift_raw, highest first; ties keep input order |
| contacts for p% | k = clamp(floor((p × n + 50) / 100), 1, n): round half up, never 0 (`api/planning.py:contacts_for_pct`) |
| extra visits for top k | cumulative sum of **uplift_calibrated** in ranked order, element k - 1 |
| profit | extra_visits × value - k × cost |
| curve | the same for every budget 1% to 100% |
| best budget | the first budget with the highest profit |
| send to all | k = n (also a model estimate) |

Worked example (real, screenshot `03_plan_sample.png`): 200 demo customers, budget 20%:
k = floor((20 × 200 + 50) / 100) = floor(40.5) = 40. The page shows "E-mail 40 of 200 customers for an
expected 3.1 extra visits and ₹1,475 profit", and "-₹2,744" compared with e-mailing everyone (₹4,218).
Check: 3.1 × 548.24 - 40 × 5 ≈ 1,700 - 200 = ₹1,500, consistent with ₹1,475 once the unrounded visits are used
(toy check with rounded visits).

Rounding edge cases (from `web/tests/plan.test.ts`): contactsForPct(1, 50) = floor(100/100) = 1;
contactsForPct(5, 50) = floor(300/100) = 3 (2.5 rounds up); contactsForPct(33, 150) = floor(5,000/100) = 50
(49.5 rounds up); contactsForPct(0.1, 7) = 1 (never 0).

### 7.2 Why the browser has its own copy

Each slider move must update the KPIs, the chart and the table at once. A round trip to the API with 50,000
rows on every move would be slow. So `web/lib/plan.ts` is a line-by-line mirror:
`web/lib/plan.ts:preparePlan` sorts once and builds the cumulative sums when a file is scored;
`web/lib/plan.ts:planFromPrepared` then reads only about 102 positions of that array per move (the 100 curve points, the chosen budget and send-to-all), plus slicing the targeted ids.
`web/lib/plan.ts:computePlan` = prepare + plan, used by the parity test.

### 7.3 How parity is enforced

```mermaid
flowchart LR
    PY["api/planning.py"] -->|"python -m api.export fixtures<br/>(npm run gen:fixtures)"| FX["web/tests/fixtures/plan_cases.json<br/>15 cases with expected outputs"]
    FX -->|"vitest: every number within 1e-9"| TS["web/lib/plan.ts"]
    FX -->|"test_saved_parity_fixtures_are_current"| PY
    FX -->|"test_plan_endpoint_matches_parity_fixtures"| API["POST /plan"]
```

`api/export.py:toy_cases` builds 14 model-free cases that hit the edge cases (half-up rounding at 1%, 3%, 33%,
fractional percent, ties in raw with steps in calibrated, all-negative uplift, a single customer, a count above
n, measured interpolation between grid points, exactly at the grid top, out of range, zero cost and zero value,
₹26, 2,000 random rows), and `api/export.py:sample_case` adds "sample_200_scored" from the real ensemble.
`api/export.py:expected` runs the Python reference on each. Three checks then close the loop: vitest replays
every case in TypeScript; `tests/test_api.py` checks the saved fixtures still equal what Python produces now
(so a Python change without regenerating fails); and `POST /plan` is checked against the same fixtures.
Neither side can drift silently.

The same idea for types: `npm run gen:api` writes `web/openapi.json` (via `api/export.py:write_openapi`) and
generates `web/lib/api-types.ts`; `test_openapi_lists_every_endpoint_and_matches_web_copy` fails if the
committed copy is stale.

---

## 8. Performance

Source: `reports/product_perf.json`, written by `web/tests/e2e/perf.spec.ts` (measured 2026-11-02 15:48 UTC).

| measure | value | test threshold |
|---|---|---|
| rows | 50,000 | |
| upload to API response | 5,554 ms | under 10 s |
| upload to page ready | 5,957 ms | |
| response size | 5,846,748 bytes (5.8 MB) | under 10 MB |
| budget-slider step, median of 15 | 22.3 ms | |
| budget-slider step, max | 26.5 ms | |

Before lazy reasons and columnar JSON the same upload took about 41 s and 37 MB (session notes, not in a repo
file). The 50,000 rows are built by repeating the 8,539-row sample pool (`web/tests/e2e/perf.spec.ts`).

---

## 9. The offline demo

**Why.** A viva room may have no internet. Every page must work on localhost alone.

| risk | fix | file |
|---|---|---|
| Google Fonts request | `next/font` downloads the Mukta font at build time and serves it locally | `web/app/layout.tsx` |
| Swagger UI from a CDN | swagger-ui-dist 5.34.1 files served from `api/static/swagger/`; `/docs` points at them | `api/main.py:docs`, `api/static/swagger/VERSION.txt` |
| any other hidden request | an e2e test blocks every non-localhost request and fails if any page tried one | `web/tests/e2e/offline.spec.ts` |

The offline test visits `/`, checks Mukta actually loaded, `/plan?sample=1` (measured card visible),
`/customer`, `/about`, the API's `/docs` (the `/score/csv` and `/reasons` operations visible) and the
Streamlit `/story`, then asserts the list of external requests is empty. It blocks by host rather than with
Playwright's `offline: true`, because that option was checked on 2026-11-02 to block localhost too (comment in
the test). Building `web/` still needs the internet once (npm packages, the font file); README section 2c.

---

## 10. The model bundle

**Problem.** Models are not in git, and the full pipeline takes hours (about 2.9 h of logged compute,
[Chapter 4](04_engineering.md)). The product needs only a small part of it.

**`scripts/package_models.sh`** bundles exactly what the API reads into `dist/uplift-models-v1.tar.gz`:

- `models/s42..s71/hillstrom_b/visit/{slearner,naive}.joblib` (60 files) and the 30 encoders,
- the 30 split files `data/processed/hillstrom_b_split_s42..s71.npz`,
- `models/explain/hillstrom_b_visit_surrogate.joblib` and `data/processed/hillstrom_b.parquet`,
- 11 tables (calibration, thresholds, sim assumptions, 30-seed verdicts, crossover, cost curves, profit
  summary, blanket vs best, segment tables),
- `BUNDLE_MANIFEST.sha256` with the sha256 of every file.

That is 30 × 4 + 2 + 11 = 133 files plus the manifest. The archive on disk is 6,179,392 bytes (about 5.9 MB,
`ls -l dist/`), sha256 `0151227d...6054136` (`scripts/uplift-models-v1.sha256`, identical to
`dist/uplift-models-v1.tar.gz.sha256`).

**`scripts/fetch_models.sh`** downloads from `MODELS_URL` (default: a `models-v1` GitHub release) or copies a
local path (paths with spaces work, a fix from the session notes), then:

1. compares the archive's sha256 with `scripts/uplift-models-v1.sha256` and refuses on mismatch;
2. refuses archives with absolute paths or `..`;
3. extracts to a temporary folder and checks every file against the bundle's own manifest;
4. copies files into the project, never overwriting existing files unless `--force`.

**Status and caveats.** The GitHub release has not been created yet (the URL is a placeholder; publishing is
the author's call; session notes). While the repository is private, anonymous download fails, so the README
gives a `gh release download` route. The archive is not byte-reproducible (tar and gzip record times), so
re-running the packager changes the checksum, and the matching `.sha256` must be committed with the uploaded
asset (README section 2d).

---

## 11. The web pages

### 11.1 `/` landing (`web/app/page.tsx`)

![Landing](../../reports/screenshots/web/01_landing.png)

Headline "E-mail the customers it will actually change.", two buttons ("Plan a campaign", "Try with sample
data" = `/plan?sample=1`), a "See the evidence" link to Streamlit `/story`, the persona quadrant (effect of
the e-mail vs chance of visiting without it, with Sleeping dog underneath) and three steps: upload, set budget,
download.

### 11.2 `/plan` (`web/app/plan/page.tsx`)

![Plan empty](../../reports/screenshots/web/02_plan_empty.png)

Before data: an upload panel (CSV, template download, or demo customers). After scoring:

![Plan with sample](../../reports/screenshots/web/03_plan_sample.png)

- validation report (scored n of m, warnings, rejected rows with download);
- left: controls (budget % slider or exact count, cost per e-mail, value per visit with its default
  explained as $6.45 × ₹85, "Use the best budget");
- a one-sentence summary, the four KPI tiles (`web/components/plan/kpis.tsx:Kpis`; every model-based tile is labelled "model estimate", while the measured card says "Not a model estimate"), "Best budget at these assumptions", the gap note, the
  download button for the e-mail list (rank, persona, calibrated and raw score, spread, reasons for the top
  500);
- the measured held-out card;
- "Expected profit at every budget (model estimate)" chart with e-mail-everyone line, best budget and your
  budget, with a "Show the chart as a table" option;
- "Who is in the list": persona bars, e-mailed vs not;
- a ranked table (sort, persona filter, in-plan filter, 20 per page); expanding a row shows its features,
  calibrated and raw uplift with spread, and three reasons:

![Row reasons](../../reports/screenshots/web/04_plan_row_reasons.png)

Also captured: the layout at laptop width 1280 px (`05_plan_laptop_1280.png`) and the bad CSV
(`06_plan_bad_csv.png`, section 5).

### 11.3 `/customer` (`web/app/customer/page.tsx`)

![Customer](../../reports/screenshots/web/07_customer.png)

A form (recency, past-year spend in US$, three switches, area, channel) prefilled with a demo customer, with
training ranges under each field. Each change is debounced 300 ms (`DEBOUNCE_MS`) and sent to `POST /score`
as a one-row list. The result: the persona label and its suggestion, the rule that produced it, a gauge (dot =
calibrated effect, dark band = ± spread, light band = middle half of the 8,539 reference customers, a
"high-uplift line" at 5.11 pp), tiles for e-mail effect (calibrated and raw), visits anyway, naive score, and
three reasons. In the screenshot: Persuadable (high base), +6.40 pp calibrated (raw +4.68 pp), visits anyway
12.2%. An out-of-range input shows a warning (`08_customer_out_of_range.png`).

### 11.4 `/about` (`web/app/about/page.tsx`)

![About](../../reports/screenshots/web/09_about.png)

"How it works" in five steps; "Honest limits" (the disclaimers from `/meta`); "What the evidence says" with
four cards: 30/30 splits better than naive (ΔQini 0.049, 95% CI 0.025 to 0.073, Holm p 0.0014); the effect
differs by what people bought (+7.3 pp vs +1.1 pp); effect sizes about right (calibration numbers); targeting
pays only when e-mails are not nearly free (₹10 to ₹45, peak ₹50,369 at ₹26, 29 of 30).

### 11.5 API down

![API down](../../reports/screenshots/web/10_api_down.png)

If `/meta` or a request fails with a network error, a banner says the planning service is not reachable and
offers retry (`web/components/app/shell.tsx`; e2e test "API down → banner with retry; retry recovers").

---

## 12. Limits and honest caveats

1. **Calibration was learned on single-seed scores and is applied to the 30-model mean.** There is no clean
   held-out set for the mean: the 30 models' training rows together cover nearly all customers
   (`api/calibration.py` docstring). The two score distributions have similar spread, but this is an
   approximation.
2. **The same test rows produced the calibration and the evidence tables.** The map is used only to turn
   scores into expected visits, never to choose or rank models (docstring), but it is not independent
   evidence.
3. **Demo customers were training rows for other seeds.** The sample pool is the seed-42 test split; each
   other seed trains on its own 60%, so most of the other 29 models saw a given demo customer (toy estimate:
   about 0.6 × 29 ≈ 17 of them). Their scores are therefore slightly optimistic, and the UI says so.
4. **Reasons are approximate.** Surrogate R² 0.998 vs the seed-42 model but 0.865 vs the 30-model mean that
   is actually served (`/meta`).
5. **Spread is not a confidence interval.** It is disagreement between 30 models trained on overlapping
   data.
6. **KPIs are model estimates.** Only the measured card is measured, and only at cost/value ratios inside the
   tested grid.
7. **Persona thresholds** were set on seed-42 raw scores and are applied to calibrated 30-model scores.
8. **Data is US, 2008**; history is in US$; rupee values (₹548.24 per visit = $6.45 × ₹85, ₹5 per e-mail) are
   assumptions. Scores are only meaningful for customers like Hillstrom's; out-of-range rows are flagged but
   still scored.
9. **Local demo only**: CORS allows only `localhost:3000`, there is no authentication, the model release is
   not published, and the product code is not committed.

---

## In 3 sentences

The product is a Next.js front end on port 3000 talking JSON to a FastAPI back end on port 8000, which
scores Hillstrom B customers with the mean of 30 S-learners, calibrates that mean with an isotonic map
learned from measured treated-minus-control uplift on held-out deciles, labels personas on the calibrated
uplift, and explains the top 500 with the seed-42 surrogate (more via `POST /reasons`). The plan maths lives
in `api/planning.py` and is mirrored in `web/lib/plan.ts` for instant sliders, with 15 Python-generated
fixtures enforcing equality to 1e-9, and the naive ranking is compared only through measured held-out profits,
because valuing it with the uplift model's own scores was circular. It handles 50,000 rows in about 5.6 s and
5.8 MB, works offline, can run from a 133-file checksummed model bundle, and states its limits: single-seed
calibration on a 30-model mean, optimistic demo rows, and reasons that match the served score only to R² 0.86.

## Viva traps

1. **"Your KPI tile says the plan earns ₹1,475. Is that a measured result?"** No, it is a model estimate:
   calibrated predicted uplift summed over the chosen customers, times the value, minus costs. The measured
   result is the separate card, which reads real test-set profits from `reports/tables/cost_curve_by_seed.csv`.
2. **"Why not show 'uplift plan vs naive plan' as a KPI?"** Because valued with the uplift model's own
   scores it is a tautology: the top-k by predicted uplift always has the largest predicted-uplift sum. The
   comparison is only meaningful on measured outcomes, so it appears only in the measured card.
3. **"If calibration is monotone, why not rank by the calibrated score?"** The isotonic map has plateaus, so
   many customers share a calibrated value (50th and 75th percentiles both 7.30 pp); ranking by raw keeps the
   same order and breaks those ties with the model's information.
4. **"How do you know the browser computes the same plan as Python?"** 15 fixtures generated from
   `api/planning.py` are replayed by vitest at tolerance 1e-9, re-checked against Python in pytest, and
   replayed through `POST /plan`.

## Self-test

1. A user sets cost ₹10 and value ₹1,096.47 (twice the default). What equivalent cost does the measured card
   look up, and how is the profit scaled?
2. Name three rules in `api/validation.py` that reject a row and one that only flags it.
3. Why does `/score` return reasons for only 500 customers, and how does the UI get reasons for customer 501?
