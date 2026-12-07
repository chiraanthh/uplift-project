# 03. Data

This chapter describes the three datasets the project uses, every column in them, how they were downloaded, every cleaning decision and why, how the Criteo sample was drawn, and what was considered but not used. Every number here comes from a repo file named next to it.

---

## 1. The three datasets at a glance

**Intuition.** You need two kinds of data for uplift: a *randomised experiment* (so treated vs control is causal, see [Chapter 2](02_causal_basics.md)) and *outcomes for both arms*. Few public datasets have both. The project uses one small, readable experiment (Hillstrom) split into two, and one huge, anonymised experiment (Criteo).

| | Hillstrom A | Hillstrom B | Criteo (30% sample) |
|---|---|---|---|
| Domain | E-mail campaign (Mens e-mail vs none) | E-mail campaign (Womens e-mail vs none) | Display advertising |
| Rows after cleaning | 42,613 | 42,693 | 4,195,302 |
| Columns | 12 | 12 | 16 |
| Treated / control | 21,307 / 21,306 | 21,387 / 21,306 | 3,567,204 / 628,098 |
| Treatment share | 50.0% | 50.1% | 85.0% |
| Features used | 8 readable | 8 readable | 12 anonymised (f0 to f11) |
| Outcomes | visit, conversion, spend | visit, conversion, spend | visit, conversion |
| Missing values | 0 | 0 | 0 |
| Exact duplicate rows (kept) | 4,349 | 4,438 | 187,063 |
| Loaded via | scikit-uplift `fetch_hillstrom` | scikit-uplift `fetch_hillstrom` | Hugging Face copy, sha256-verified |
| Licence | UNKNOWN (not stated in the repo; would come from the MineThatData challenge page) | same | CC BY-NC-SA 4.0 (README.md section 9) |

(sources: reports/tables/dataset_stats.json, reports/tables/*_overview.json, reports/cleaning_log.md)

The role of each (planning decision from the author; PLAN.md section 1): **Criteo for scale**, **Hillstrom for readable features**, so explanations mean something. On Criteo the explanations are "pattern only" because the features are anonymised (PLAN.md section 1, "Explanations" row).

```mermaid
flowchart LR
    subgraph H[Hillstrom raw: 64,000 rows, 3 arms]
      M[Mens E-Mail 21,307]
      W[Womens E-Mail 21,387]
      N[No E-Mail 21,306]
    end
    M --> A[Hillstrom A: 42,613 rows]
    N --> A
    W --> B[Hillstrom B: 42,693 rows]
    N --> B
    C[Criteo v2.1 full file: 13,979,592 rows] -->|seeded Bernoulli p = 0.3| CS[Criteo sample: 4,195,302 rows]
```

---

## 2. Hillstrom (MineThatData e-mail challenge)

### 2.1 Source

- **What it is.** Kevin Hillstrom's MineThatData E-Mail Analytics challenge data (file name `Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`, `src/config.py:HILLSTROM_CSV_NAME`). Customers were randomly assigned to one of three arms: a Mens merchandise e-mail, a Womens merchandise e-mail, or no e-mail.
- **How it was loaded.** Through the scikit-uplift (sklift) loader `sklift.datasets.fetch_hillstrom(target_col='all')`, which returns the features, the `segment` (arm) column and all three outcomes (reports/cleaning_log.md; `src/data.py:fetch_hillstrom_raw`). sklift caches its file as `hillstorm_no_indices.csv.gz` (sklift's own spelling) inside the project (`src/config.py:SKLIFT_CACHE`).
- **Fallback, never used.** If sklift fails, the code downloads `http://www.minethatdata.com/` + the CSV name (`src/config.py:HILLSTROM_FALLBACK_URL`). The logs show sklift worked every time (logs/data.log), so this fallback is untested.
- **Size.** 64,000 rows; arms: Womens E-Mail 21,387, Mens E-Mail 21,307, No E-Mail 21,306 (reports/cleaning_log.md). 21,387 + 21,307 + 21,306 = 64,000.
- **Licence.** UNKNOWN: neither README.md nor PLAN.md states a licence for Hillstrom (would come from the MineThatData challenge page or the sklift documentation). Do not claim one in the viva; say it is a widely used public benchmark and the licence was not recorded.

### 2.2 Every column, one by one

Descriptions come from `api/engine.py` (FEATURE_INFO), `api/schemas.py` (field descriptions), the level names in reports/tables/hillstrom_a_smd.csv, and `src/eda.py` (axis labels). Shares are the **control-arm means** from reports/tables/hillstrom_a_smd.csv (the control arm is the same in A and B).

| # | Column | Type after cleaning | Meaning | Values / control-arm summary | Used as |
|---|---|---|---|---|---|
| 1 | `recency` | int16 | Whole months since the customer's last purchase | mean 5.75 | feature (numeric) |
| 2 | `history_segment` | category | Past-year spend, binned | 7 levels: "1) $0 - $100" (35.7%), "2) $100 - $200" (22.7%), "3) $200 - $350" (19.0%), "4) $350 - $500" (10.0%), "5) $500 - $750" (7.8%), "6) $750 - $1,000" (2.9%), "7) $1,000 +" (2.0%) | feature (categorical) |
| 3 | `history` | float32 | Amount spent in the past year, in US$ (not rupees) | mean $240.88 | feature (numeric) |
| 4 | `mens` | int8 (0/1) | Bought men's items in the past year | 55.3% are 1 | feature (numeric 0/1) |
| 5 | `womens` | int8 (0/1) | Bought women's items in the past year | 54.8% are 1 | feature (numeric 0/1) |
| 6 | `zip_code` | category | Area where the customer lives | Rural 14.7%, Surburban 45.2%, Urban 40.1% | feature (categorical) |
| 7 | `newbie` | int8 (0/1) | New customer in the past year | 50.2% are 1 | feature (numeric 0/1) |
| 8 | `channel` | category | How the customer bought in the past year | Phone 43.8%, Web 44.0%, Multichannel 12.2% | feature (categorical) |
| 9 | `segment` | (dropped) | Raw arm label: "Mens E-Mail", "Womens E-Mail", "No E-Mail" | replaced by `treatment` | never a feature |
| 10 | `visit` | int8 (0/1) | Visited the website after the campaign | control rate 10.62% | **primary outcome** |
| 11 | `conversion` | int8 (0/1) | Bought after the campaign | control rate 0.573% | exploratory outcome |
| 12 | `spend` | float32 | Dollars spent after the campaign (0 for non-buyers) | control mean $0.653 | exploratory outcome |
| new | `treatment` | int8 (0/1) | 1 = got the experiment's e-mail, 0 = no e-mail | 50.0% (A), 50.1% (B) | treatment indicator |

Notes:
- `mens` and `womens` are not opposites: both shares are above 50%, so many customers bought both.
- The time window over which `visit`, `conversion` and `spend` were recorded is UNKNOWN in the repo (would come from the MineThatData challenge description).
- After cleaning: 8 features + 3 outcomes + `treatment` = 12 columns (reports/tables/hillstrom_a_overview.json). Feature lists: `src/config.py:HILLSTROM_NUMERIC`, `src/config.py:HILLSTROM_CATEGORICAL`.

### 2.3 Two experiments from one file: Hillstrom A and B

The raw file has **three** arms. Uplift methods in this project assume a **binary** treatment. So the file is cut into two clean experiments, each sharing the No E-Mail control arm (`src/data.py:clean_hillstrom`; `src/config.py:DATASETS`):

| | Treated arm kept | Control arm | Dropped | Final shape |
|---|---|---|---|---|
| Hillstrom A | Mens E-Mail (21,307) | No E-Mail (21,306) | 21,387 Womens E-Mail rows | (42613, 12) |
| Hillstrom B | Womens E-Mail (21,387) | No E-Mail (21,306) | 21,307 Mens E-Mail rows | (42693, 12) |

(source: reports/cleaning_log.md)

**Why drop the other arm instead of pooling "any e-mail" vs none?** The two e-mails are different treatments with different effects (ATE +7.66 pp vs +4.52 pp on visit, reports/tables/hillstrom_a_ate.csv and hillstrom_b_ate.csv). Pooling would mix them into a treatment that no marketer would actually send. Keeping each one as its own binary experiment means "treated minus control" has one clear meaning.

**Consequence you must know: A and B are not independent.** They share the same 21,306 control customers, so their control rates are identical (visit 0.10617 in both, reports/tables/dataset_stats.json). Results on A and B are two views of one experiment, not two separate replications.

PLAN.md section 2 called Mens vs No E-Mail the "primary experiment (historically strongest effect)". In the end Hillstrom B became the headline because it is where the effect varies between customers ([Chapter 8](08_results.md)).

### 2.4 Outcome rates (Hillstrom)

| | Hillstrom A treated | Hillstrom B treated | Control (shared) |
|---|---|---|---|
| Visit rate | 18.28% | 15.14% | 10.62% |
| Conversion rate | 1.253% | 0.884% | 0.573% |
| Mean spend per customer | $1.42 | $1.08 | $0.65 |

(source: reports/tables/dataset_stats.json; README.md section 5 "Data" table shows the same rates)

Converting the rates back to counts (derived: rate x arm size):
- visitors: A treated 3,894; B treated 3,238; control 2,262;
- buyers: A treated 267; B treated 189; control **122**.

So conversion is rare: only 122 buyers in a whole arm of 21,306. After a 60/20/20 split, each test arm holds 19 to 57 buyers (PLAN.md section 15). That is why `visit` is the **primary outcome** for model comparison (`"primary": "visit"` in `src/config.py:DATASETS`), and conversion and spend are exploratory (author's planning decision). PLAN.md section 1 originally said "Hillstrom: train on spend (revenue) + visit as secondary"; the build switched to visit as primary because of the buyer count (see section 8 of this chapter).

Spend among buyers (derived: mean spend / conversion rate): control $0.6528 / 0.005726 = about **$114** per buyer, Hillstrom A treated about $114, Hillstrom B treated about $122. So the e-mails mostly create *more buyers*, not bigger baskets. The EDA chart `reports/figures/eda_hillstrom_a_8_spend_converters.html` shows the spend distribution among buyers per arm.

---

## 3. Criteo Uplift v2.1

### 3.1 Source

- **What it is.** A large uplift benchmark released by Criteo (an ad-tech company) from display-advertising experiments, with a 0/1 treatment flag and a separate `exposure` flag for whether an ad was actually shown (`src/config.py` comment on `exposure`). The exact assignment mechanism is not described in the repo. PLAN.md section 2 asks that the Criteo paper (Diemert et al.) be cited per its terms.
- **Where it came from.** The sklift 10% file (`https://criteo-bucket.s3.eu-central-1.amazonaws.com/criteo10.csv.gz`) returned **404 Not Found** (logs/data.log, 2026-10-28 19:17:11), and so did Criteo's official go.criteo.net link (comment in `src/config.py`). The project uses Criteo's own Hugging Face copy: `https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz` (`src/config.py:CRITEO_FALLBACK_URL`).
- **Integrity check.** The download is checked against a sha256 (`src/config.py:CRITEO_SHA256`, `2716e1bf...616dc`). The config comment says this checksum "matches the checksum published by other uplift libraries". `src/data.py:download_file` streams to a `.part` file and only renames it when the checksum matches, so an interrupted download never looks complete.
- **Size.** The full file has **13,979,592 rows** (reports/cleaning_log.md). PLAN.md section 2 had "~13.9M rows", a planning estimate.
- **Licence.** **CC BY-NC-SA 4.0** (README.md section 9, flag 2): attribution, non-commercial, share-alike. In plain words: you may use it for a student project with credit, but not to sell a product.

### 3.2 Every column, one by one

| # | Column | Type after cleaning | Meaning | Used as |
|---|---|---|---|---|
| 1 to 12 | `f0` ... `f11` | float32 | Anonymised user features (Criteo does not say what they are) | features (numeric) |
| 13 | `treatment` | int8 (0/1) | 1 = user in the treatment group, 0 = control | treatment indicator |
| 14 | `conversion` | int8 (0/1) | User converted (bought) | exploratory outcome; priced at ₹500 in the money model |
| 15 | `visit` | int8 (0/1) | User visited the advertiser's site | **primary outcome** |
| 16 | `exposure` | int8 (0/1) | User was actually shown an ad | **EDA only, never a feature** |

(sources: `src/config.py:CRITEO_EXPECTED_COLS`, reports/tables/criteo_overview.json for dtypes, comments in `src/config.py:FORBIDDEN_FEATURES`)

Control-arm feature means range from -4.00 (f6) to 19.66 (f0) (reports/tables/criteo_smd.csv). The numbers have no business meaning, so the persona page and the product exclude Criteo (PLAN.md section 7; README.md section 2c "Criteo is excluded (anonymised features)").

### 3.3 Outcome rates (Criteo sample)

| | Treated | Control | Overall |
|---|---|---|---|
| Visit rate | 4.84% | 3.83% | 4.69% |
| Conversion rate | 0.305% | 0.191% | 0.288% |
| Exposure rate | 3.60% | 0.0% | |

(source: reports/tables/dataset_stats.json)

Derived counts: 172,813 treated and 24,036 control visitors; 10,866 treated and 1,202 control converters. Even the small control arm has over a thousand converters, which is why Criteo conversion can be evaluated at all, unlike Hillstrom conversion.

---

## 4. EDA findings

EDA is produced by `src/eda.py:run_eda` on the **full processed data**, before any model sees it, and "Nothing computed here feeds into training" (docstring of `src/eda.py`). Per dataset it writes three tables and 8 HTML charts in reports/figures/ (`eda_<dataset>_1_group_sizes.html` to `_8_...`).

| # | Hillstrom charts | Criteo charts |
|---|---|---|
| 1 | Group sizes | Group sizes |
| 2 | Outcome rate per arm with 95% CI | Outcome rate per arm with 95% CI |
| 3 | Raw ATE as % lift | Raw ATE as % lift |
| 4 | SMD "Love plot" | SMD "Love plot" |
| 5 | Histograms of history, recency | Histograms of f0, f2, f8, f9 |
| 6 | Visit rate by recency bin, per arm | Visit rate by f9 bin, per arm |
| 7 | Visit rate by channel, per arm | Correlation heatmap |
| 8 | Spend among converters | Visit rate by arm and exposure |

(source: `src/eda.py:build_figures`). The charts load plotly.js from a CDN, so viewing them needs internet (README.md section 9, flag 4).

**Finding 1: balance passes the 0.1 rule everywhere, cleanly on Hillstrom, with a caveat on Criteo.** No feature has |SMD| above 0.1 in any dataset. Largest: 0.0164 (Hillstrom A), 0.0143 (Hillstrom B), 0.0504 (Criteo f3) (reports/tables/*_smd.csv; logs/eda.log "0 of 18 features", "0 of 12 features"). On Hillstrom these gaps are the size chance produces. On Criteo they are tiny in size but far larger than chance at n = 4.2M (f3 is about 37 chance standard errors, derived in [Chapter 2](02_causal_basics.md)), a small systematic imbalance whose cause is UNKNOWN (would come from the Criteo dataset documentation).

**Finding 2: every campaign works on average.** Raw ATE on visit: +7.66 pp (A), +4.52 pp (B), +1.02 pp (Criteo); all 95% CIs exclude zero (reports/tables/*_ate.csv). Relative lifts: 72.1%, 42.6%, 26.6%.

**Finding 3: buyers are scarce on Hillstrom.** 122 control buyers out of 21,306 (derived from reports/tables/dataset_stats.json). This drove the choice of visit as the primary outcome.

**Finding 4: Criteo's treatment share is 85%.** 3,567,204 treated vs 628,098 control (reports/tables/criteo_overview.json). This matters for the models: the standard 50/50 class transformation is biased unless the share is 0.5, so it is run only on Hillstrom (`src/config.py:models_for`; [Chapter 5](05_models.md)).

**Finding 5: exposure is post-treatment.** Control exposure is exactly 0.0 and treated exposure is 3.60% (reports/tables/dataset_stats.json). Chart 8 (`src/eda.py:fig_exposure`) shows visit rate by arm and exposure. Its docstring: "Exposure is post-treatment (only treated users can be exposed), which is exactly why it must not be a model feature."

**Finding 6 (preview): the Womens e-mail effect depends on past womens purchases.** +7.31 pp for womens = 1 vs +1.11 pp for womens = 0 (reports/tables/segment_uplift.csv). This comes from `src/explain.py:segment_uplift`, not from `src/eda.py`, and is the project's key causal finding ([Chapter 9](09_explanations.md)).

---

## 5. Every cleaning decision and why

**Intuition.** Cleaning in a causal project has one extra rule beyond "fix errors": **never do anything that treats the two arms differently**, or you break the randomisation you depend on.

All Hillstrom decisions are in `src/data.py:clean_hillstrom`; all Criteo ones in `src/data.py:load_criteo_sample` and `src/data.py:_criteo_from_raw`. Each decision writes a line into reports/cleaning_log.md through `src/data.py:write_cleaning_log`.

| # | Decision | Dataset | What exactly | Why | Evidence |
|---|---|---|---|---|---|
| 1 | Verify columns first | all | `src/data.py:verify_columns` prints the actual columns and raises if any expected one is missing | Fail loudly instead of training on a wrong file | logs/data.log "actual columns (12)" and "(16)" |
| 2 | Keep one treated arm + control | Hillstrom | Drop 21,387 (A) or 21,307 (B) rows of the other e-mail arm | Clean binary treatment; the two e-mails are different treatments | reports/cleaning_log.md |
| 3 | Make a 0/1 `treatment`, drop `segment` | Hillstrom | `treatment = (segment == treated_segment)` as int8 | Uniform interface for every model; `segment` is in FORBIDDEN_FEATURES | `src/data.py:clean_hillstrom` |
| 4 | **Keep exact duplicates** | all | 4,349 (A), 4,438 (B), 187,063 (Criteo) duplicate rows NOT dropped | Each row is a separate customer who happens to share coarse features; dropping would bias the arms | reports/cleaning_log.md |
| 5 | **Keep the "Surburban" typo** | Hillstrom | `zip_code` level spelled "Surburban" in the source is left as-is | It is a consistent label; renaming changes nothing for the model | reports/cleaning_log.md |
| 6 | No imputation | all | Missing values: 0 in every dataset | Nothing to impute | reports/tables/*_overview.json |
| 7 | **Exclude `exposure` from features** | Criteo | Kept in the parquet for EDA; in `src/config.py:FORBIDDEN_FEATURES` | Decided after treatment: post-treatment leakage | reports/cleaning_log.md; dataset_stats.json exposure control 0.0 |
| 8 | Downcast dtypes | all | Hillstrom: flags to int8, recency int16, history/spend float32, categoricals to category. Criteo: features float32; treatment/visit/conversion/exposure int8 | Less RAM; Criteo sample takes 218 MB in memory | reports/cleaning_log.md |
| 9 | Seeded 30% sample | Criteo | Bernoulli p = 0.3, seed 42, chunksize 500,000 | RAM and time; reproducible | section 6 below |
| 10 | Verify, then delete raw files | all | Re-read each parquet, check columns and Criteo row count within 1%, then delete the raw downloads | Saves disk (Criteo raw 311 MB); a rebuild re-downloads | `src/data.py:verify_and_delete_raw`; logs/data.log "Deleted raw file ... (311 MB)" |

### 5.1 Why duplicates are kept (decision 4)

**Intuition.** Two different people can have the same age, the same city and the same past spend. In a table with only 8 coarse features, that happens a lot.

- Hillstrom has 8 coarse features (several are 0/1 or a few categories), so identical rows are expected among 42,000 customers: 4,349 of 42,613 rows in A is 10.2% (derived).
- Criteo's 12 anonymised features are coarse too: 187,063 of 4,195,302 is 4.5% (derived).
- Dropping duplicates would remove real customers. Worse, if duplicates are more common in one arm, dropping them would change the arms differently and **break randomisation**.

### 5.2 Why the typo is kept (decision 5)

A model only sees the level as a category code. "Surburban" vs "Suburban" makes no difference to it. Renaming would only risk a mismatch with other code that expects the original spelling. The product handles humans who type the correct spelling: `api/validation.py` maps "Suburban" to "Surburban" (`ALIASES` in that file) and the Streamlit persona form displays "Suburban" (`app/views/persona.py`).

### 5.3 Why `exposure` is excluded (decision 7)

**Intuition.** Using "did the user see the ad" to predict the effect of "being allowed to see the ad" is cheating: only treated users can be exposed.

- Exposure is decided **after** the random assignment (comment in `src/config.py`: "`exposure` (did the user actually see an ad) is decided AFTER treatment assignment, so it leaks treatment effect").
- The data proves it: control exposure 0.0, treated 3.60% (reports/tables/dataset_stats.json). Exposure is almost a copy of treatment for the exposed users.
- If it were a feature, a model could learn "exposed users visit more" and call that uplift, but it is partly just *the treatment itself*.
- Guard in code: `src/features.py:feature_columns` intersects the feature lists with `src/config.py:FORBIDDEN_FEATURES` and raises `ValueError("Leakage: ...")` if anything forbidden appears. FORBIDDEN_FEATURES = treatment, segment, visit, conversion, spend, exposure.

### 5.4 Why the other treated arm is dropped (decision 2)

See section 2.3. Each experiment must have one well-defined treatment. Also, the methods in this project (T-learner, S-learner, class transformation, causal forest) are implemented for a 0/1 treatment.

### 5.5 Why downcasting (decision 8)

- int8 holds -128 to 127, enough for 0/1 flags; float32 keeps about 7 significant digits (comment in `src/data.py:clean_hillstrom`).
- For Criteo, 16 columns x 4.2M rows matter: the processed sample uses **218 MB** (reports/cleaning_log.md).
- One visible side effect: `dataset_stats.json` gives Hillstrom A treated spend as 1.4226164818 (float32 mean) while `hillstrom_a_ate.csv` gives 1.4226165129 (the EDA casts to float64 first). The difference is in the 8th digit and harmless.

---

## 6. The Criteo sample: seeded Bernoulli 30%

### 6.1 How it is drawn

**Intuition.** Walk through the 14-million-row file and, for each row, flip a biased coin that lands "keep" 30% of the time. Technically: draw a random number between 0 and 1 and keep the row if it is below 0.3. Using the same seed gives the same coin flips every time. "Bernoulli" just means each row is an independent keep/drop coin flip, so the sample size is close to, but not exactly, 30%.

Code (`src/data.py:_criteo_from_raw`):
1. `rng = np.random.default_rng(config.SEED)` with SEED = 42: one random generator for the whole file.
2. Read the gzip with `pd.read_csv(..., chunksize=500_000)`: pandas decompresses on the fly, so the file is never decompressed to disk or fully loaded into RAM.
3. For each chunk: `mask = rng.random(len(chunk)) < config.CRITEO_SAMPLE_FRAC`; keep those rows.
4. Concatenate the kept parts.

Result: 13,979,592 rows read, **4,195,302 kept** (reports/cleaning_log.md).

**Sanity check (derived arithmetic).** Expected kept rows = 13,979,592 x 0.3 = 4,193,878. We got 4,195,302, which is 1,424 more, or a kept share of 30.01%. The binomial standard deviation is sqrt(13,979,592 x 0.3 x 0.7) = about 1,713, so the difference is less than one standard deviation: exactly what a fair random sample looks like. `src/data.py:verify_and_delete_raw` refuses to delete the raw file if the row count is more than 1% off the expectation.

**Is the sample balanced?** Treatment share in the sample is 85.0% (reports/tables/dataset_stats.json), the same as PLAN.md's "Treatment ~85%" for the full file, and all SMDs are below 0.1 (section 4). Sampling cannot create the small Criteo imbalance: each row's keep/drop number ignores treatment and features, so the sample inherits whatever balance the full file has.

### 6.2 Why the chunksize is fixed

The generator hands out random numbers chunk by chunk: one call of `rng.random(len(chunk))` per chunk. The comment at `src/config.py:CRITEO_CHUNKSIZE` says "KEEP THIS CONSTANT: ... a different chunk size changes which rows are drawn and the sample is no longer reproducible". Whether numpy would in fact give an identical stream for a different chunking is not tested in the repo; fixing the chunk size removes the question entirely. The rule the code relies on is the one in `src/data.py:_criteo_from_raw`'s comment: "Same seed + same chunk size => same rows every run". The log confirms 28 chunks of 500,000 rows, the last one partial (logs/data.log).

### 6.3 Why the 10% rows are inside the 30% rows

The same uniform numbers are drawn at 10% and at 30%. A row kept at 10% had a number below 0.10, which is also below 0.30. So the old 10% sample is a **subset** of the new 30% sample (comment at `src/config.py:CRITEO_SAMPLE_FRAC`). Phase 3 results and later results therefore share rows; nothing was re-randomised.

The 10% build kept 1,397,106 rows, with control visit rate 0.03772 (logs/data.log, 19:17); the 30% build gives 0.03827 (logs/data.log, 20:11). The rates agree to about 0.05 pp.

### 6.4 Why not use sklift's ready-made 10% file

1. Its URL returned 404 (logs/data.log).
2. sklift only offers a 10% file. For any other fraction the code skips sklift on purpose, "otherwise a revived sklift link would hand back 10% labelled as 30%" (comment in `src/data.py:load_criteo_sample`; cleaning log line "sklift skipped: it only provides a 10% file, sample fraction is 30%").
3. The cleaning log warns: "this seeded sample is NOT the same rows as sklift's old criteo10 file". Do not compare row-for-row with papers that used that file.

### 6.5 Why 10% first, then 30%

**The plan.** PLAN.md section 2: "Use 10% sample (~1.4M) for dev. Scale to 3M to 5M for final runs if RAM allows."

**The evidence that RAM allowed it.**
- The Phase 3 training run on the 10% sample (naive + T-learner, 838,263 Criteo train rows) peaked at **0.79 GB** of RAM (logs/train.log, "DONE train all | runtime 57.6s | peak RSS 0.79 GB", 2026-10-28 19:21:57; train rows from "criteo: train (838263, 12)" at 19:21:00).
- The project's soft RAM budget is **10 GB** (`src/config.py:MEMORY_BUDGET_GB`).
- So the 10% run used under a tenth of the budget. The author's planning notes record this as the reason to scale up ("Criteo sample 10% to 30% after RAM headroom seen (0.79 GB)"). Precisely: 0.79 GB is the *peak used*, and the *headroom* was the rest of the 10 GB budget.
- 30% gives 4,195,302 rows, inside PLAN's 3M to 5M target.

**What it cost afterwards.**
- Building the sample: peak RSS 0.96 GB at 10% vs 1.99 GB at 30% (logs/data.log).
- The heaviest single fit at 30%: a Criteo causal forest at 6.69 GB (logs/runs.csv, seed 45, conversion). README.md reports "highest peak RAM 6.7 GB (limit 10 GB)".
- Criteo train split at 30%: 2,517,180 rows; test split 839,061 rows (logs/runs.csv).

So 30% stayed under the 10 GB budget even for the causal forest. Why not 100%? Not recorded as a separate decision in the repo; the plan's target was 3M to 5M rows, and the causal forest already needed 6.7 GB at 30%, so 100% would likely have exceeded the budget (our inference, not a measured result).

---

## 7. What happens next to the data (pointer)

After cleaning, each dataset is split 60/20/20 into train, validation and test, stratified on treatment x outcome so every split keeps the same share of each (arm, outcome) pair (`src/split.py:strat_key`, `src/split.py:make_split`, `src/config.py:SPLIT_RATIOS`). Train sizes: 25,567 (A), 25,615 (B), 2,517,180 (Criteo); test sizes 8,523 (A), 8,539 (B), 839,061 (Criteo) (logs/runs.csv). Categoricals are one-hot encoded with an encoder fitted on train rows only (`src/features.py:FeatureEncoder`). [Chapter 4](04_engineering.md) covers splitting, seeds and encoding.

```mermaid
flowchart TD
    R1[sklift fetch_hillstrom] --> V1[verify_columns]
    R2[Hugging Face gzip + sha256] --> V2[verify_columns on header]
    V1 --> C1[clean_hillstrom: keep arm, treatment 0/1, keep dups, keep typo, downcast]
    V2 --> C2[_criteo_from_raw: Bernoulli 0.3, seed 42, chunks of 500,000]
    C2 --> C3[downcast, keep exposure for EDA only]
    C1 --> P[(data/processed/*.parquet)]
    C3 --> P
    P --> VD[verify_and_delete_raw]
    P --> EDA[src/eda.py: overview, ATE, SMD, 8 charts]
    P --> SP[src/split.py: 60/20/20 stratified]
    SP --> FE[FeatureEncoder fit on train only]
```

---

## 8. Considered but not used

### 8.1 X5 RetailHero (and Lenta)

- PLAN.md section 1 listed **X5 RetailHero** as an "optional robustness" third dataset. PLAN.md section 2 describes it as "~200K clients, ~50% treated, purchase history" (planning-stage claims, never verified in this project) and says it "Requires feature engineering from purchase logs (time cost: high)".
- PLAN.md section 8 gave the fallback: "Skip, mention as future work" if the core is not done. PLAN.md section 15: "X5 RetailHero was not added".
- The author's planning notes mention an X5/Lenta option. **Lenta is not mentioned anywhere in the repo**, so this handbook states nothing about it beyond "considered at planning, not used".
- Why skipped: the core (three experiments, six models, 30 seeds, two apps) took priority, and X5 needs a feature-engineering pipeline from raw purchase logs.

### 8.2 No Indian randomised dataset

There is no public randomised marketing experiment from an Indian retailer that the author could find (planning-stage note). The project therefore uses international data and states every rupee value as an assumption (README.md "Rupee values are assumptions. Data is international (US/EU)."; [Chapter 1](01_problem.md) section 5).

### 8.3 Plan vs build: outcome choice

PLAN.md section 1 planned spend as the Hillstrom training outcome. The build made **visit primary everywhere** (section 2.4), and the Hillstrom money model is priced on visits too (reports/tables/sim_assumptions.json "priced_outcome": "visit"). Criteo is priced on conversions at ₹500.

---

## 9. Small inconsistencies you may be asked about

These are harmless, but an examiner reading the code may spot them. Know the answer.

| Where | What it says | What is true |
|---|---|---|
| `src/data.py:_criteo_from_raw` comment | "kept if it is < 0.10" | The code compares with `config.CRITEO_SAMPLE_FRAC`, which is 0.30. Stale comment from Phase 3. |
| `src/config.py` comment above `CRITEO_CHUNKSIZE` | "the 10% sample draws random numbers chunk by chunk" | Same mechanism, now at 30%. Stale wording. |
| PLAN.md section 2 | "~13.9M rows" | 13,979,592 (reports/cleaning_log.md). The plan was an estimate. |
| PLAN.md section 1 | Hillstrom trained on spend, visit secondary | Visit is primary (`src/config.py:DATASETS`). |
| PLAN.md section 1 | Main machine Victus | All training ran on the M4 (PLAN.md section 15, README.md section 8). |
| dataset_stats.json vs hillstrom_a_ate.csv | treated spend 1.4226164818 vs 1.4226165129 | float32 vs float64 mean; 8th digit only. |

---

## In 3 sentences

The project uses the Hillstrom e-mail experiment, cut into two clean binary experiments (Mens vs none, 42,613 rows; Womens vs none, 42,693 rows) that share one control arm, plus a seeded 30% Bernoulli sample of the Criteo v2.1 ad experiment (4,195,302 of 13,979,592 rows, 85% treated, CC BY-NC-SA 4.0). Cleaning never treats the arms differently: duplicates and the "Surburban" typo are kept, the other e-mail arm is dropped, dtypes are downcast, and Criteo's `exposure` is excluded from features because it happens after treatment (control exposure is 0). Visit is the primary outcome because Hillstrom has only 122 buyers in its whole control arm, the 30% sample was chosen after the 10% run peaked at 0.79 GB of a 10 GB budget, and X5 RetailHero was planned but not used.

## Viva traps

1. **"Hillstrom A and B: two independent replications?"**
   No. They share the same 21,306 No E-Mail control customers, so the control rates are identical (visit 0.10617) and the results are correlated. They are two treatments compared with one control.

2. **"You kept 187,063 duplicate rows in Criteo. Isn't that dirty data?"**
   With 12 coarse anonymised features, distinct users can have identical rows. Dropping them would remove real users and could drop more from one arm than the other, which would break the randomisation. The cleaning log records the count and the reason.

3. **"Why not use `exposure`? It is very predictive."**
   It is predictive because it is partly the treatment itself: control exposure is exactly 0 and treated is 3.6%. It is decided after the random assignment, so using it would leak the treatment effect into the features. `src/features.py:feature_columns` raises an error if it appears.

4. **"How do you know your Criteo sample is fair and reproducible?"**
   Every row gets a uniform random number from one generator seeded at 42, read in fixed 500,000-row chunks, and is kept if the number is below 0.3. The result, 4,195,302 rows, is within one binomial SD (about 1,713) of the expected 4,193,878, the treatment share is still 85.0%, and all SMDs are below 0.1 (the small systematic Criteo imbalance comes from the source file, not from sampling, because the draw ignores every column). The same seed and chunk size give the same rows every run.

## Self-test

1. List the cleaning decisions that were made specifically to avoid breaking randomisation, and explain for each how the alternative would have biased the treated-vs-control comparison.
2. Why can the Criteo `exposure` column not be used as a model feature? Use the exposure rates in reports/tables/dataset_stats.json in your answer.
3. Explain how the seeded Bernoulli sample is drawn, why the chunk size is kept at 500,000, and why every row in the old 10% sample is also in the 30% sample.
