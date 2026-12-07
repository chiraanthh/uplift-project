# 04. Engineering

This chapter is about the machinery around the models: which computer and software ran everything, how
the folders are laid out, in which order the scripts run, how an interrupted training run resumes, how the
code stops test data and leaked columns from reaching a model, how it refuses to fill the disk, what the run
log records, what every test suite checks, and what is (and is not) in git.

None of this is causal inference. But an examiner who asks "how do I know your numbers are reproducible?"
is asking about this chapter.

---

## 1. The environment

### 1.1 Machine

**Intuition.** A recipe is only reproducible if you write down the oven. Here the "oven" is a laptop.

| item | value | source |
|---|---|---|
| Planned machine | HP Victus with an RTX 3050 GPU | planning-stage decision (author) |
| Machine actually used | MacBook with Apple M4 chip (arm64), with an external fan | planning-stage decision (author); `platform.machine()` prints `arm64` in `.venv` |
| GPU used | none | all models are LightGBM / EconML tree models, which run on CPU |
| Python | 3.11.15, native arm64 (not Rosetta) | `requirements.txt` header; `.venv/bin/python --version` |
| OS when the pins were verified | macOS arm64, 2026-10-29 | `requirements.txt` header |
| CPU cores used | all (`n_jobs = -1`) in every one of the 1,129 logged runs | `logs/runs.csv`, column `n_jobs` |

Why the switch matters for engineering: a fanless laptop throttles when it gets hot, and a laptop can sleep,
be closed or run out of disk. That is the reason for three features described below: checkpoints with
resume, `caffeinate` in the long training commands, and the `UPLIFT_N_JOBS` switch that lets you use fewer
cores (`src/config.py:N_JOBS`). A GPU would not have helped: gradient-boosted trees in LightGBM and the
EconML causal forest are CPU algorithms here.

### 1.2 libomp

LightGBM uses OpenMP for multi-threading. On macOS that runtime is not installed by default, so the README
setup starts with `brew install libomp` (README section 1). Without it `import lightgbm` fails.

### 1.3 Setup commands (README section 1)

```bash
brew install libomp                          # LightGBM's OpenMP runtime (macOS only, once)
/opt/homebrew/bin/python3.11 -m venv .venv   # native arm64 Python 3.11, NOT Rosetta
source .venv/bin/activate
pip install -r requirements.txt
python -c "import platform; print(platform.machine())"   # must print arm64
```

The last line is a guard: if Python ran under Rosetta (x86 emulation) it would print `x86_64` and
everything would be slower and could pick up different binary wheels.

---

## 2. Pinned dependencies

**Intuition.** "Pinning" means writing `pandas==3.1.0` instead of `pandas`. Without pins, a reinstall next
month could pull a new pandas that changes a default and silently changes a number.

| file | what it pins | size |
|---|---|---|
| `requirements.txt` | direct runtime dependencies only, exact versions | 23 packages (lines with `==`) |
| `requirements-lock.txt` | full `pip freeze` of the environment where everything ran, including transitive packages | 143 lines |
| `requirements-dev.txt` | QA-only tools: `playwright==1.58.0` (browser QA and screenshots), `httpx==0.28.1` (FastAPI test client) | 2 packages |
| `web/package.json` | Node packages for the product UI, every version exact (no `^` or `~`) | 11 dependencies, 10 dev dependencies |

Key pins in `requirements.txt` (source: `requirements.txt`):

| group | packages |
|---|---|
| data | numpy 2.4.6, pandas 3.1.0, pyarrow 26.0.0 |
| models | lightgbm 4.7.0, scikit-learn 1.9.1, scikit-uplift 0.5.1, econml 0.17.0 |
| statistics and explanations | scipy 1.17.1, shap 0.51.0 |
| apps | streamlit 1.66.1, plotly 7.1.0, fastapi 0.162.0, pydantic 2.14.2, uvicorn 0.54.0, python-multipart 0.0.32 |
| housekeeping | joblib 1.6.0, psutil 7.2.2, matplotlib 3.11.2 |
| notebooks and tests | ipykernel, nbconvert, nbformat, jupyterlab, pytest 9.2.0 |

Key pins in `web/package.json`: next 16.4.4, react 19.3.0, recharts 3.10.1, tailwindcss 4.3.3,
typescript 5.9.3, vitest 5.0.5, @playwright/test 1.58.0, openapi-typescript 7.13.0. `web/package-lock.json`
plays the role of the lock file on the Node side, and `scripts/dev.sh` installs with `npm ci`, which installs
exactly what the lock file says.

Why the dev file is separate: `requirements.txt` "stays runtime-only" (README section 2b). An examiner who
only wants to rerun the pipeline does not need a browser automation library.

One detail worth knowing: `@playwright/test 1.58.0` (Node) and `playwright==1.58.0` (Python) are the same
version on purpose. `web/playwright.config.ts` reuses the Chromium build that the Python package already
downloaded, so the machine holds one browser, not two.

---

## 3. Project structure

The real tree at depth 2. Excluded: `data/`, `models/`, `node_modules/`, and caches that are never
hand-edited (`.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `web/.next/`). Counts in brackets are
files inside a folder that has too many to list.

```
uplift-project/
├── README.md                 setup, run order, results (section 5 generated)
├── PLAN.md                   the phased plan
├── requirements.txt          runtime pins
├── requirements-lock.txt     full pip freeze
├── requirements-dev.txt      QA-only pins
├── .gitignore
├── src/                      the pipeline (14 modules + __init__.py)
│   ├── config.py  utils.py  data.py  eda.py  split.py  features.py
│   ├── models.py  train.py  cf_scaling.py  metrics.py  evaluate.py
│   └── simulate.py  explain.py  report.py
├── app/                      Streamlit evidence app
│   ├── streamlit_app.py
│   ├── routes/               one file per URL (9 files)
│   ├── views/                analyst page logic (6 files + __init__.py)
│   └── components/           loaders, charts, plain-language text (3 files + __init__.py)
├── api/                      FastAPI product backend
│   ├── main.py  schemas.py  scoring.py  engine.py  calibration.py
│   ├── validation.py  planning.py  export.py  __init__.py
│   └── static/               local Swagger UI files
├── web/                      Next.js product UI
│   ├── app/  components/  lib/  public/  tests/
│   ├── package.json  package-lock.json  openapi.json
│   └── next.config.ts  playwright.config.ts  vitest.config.mts  tsconfig.json  components.json ...
├── tests/                    pytest suites + browser_qa.py (7 files)
├── scripts/                  dev.sh  package_models.sh  fetch_models.sh  uplift-models-v1.sha256
├── notebooks/                01_eda ... 05_business_and_explain (.ipynb, display only)
├── reports/
│   ├── tables/               [46 files] every CSV/JSON the README and apps read
│   ├── figures/              [58 files] PNG charts
│   ├── screenshots/          15 Streamlit PNGs + web/ (10 product PNGs)
│   ├── report_build/         the Lab-EL report build
│   ├── *.md                  phase5_summary, business_summary, explain_summary, cleaning_log,
│   │                         preregistration, preregistration_deviations
│   └── product_perf.json
├── logs/                     [46 files] runs.csv, preregistration.sha256, *.log, *.out
└── dist/                     uplift-models-v1.tar.gz (+ .sha256), the model bundle
```

The rule behind the layout: `src/` computes, `reports/` stores what was computed, and the two apps
(`app/`, `web/` via `api/`) only read. `app/streamlit_app.py` says so in its docstring: "The app never
trains anything".

---

## 4. Pipeline order

**Intuition.** Like a factory line: each station reads the previous station's output from disk and writes
its own. Because every station writes files, you can stop after any station and restart from there.

The exact order is README section 2. In words:

1. `python -m src.data`: download, verify checksums, clean, write parquet files and `reports/cleaning_log.md`.
2. `python -m src.eda`: descriptive tables and charts, raw ATE, randomisation (SMD) check.
3. `python -m src.split`, then the same with `--seeds {47..71} --datasets hillstrom_a hillstrom_b`: 60/20/20 splits per seed.
4. `python -m src.cf_scaling`: Criteo causal-forest scaling ladder, writes `models/cf_size.json`.
5. `nohup caffeinate -i python -m src.train --seeds 42 43 44 45 46 ...`: train every model.
5b. The same for seeds 47-71, Hillstrom only.
6. `python -m src.evaluate --score-val ...`: score **validation** rows (used only to choose budgets).
7. `python -m src.evaluate ... --reuse-predictions`: the only step that scores **test** rows.
8. `python -m src.simulate`: rupee profit, validation-chosen budgets, cost crossover.
9. `python -m src.explain`: SHAP surrogates, segment uplift, persona thresholds.
10. `python -m src.report`: regenerate `reports/phase5_summary.md` and the README's generated blocks.
11. `python -m pytest -q`: the test suite.
12. `streamlit run app/streamlit_app.py`: the evidence app.
13. `scripts/dev.sh`: product UI + API + Streamlit together.

Not in the README table but needed by the product: `python -m api.calibration` (writes the calibration
tables; see [Chapter 12](12_product_ui.md)).

```mermaid
flowchart TD
    D["1 src.data<br/>parquet + cleaning_log"] --> E["2 src.eda<br/>ATE, SMD, charts"]
    D --> S["3 src.split<br/>seeds 42-46 all data<br/>seeds 47-71 Hillstrom"]
    S --> C["4 src.cf_scaling<br/>cf_size.json (Criteo)"]
    S --> T["5 / 5b src.train<br/>train + validation rows only"]
    C --> T
    T --> V["6 src.evaluate --score-val<br/>validation predictions"]
    T --> TE["7 src.evaluate --reuse-predictions<br/>ONLY step that scores test rows"]
    V --> SIM["8 src.simulate<br/>budgets chosen on validation,<br/>profit on test"]
    TE --> SIM
    TE --> X["9 src.explain<br/>SHAP, segments, personas"]
    TE --> CAL["api.calibration<br/>isotonic map"]
    SIM --> R["10 src.report<br/>README section 5 + runtimes"]
    X --> R
    R --> PT["11 pytest"]
    SIM --> APP["12 Streamlit :8501"]
    X --> APP
    CAL --> API["13 FastAPI :8000 + Next.js :3000"]
    X --> API
```

Why validation and test are scored in separate steps: it makes it physically obvious which numbers were
allowed to influence choices. Step 6 writes validation predictions; step 8 picks budgets from those; step 7's
test predictions are only used for reporting. [Chapter 6](06_evaluation.md) explains why choosing on test
would be optimistic.

---

## 5. Checkpoints and resume

### 5.1 The idea

**Intuition.** A video game that saves after every level. If the power fails during level 7, you restart
at level 7, not level 1.

**Definition.** Two levels of saving:

| level | what is saved | where | when |
|---|---|---|---|
| tuning candidate | each fitted grid candidate (for example `num_leaves=15, learning_rate=0.1`) | `models/checkpoints/s<seed>/<dataset>/<outcome>/split_<fp>/<model>/<tag>__<hash>.joblib` | after each candidate fit |
| finished model ("artifact") | the best model + its split fingerprint + best params + row count | `models/s<seed>/<dataset>/<outcome>/<model>.joblib` | after tuning finishes |

Candidate checkpoints are deleted once the artifact is safely written, unless you pass
`--keep-checkpoints` (`src/train.py:train_dataset`).

### 5.2 The three tricks that make it safe

1. **Atomic writes.** `src/utils.py:save_checkpoint` writes to `<path>.tmp` and then renames it with
   `os.replace`. A rename is atomic, so a kill mid-write leaves a stray `.tmp` file, never a half-written
   model that would crash or mislead a resume.
2. **Hashed names.** `src/utils.py:params_hash` turns a parameter dict into a 10-character SHA-1 prefix used
   in the checkpoint file name (`src/models.py:tune_lgbm`). If you change the grid, the hash changes and old
   checkpoints are ignored instead of silently reused. `n_jobs` is deliberately left out of the hash, so
   resuming with fewer cores still reuses checkpoints.
3. **Split fingerprint.** `src/split.py:split_fingerprint` hashes the train and validation row indices. It is
   folded into the checkpoint folder name (`split_<fp>`) and stored inside every artifact.
   `src/train.py:load_current_artifact` returns the saved model only if its fingerprint equals the current
   split's; otherwise the model is retrained.

### 5.3 Worked example (toy example)

Suppose training seed 44, Hillstrom B, visit, S-learner, and the grid has 6 candidates
(3 `num_leaves` x 2 `learning_rate`, `src/config.py:PARAM_GRIDS` for Hillstrom). The laptop dies after
candidate 4.

- On rerun, `src/train.py:train_dataset` finds no artifact for `slearner.joblib`, so it calls the model's fit.
- `src/models.py:tune_lgbm` computes each candidate's hash; candidates 1-4 have files on disk, so they load
  ("resume: ... loaded from checkpoint (skipping fit)"); candidates 5 and 6 are fitted.
- The best of the 6 is saved as the artifact; the 6 checkpoint files are deleted.
- Every model that was already finished (for example the naive model of the same seed) is skipped: "up to
  date, skipping".

The README sums it up: "Resuming an interrupted run: rerun the same command."

### 5.4 The causal forest watchdog

The Criteo causal forest is the one fit that could exhaust RAM. `src/utils.py:run_with_limits` runs it in a
**separate process** and polls its memory (process plus all its workers) every 0.5 s, killing it above
10 GB or after 2 hours (`src/config.py:CF_MAX_GB`, `src/config.py:CF_MAX_SECONDS`). A process cannot reliably
stop itself mid-allocation; a parent watching from outside can. The `finally` block kills the child even on
Ctrl+C, so no orphan process keeps eating memory.

### 5.5 Flags

`src/train.py:main` accepts `--force` (rebuild artifacts, reuse candidate checkpoints), `--fresh` (also delete
checkpoints), `--keep-checkpoints`, and subsets with `--seeds`, `--datasets`, `--outcomes`, `--models`.

---

## 6. The leakage guard

**Intuition.** An exam where the answer sheet is accidentally stapled to the question paper. A model that
sees a column created after the treatment, or the outcome itself, will look brilliant and be useless.

**Definition.** Leakage = any information in the features that would not be available at the moment of the
decision, or that comes from the rows used to judge the model.

The project blocks it in four places:

| guard | what it blocks | code |
|---|---|---|
| forbidden columns | `treatment`, `segment`, `visit`, `conversion`, `spend`, `exposure` can never be features | `src/config.py:FORBIDDEN_FEATURES`, checked in `src/features.py:feature_columns`, which raises `ValueError("Leakage: ...")` |
| train-only encoder | one-hot categories are learned from training rows only | `src/features.py:FeatureEncoder`, built by `src/features.py:build_encoder` inside `src/train.py:prepare_split` |
| test rows never loaded in training | `prepare_split` loads only train and validation indices | `src/train.py:prepare_split` ("test indices are never loaded here") |
| fingerprint check at load | a model trained on a different split is refused | `src/train.py:load_current_artifact` and `src/evaluate.py:_guarded_load` ("leakage guard") |

Why `exposure` is forbidden: in Criteo, `exposure` records whether the user actually saw the ad, which is
decided *after* treatment assignment, so it carries the treatment effect into the features
(comment in `src/config.py`; see [Chapter 3](03_data.md)). Why `segment` is forbidden: in Hillstrom it *is*
the treatment label ("Mens E-Mail", "Womens E-Mail", "No E-Mail").

Toy example: if someone edited `DATASETS["criteo"]["numeric"]` to include `exposure`,
`FORBIDDEN_FEATURES & {"f0", ..., "exposure"}` would be `{"exposure"}`, non-empty, and training would stop
before any model is fitted.

---

## 7. The disk guard

**Intuition.** A car that refuses to start a long trip with the fuel light on, instead of stalling on the
motorway.

**Definition.** `src/utils.py:check_disk` reads free space with `src/utils.py:free_disk_gb`
(`shutil.disk_usage`) and, if it is below `src/config.py:MIN_FREE_DISK_GB` (default 3 GB, overridable with
the environment variable `UPLIFT_MIN_FREE_GB`), raises `SystemExit` with a plain message and no traceback.

It is called before every heavy step: building datasets (`src/data.py`), the scaling ladder
(`src/cf_scaling.py`), each seed x dataset in training (`src/train.py:main`), and each seed x dataset in
scoring and evaluation (`src/evaluate.py:main`).

Worked example (real, from the unit test `tests/test_phase5.py`): with free space forced to 1.2 GB and a
3.0 GB minimum, the call raises `SystemExit` with "ABORT: only 1.20 GB free on disk, unit test needs at least
3.0 GB. Free some space (or lower UPLIFT_MIN_FREE_GB) and rerun; finished work is checkpointed."

Why it exists: the session notes record that free disk dropped below 2-3 GB several times during the build
(another project's job swapping, an npm cache), see [Chapter 14](14_mistakes_and_fixes.md). A full disk in
the middle of `joblib.dump` is exactly the failure that atomic writes and the disk guard together prevent.
To see it fire: `UPLIFT_MIN_FREE_GB=1000 python -m src.train` (README section 1).

---

## 8. The run log: logs/runs.csv

### 8.1 What it records

`src/utils.py:append_run` appends one row per finished unit of work. Columns
(`src/utils.py:RUN_FIELDS`):

| column | meaning |
|---|---|
| `timestamp` | wall-clock time the row was written |
| `stage` | `train`, `cf_scaling`, `cf_tuning` or `evaluate` |
| `seed` | split seed (42-71) |
| `dataset` | `hillstrom_a`, `hillstrom_b`, `criteo` |
| `outcome` | visit, conversion, spend |
| `model` | naive, tlearner, slearner, ct, ct_standard, cf |
| `rows` | training rows used |
| `seconds` | runtime |
| `peak_gb` | peak resident memory (RAM) in GB |
| `n_jobs` | CPU cores setting |
| `status` | `ok` unless something failed |

`peak_gb` is measured by `src/utils.py:track_run`: a background thread samples the process's memory every
0.2 s, because the operating system only reports *current* memory and the peak can happen mid-fit.

First real row (source: `logs/runs.csv`): `2026-10-28 20:16:39, train, 42, hillstrom_a, visit, naive, 25567,
2.20 s, 0.228 GB, -1, ok`. 25,567 is 60% of Hillstrom A's 42,613 rows.

### 8.2 Summary of the whole log

Computed from `logs/runs.csv` (1,129 rows, all `status = ok`, from 2026-10-28 20:16 to 2026-10-29 18:06):

| stage | rows | total time | highest peak RAM |
|---|---|---|---|
| train, seeds 42-46, every dataset | 210 | 2.05 h | 6.69 GB |
| train, seeds 47-71, Hillstrom only | 800 | 34.6 min | 0.72 GB |
| cf_scaling (ladder rungs) | 5 | 523 s (8.7 min) | 4.90 GB |
| cf_tuning | 1 | 201 s (3.4 min) | 2.44 GB |
| evaluate | 113 | 224 s (3.7 min) | 2.25 GB |
| **all** | **1,129** | **10,415 s = 2.89 h** | **6.69 GB** |

Arithmetic: 9,466.9 s (all train) + 523.2 + 201.1 + 223.6 = 10,414.8 s; / 3,600 = 2.89 h. The README rounds
this to "2.9 h; highest peak RAM 6.7 GB (limit 10 GB)" (README section 2, generated by
`src/report.py:readme_runtimes_block`).

The single heaviest fit: the Criteo causal forest, conversion, seed 45, on 2,517,180 training rows, 335 s,
6.69 GB. Criteo dominates training: 115.9 of the 157.8 training minutes, or 20.5 to 25.0 minutes per seed.
That is the practical reason Criteo stayed at 5 seeds while Hillstrom went to 30
([Chapter 7](07_statistics.md)).

Note what is *not* in the log: data download, EDA, split, simulate and explain are short and are timed from
their own `.log` files instead (README section 2 table: 9 s, 8 s, 3 s, 9 s, 86 s), and the bootstrap is
excluded from the evaluate total.

How it shows in the project: these numbers justify two planning decisions. The Criteo sample was raised
from 10% to 30% after RAM headroom was seen (planning-stage decision), and the 6.69 GB peak stays under the
10 GB budget (`src/config.py:MEMORY_BUDGET_GB`).

---

## 9. Tests

Counts below come from counting `def test_` lines and expanding `@pytest.mark.parametrize` by hand (the
suites were not run for this chapter).

### 9.1 Python (pytest)

| file | test functions | collected cases | what it checks |
|---|---|---|---|
| `tests/test_metrics.py` | 7 | 11 | own Qini/AUUC match scikit-uplift on 3 random seeds and on tied scores; perfect vs random rankings; curves share their end point; profit equal at full budget; decile table shape; tied scores counted at their expected value under random order (the tie-break fix) |
| `tests/test_phase5.py` | 13 | 14 | transformed-outcome formula and that its mean equals the ATE with an unequal split; rejects bad treatment shares; standard CT target; S-learner uplift has the right sign (2 effects); causal forest shape and sign; bootstrap band width; corrected CI wider than naive t; disk guard aborts and passes; `run_with_limits` stops on timeout; verdict rule; summary matches the vs-naive CIs |
| `tests/test_phase6.py` | 7 | 7 | Holm on known p-values and against statsmodels; corrected p agrees with the CI; profit formula on toy data; spend-band boundaries; segment uplift on toy data; scoring a CSV-like input |
| `tests/test_phase8.py` | 8 | 8 | budget chosen on validation, not test; `plans_at_cost` uses the validation choice; crossover finds the first cost where uplift beats both; persona rules and thresholds; persona shares reported; **pre-registration timestamp precedes the first seed 47-71 model file**; 30-seed table has raw and Holm p; README generated block is deterministic and current, with no hand-typed runtimes |
| `tests/test_app.py` | 15 | 25 | headless Streamlit (`AppTest`): every route loads with the assumption banner; dataset pages for every dataset (3); planner sliders update live (3); planner uses validation plans and cost defaults; comparison has Holm badges; persona label and three reasons; segments page says Hillstrom A has no heterogeneity; story deep link for each step (5); Next/Back and a bad step; story numbers come from the tables; story persona; glossary has ten terms; planner defaults; Streamlit and API share one scorer; same customer, same label in both apps (3) |
| `tests/test_api.py` | 25 | 27 | `/health`, `/meta` against tables; OpenAPI lists every endpoint and equals `web/openapi.json`; Swagger from local files; CORS only for localhost:3000; template and sample; each seed member reproduces its saved predictions (seeds 42, 57, 71); ensemble = mean then calibrated; reasons = surrogate SHAP; reason wording; calibration monotone and reproducible; bins = treated minus control; KPIs use calibrated uplift; recommendations at ₹5 and ₹26; lazy reasons; row-level errors; missing/extra columns and ragged rows; 422 on bad JSON; row and size limits (413); plan arithmetic; measured interpolation; half-up rounding; ties keep input order; parity fixtures current; `POST /plan` reproduces them |
| **total** | **75** | **92** | |

The session notes record "pytest 92" at the last run, which matches the count. `logs/pytest_p8.out` shows an
earlier run, "51 passed", from before the app and API suites grew.

Two skip rules matter for a fresh clone. `tests/test_app.py` skips the whole module if
`reports/tables/profit_curves.csv` is missing, and `tests/test_api.py` skips if the seed-71 S-learner or its
predictions are missing. The session notes record that a fresh clone on 1 Nov had 22 failures because
models, predictions and logs are not in git; the API suite, written the next day, skips itself when the models are absent.

### 9.2 Browser QA against the running Streamlit app

`tests/browser_qa.py` is *not* collected by pytest (it needs a live server). It loads 12 URLs (landing,
`/story?step=1..5`, story-persona, glossary, five analyst pages) in headless Chromium, fails on any
Streamlit exception box, clicks Next on the story, hovers a tooltip, uploads a persona CSV and downloads the
scored file, downloads a planner target list, and saves screenshots. Last run: "Screenshots in
reports/screenshots: 15 files. Failures: 0" (source: `logs/browser_qa.out`).

### 9.3 Web (Node)

| file | tests | what it checks |
|---|---|---|
| `web/tests/plan.test.ts` (vitest) | 5 `it` blocks, one of which loops over the 15 fixtures, so 19 tests | `web/lib/plan.ts` equals `api/planning.py` on every fixture to 1e-9; re-pricing a prepared plan equals planning from scratch; there is no model-valued naive comparison; contacts round half up and never to zero |
| `web/tests/e2e/app.spec.ts` | 5 | sample, move budget, KPIs change, CSV has the right row count, measured card best at ₹5 and ₹26; bad CSV; `/customer`; API-down banner and retry; reasons beyond the top 500 on expand |
| `web/tests/e2e/offline.spec.ts` | 1 | every page and `/docs` work with all non-localhost requests blocked |
| `web/tests/e2e/perf.spec.ts` | 1 | 50,000-row upload under 10 s and response under 10 MB; writes `reports/product_perf.json` |
| `web/tests/e2e/screenshots.spec.ts` | 6 | screenshots into `reports/screenshots/web/` |

Total: 19 vitest + 13 Playwright, matching the session notes ("vitest 19, Playwright 13").

```mermaid
flowchart LR
    PY["api/planning.py<br/>reference maths"] -->|python -m api.export fixtures| FX["web/tests/fixtures/plan_cases.json<br/>15 cases"]
    FX -->|vitest, tol 1e-9| TS["web/lib/plan.ts"]
    FX -->|tests/test_api.py| PY
    FX -->|POST /plan in tests/test_api.py| API["FastAPI /plan"]
```

This triangle is the reason the browser can do the maths locally without drifting from Python
([Chapter 12](12_product_ui.md)).

---

## 10. How to run everything

| goal | command | source |
|---|---|---|
| full pipeline | README section 2, steps 1-10 | README |
| calibration tables for the product | `python -m api.calibration` | README section 2c |
| Python tests | `python -m pytest -q` | README section 2b |
| Streamlit browser QA | `pip install -r requirements-dev.txt`, `python -m playwright install chromium`, start Streamlit, then `python tests/browser_qa.py` | README section 2b |
| web tests | in `web/`: `npm test`, `npm run typecheck`, `npx playwright test` | README section 2c |
| regenerate API types / fixtures | `npm run gen:api`, `npm run gen:fixtures` | `web/package.json` |
| all three apps | `scripts/dev.sh` (or `scripts/dev.sh --prod`) | `scripts/dev.sh` |
| product without retraining | `scripts/fetch_models.sh` then `scripts/dev.sh` | README section 2d |

What `scripts/dev.sh` does, step by step:

1. Checks that `.venv` exists, Node is installed and is version 20 or newer.
2. Refuses to start if port 8000, 3000 or 8501 is already in use (`lsof`).
3. Runs `npm ci` in `web/` if `node_modules` is missing.
4. Starts uvicorn (API, 127.0.0.1:8000), Streamlit (8501, headless, usage stats off) and Next.js (3000; `next dev`,
   or `next build` + `next start` with `--prod`), each in its own process group (`set -m`).
5. Polls `/health` for up to 90 s and prints the three URLs.
6. On Ctrl-C, a `trap` sends TERM to every process group, so child processes (Next workers, uvicorn) stop too.

---

## 11. Git: one commit, and what is not in it

Source: `git log` and `git status` (read-only).

- Exactly one commit: `f4598c1`, 2026-11-01 21:56 +0530, author `chiraanthh` with the GitHub noreply address,
  message "Uplift modelling for targeted marketing: pipeline, evaluation, business simulation and app".
  178 files, 148,318 inserted lines.
- It contains `src/`, `app/`, `tests/` (except `tests/test_api.py`), `notebooks/`, `reports/` (tables, figures,
  markdown, Streamlit screenshots), `README.md`, `PLAN.md`, the requirements files, and from `logs/` only
  `logs/runs.csv` and `preregistration.sha256`.

**Ignored by design** (`.gitignore`): `.venv/`, `data/raw/`, `data/processed/`, `models/`, `logs/*` except
the two evidence files, `node_modules/`, `.next/`, Playwright result folders, `*.tsbuildinfo`, and `dist/`.
Data and models are large and regenerable; that is why a fresh clone cannot run the app tests
(section 9.1) and why the model bundle exists ([Chapter 12](12_product_ui.md)).

**Not committed yet** (untracked or modified after the commit): `api/`, `web/`, `scripts/`,
`tests/test_api.py`, `reports/tables/uplift_calibration.csv`, `reports/tables/uplift_calibration_summary.json`,
`reports/figures/uplift_calibration_hillstrom_b.png`, `reports/product_perf.json`, `reports/screenshots/web/`,
`reports/report_build/`; and modified: `.gitignore`, `README.md`, `requirements*.txt`, `tests/test_app.py`,
`app/views/persona.py`, `app/views/comparison.py`, `app/routes/story_persona.py`, four Streamlit screenshots.
In short: the whole product UI, the calibration and the switch of the Streamlit persona pages to the shared
scorer exist only in the working folder. If asked "is this on GitHub?", the honest answer is "the pipeline,
evaluation and evidence app are; the product layer is not committed yet".

---

## In 3 sentences

The project ran on an arm64 MacBook M4 with Python 3.11.15 and exact pins (`requirements.txt`,
`requirements-lock.txt`, `web/package.json`), with no GPU because every model is a CPU tree model. Training is
crash-safe through atomic, hashed, split-fingerprinted checkpoints, guarded against leakage by forbidden
columns and train-only encoders, and against a full disk by a 3 GB check before every heavy step, and every
fit is logged in `logs/runs.csv` (1,129 runs, 2.89 h, peak 6.69 GB). 92 pytest cases, 19 vitest tests and
13 Playwright tests check the maths, the apps and the Python/TypeScript parity, but only one git commit
exists and the product layer is not in it.

## Viva traps

1. **"If you rerun training after changing the split ratios, could an old model leak test rows?"**
   No. Every artifact stores the split fingerprint (a hash of the train and validation indices) and
   `src/train.py:load_current_artifact` reuses it only if the fingerprint matches the current split; evaluation
   refuses mismatched artifacts in `src/evaluate.py:_guarded_load`. Checkpoint folders are also named by the
   fingerprint.
2. **"Your laptop throttles. Doesn't that make runtimes and results irreproducible?"**
   Runtimes vary, results do not: LightGBM runs with `deterministic=True` and `force_row_wise=True` and fixed
   `random_state` (`src/config.py:LGBM_BASE_PARAMS`), and `n_jobs` is left out of the checkpoint hash.
   Runtimes are reported as measured, generated from `logs/runs.csv`, not typed.
3. **"Why didn't you use the RTX 3050 laptop you planned?"**
   The project switched to the M4 MacBook with an external fan. Gradient-boosted trees and the causal forest
   here run on CPU, so a GPU would not have changed results; the M4's risk was heat and sleep, handled with
   checkpoints, `caffeinate` and `UPLIFT_N_JOBS`.
4. **"How many tests pass on a fresh clone?"**
   Not all: models, predictions and data are not in git, so the app and API suites skip or fail without the
   pipeline outputs (22 failures were seen in the 1 Nov fresh-clone test, before the API suite existed; session notes). After the
   pipeline (or the model bundle for the API) they run.

## Self-test

1. Name the three mechanisms that make an interrupted `python -m src.train` safe to resume, and say what each
   one protects against.
2. Which columns are in `FORBIDDEN_FEATURES`, and why is `exposure` among them even though it is not an outcome?
3. From `logs/runs.csv`, how long did training seeds 47-71 take in total, and why is that so much less than
   seeds 42-46?
