# 13. Decision log

This chapter lists every decision in the project in time order. A row records:

- when the decision was made;
- what was decided;
- what else was on the table;
- why this option won;
- where the evidence lives;
- whether a later decision changed it.

Use it in the viva when someone asks "why did you do X and not Y?" or "when did you decide that?".

Think of it as a ship's logbook. The other chapters show where the ship ended up. The logbook shows each turn of the wheel and the weather that caused it. An examiner who finds a turn you cannot explain will assume it was luck or cherry-picking. This chapter is there so you can explain every turn.

## How to read the table

**Row IDs.** Every decision has an ID (D01, D02, ...). The "Later changed?" column says "changed by D50" when a later row reversed or refined it, and "No" when it held to the end. For bugs and reversals in more depth, see [Chapter 14](14_mistakes_and_fixes.md).

**Dates.** All dates are 2026, in Asia/Kolkata time (IST). They come from four places:

1. Transcript timestamps. These are exact to the minute.
2. File modification times (`stat` on `logs/*`, `reports/*`).
3. `logs/runs.csv` row timestamps.
4. The single git commit `f4598c1` (2026-11-01 21:56 +0530).

Decisions made before any Claude Code session are marked "approx." with the basis given.

**Transcript shorthand.** The guide requires transcript citations of the form "session transcript (Claude Code), date". To keep the tables readable:

- **T1** stands for ~/.claude/projects/-Users-chiraanths-Desktop-lockin/179d0427-5525-498a-859f-9916300a7413.jsonl. It covers Phases 0 to 5, from 28 Oct 19:07 to the early hours of 29 Oct.
- **T2** stands for ~/.claude/projects/-Users-chiraanths-Desktop-lockin/057a04ae-c1cd-4dce-b5f1-1738c1ab32a2.jsonl. It starts at 28 Oct 22:00 as a continuation of T1 and runs to 5 Nov. It covers Phases 5 to 8, the examiner routes, git, the product UI, calibration and the report.
- "T1 19:24" in a row means session transcript (Claude Code) T1 at 19:24 IST on that row's date.

Two other transcripts in the same folder belong to other projects and were ignored:

- 77d5bd51...jsonl, dated 27 Sep 2026, has no uplift content.
- 8f5b194e...jsonl, from 29 Oct 17:14, is about another tool.


**Who decided.** "User brief" means the decision came from a pasted brief you wrote. "Assistant" means the AI made the call while building and reported it, and you accepted it by continuing. Know which is which: an examiner may ask "was that your choice?".

## The timeline at a glance

```mermaid
flowchart TD
    P["Planning, approx. before 28 Oct 19:07<br/>topic, datasets, methods, machine"] --> A["28 Oct 19:07 to 19:40<br/>Phases 0 to 3: data, EDA, split, naive + T-learner, first app"]
    A --> B["28 Oct 19:58 to 23:30<br/>Phases 4 to 5: S, CT, causal forest, 5 seeds, Criteo 30%"]
    B --> C["29 Oct 16:46 to 17:25<br/>Phases 6 to 7: Holm, rupee simulation, SHAP, 5-page app"]
    C --> D["29 Oct 17:28 to 18:16<br/>Phase 8: pre-registered 30 seeds, validation budgets, cost fix, personas v2"]
    D --> E["30 Oct 21:23 to 21:52<br/>Examiner routes, screenshots, small fixes"]
    E --> F["1 Nov 21:56 commit, 2 Nov 10:35 push"]
    F --> G["2 Nov 17:22 to 20:10<br/>Product UI: FastAPI + Next.js"]
    G --> H["2 Nov 20:48 to 21:23<br/>Calibration, one scoring source, speed, offline, bundle"]
    H --> I["4 to 5 Nov<br/>Lab report .docx"]
```

## A. Planning stage (outside Claude Code)

These come from your planning list (in the writer guide) and from `PLAN.md`. `PLAN.md` was saved into the repo at 28 Oct 22:25 (T1 22:25; the assistant found no plan file at 22:25, then wrote it). Its content predates the build: the Phase 0 to 3 brief at 28 Oct 19:07 already relies on it. So these rows are dated "approx. before 28 Oct 19:07".

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D01 | approx. before 28 Oct 19:07 | Topic is marketing (approved by faculty). Uplift modelling instead of plain ad-click prediction; the click/response model is kept as the "naive" baseline. | A standard click or response classifier as the whole project | Targeting likely buyers wastes budget on people who buy anyway; uplift targets people the campaign changes (`PLAN.md` §0, §11) | planning list; `PLAN.md` §1 "Baseline" | No |
| D02 | approx. | Solo project, no deadline; the priority is the best results to present, plus resume value | Team project | Author's choice | planning list; `PLAN.md` §1 "Team: Solo" | No |
| D03 | approx. | Datasets: Criteo Uplift v2.1 (scale), Hillstrom (readable features), X5 RetailHero optional | X5/Lenta as a main dataset; an Indian randomised dataset | No Indian randomised marketing dataset exists; Criteo gives size, Hillstrom gives features you can explain | `PLAN.md` §2 | X5 dropped (`PLAN.md` §15 "X5 RetailHero was not added") |
| D04 | approx. | Rupee framing as stated assumptions, with data labelled international | Present results in dollars only | Indian retailer scenario for the audience; honest because every ₹ value is labelled an assumption | `PLAN.md` §1 "Framing" | No (refined by D53 and D57) |
| D05 | approx. | Machine: planned Victus (RTX 3050) for training, then switched to a MacBook M4 with an external fan. Checkpoints and resume because of that. | Victus; Colab (`PLAN.md` §8 lists session limits) | GPU not needed (tree models on CPU); a fanless laptop can throttle or sleep, so long jobs must survive a stop | planning list; Phase 0 to 3 brief (T1 19:07) already names "MacBook M4" | `PLAN.md` §1 still says Victus; the deviation is recorded in README §8 |
| D06 | approx. | Methods: T-learner, S-learner, class transformation, causal forest (planned as the main method) | Only one method | Compare simple meta-learners with an advanced forest | `PLAN.md` §1, §5 | Changed by D38 (forest reframed as comparator) |
| D07 | approx. | Outcomes: Criteo trains on visit, prices conversions; Hillstrom trains on spend, with visit secondary | Conversion everywhere | Visit is frequent and stable; money needs conversion or spend | `PLAN.md` §1 "Outcomes" | Changed by D12 (visit primary on Hillstrom) and D42 (Hillstrom priced on visits) |
| D08 | approx. | Primary Hillstrom experiment: Mens e-mail vs no e-mail (A); Womens (B) secondary | B primary | "Historically strongest effect, moderate" confidence (`PLAN.md` §2) | `PLAN.md` §2 | Changed by D50 (B became the primary pair) |
| D09 | approx. | Evaluation plan: 60/20/20 split stratified on treatment x outcome; test touched once; 5 repeated splits; bootstrap bands | One split | Small Criteo control group and noisy effects need repeats and bands (`PLAN.md` §11) | `PLAN.md` §5 | Extended by D50 (30 seeds on Hillstrom) |
| D10 | approx. | UI: Streamlit, run locally | A web framework from day one | Fast to build, enough for a demo | `PLAN.md` §1 "UI" | Kept for evidence; a separate product UI was added by D71 |

## B. Phases 0 to 3 (28 Oct, 19:07 to 19:40)

Brief pasted at T1 19:07. The assistant reported completion at T1 19:40.

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D11 | 28 Oct 19:07 | Build order: a "safety net" first (naive LightGBM + T-learner + Qini + one app page) before anything fancy | Build every model at once | Guarantees a working result early (`PLAN.md` §5 Phase 3) | user brief, T1 19:07 | No |
| D12 | 28 Oct 19:07 | Visit is the main outcome for curves; spend for profit; conversion secondary | Spend as main (D07) | Visit has enough events to rank models | user brief, T1 19:07 | Refined by D42 |
| D13 | 28 Oct 19:08 | Project lives in `lockin/aiml EL/uplift-project`; the venv was recreated there | Keep the first location | You asked mid-task for an "aiml EL" folder; a venv breaks if moved | T1 19:08 | No. The space in the path later broke a `file://` URL ([Chapter 14](14_mistakes_and_fixes.md)) |
| D14 | 28 Oct 19:11 to 19:17 | Criteo comes from the official Hugging Face copy, sha256-verified, read in chunks with a seeded Bernoulli sample | sklift's `fetch_criteo(percent10=True)`; Criteo's own URL | Both returned HTTP 404 (T1 19:11; logged in `reports/cleaning_log.md`) | `src/config.py` (comment and fallback URL), `src/data.py:_criteo_from_raw`, `src/data.py:download_file` | No |
| D15 | 28 Oct 19:15 to 19:19 | Write own metrics (`qini_curve`, `qini_coef`, `auuc`, `uplift_at_k`, deciles), cross-checked against sklift to 1e-9 | Use sklift's metric functions directly | `PLAN.md` §4: sklift last released 2022 and may break; owning the code means you can explain it | `src/metrics.py:qini_coef`, `tests/test_metrics.py` | Tie handling for top-k changed by D55 |
| D16 | 28 Oct 19:17 | `exposure` (and `segment`, all outcomes) blocked as features | Use exposure as a feature | Exposure happens after treatment, so using it leaks the answer | `src/features.py:feature_columns`, `reports/cleaning_log.md` | No |
| D17 | 28 Oct 19:17 | Exact duplicate rows kept (4,349 in A, 4,438 in B, 187,063 in Criteo); the `Surburban` typo kept | Drop duplicates; fix the typo | Duplicates are separate customers with coarse features; dropping them could bias the arms. The typo is a consistent label. | `reports/cleaning_log.md` | Display only: the app shows "Suburban" (D67) |
| D18 | 28 Oct 19:17 | Hillstrom split into two clean experiments: A keeps Mens vs No e-mail (drops 21,387 rows), B keeps Womens vs No e-mail (drops 21,307) | A three-arm model | Each is a clean binary randomised experiment | `reports/cleaning_log.md`, `src/data.py:clean_hillstrom` | No |
| D19 | 28 Oct 19:18 | Split stratified on treatment x visit, fixed seed | Stratify on treatment only | Keeps the rare outcome balanced per arm | `src/split.py:strat_key`, `src/split.py:make_split` | No |
| D20 | 28 Oct 19:20 | Crash-safe checkpoints (one per tuning candidate), tested by killing Criteo training after 4 models and resuming | No checkpoints | Fanless laptop (D05) | T1 19:20; `src/utils.py:save_checkpoint`, `src/models.py:tune_lgbm` | No |
| D21 | 28 Oct 19:25 | EDA and the SMD randomisation check run on all rows, test rows included | EDA on train rows only | Purely descriptive, nothing feeds the models. You accepted this at T1 19:58 ("intentional, descriptive only. Keep it") | T1 19:40 report; `src/eda.py:smd_table` | No |
| D22 | 28 Oct 19:29 | Check Streamlit with its headless `AppTest`, not a browser screenshot | Headless Chrome or Brave screenshot | Headless screenshots hung | T1 19:27 to 19:29 | Changed by D62 (Playwright browser QA) |
| D23 | 28 Oct 19:34 to 19:37 | Leakage guard: every model stores a fingerprint of its train and validation indices. Evaluation refuses stale models; training retrains them. | Trust file names | The reviewer flagged a path where a changed split could silently reuse old models | `src/split.py:split_fingerprint`, `src/train.py:load_current_artifact`, `src/evaluate.py:_guarded_load` | No |
| D24 | 28 Oct 19:07 to 19:40 | First app defaults: ₹5 per contact for every dataset, ₹500 per conversion, 30% margin on Hillstrom spend; the assistant added ₹85 per $ | Per-dataset costs | Simple defaults from the brief; Hillstrom spend is in dollars | user brief, T1 19:07; T1 19:40 report | Cost changed by D53; Hillstrom value changed by D42 |
| D25 | 28 Oct 19:40 | Extra models beyond the brief: a naive spend regressor and conversion models for every dataset | Only what the brief listed | Needed for profit per conversion | T1 19:40 report | No |

## C. Phases 4 to 5 (28 Oct, 19:58 to 23:30)

Brief pasted at T1 19:58. The 5-seed results were reported at T2 23:30.

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D26 | 28 Oct 19:58 (built 20:11) | Criteo sample raised from 10% to 30%: 4,195,302 rows. The chunk size is fixed at 500,000 because changing it changes the sample. | Keep 10%; "3M to 5M if RAM allows" (`PLAN.md` §2) | Phase 3 used only 0.79 GB peak RAM at 10% (T1 19:24), so there was headroom | `src/config.py` (`CRITEO_SAMPLE_FRAC`, chunk comment), `reports/cleaning_log.md` | No |
| D27 | 28 Oct 19:58 | Delete the raw CSV after the parquet is verified. Heavy steps abort below 3 GB free disk. | Keep raw files | About 7.4 GB free disk | user brief T1 19:58; `src/data.py:verify_and_delete_raw`, `src/utils.py:check_disk` | Product phase used a 2 GB abort line (D74) |
| D28 | 28 Oct 19:58 | Class transformation: the transformed outcome z = y(t-p)/(p(1-p)) everywhere; the standard 50/50 version only on Hillstrom | Standard CT on Criteo | Criteo is 85/15 treated, so standard CT is biased there | `src/models.py:TransformedOutcomeModel`, `src/models.py:ClassTransformationModel`, `src/config.py:models_for` | No |
| D29 | 28 Oct 20:01 to 20:04 | Causal forest via EconML `CausalForestDML` 0.17.0 | causalml `CausalRandomForestRegressor` (the brief's fallback) | EconML installed cleanly on arm64, so the fallback was not needed | T1 20:01 to 20:04; `src/models.py:make_causal_forest` | No |
| D30 | 28 Oct 20:05 to 20:24 | Forest propensity model: both a constant prior and an LGBM classifier were tried and logged; the chosen Criteo setting was `min_samples_leaf` 100 with `model_t` lgbm | One fixed propensity | Randomised data, so the propensity is known; the measured difference was tiny (`reports/phase5_summary.md`) | `reports/tables/cf_scaling.csv` (params column), `src/models.py:tune_causal_forest` | No |
| D31 | 28 Oct 20:18 to 20:32 | Forest size from a scaling ladder (200K, 400K, 800K, 1.6M, 3.2M) with caps of 2 h and 10 GB in a child process. The 3.2M rung was capped at the 2,517,180-row train split (238 s, 4.90 GB, val Qini 0.0945), so the forest uses the full train split. | A fixed small sample | Know the cost before committing; caps protect the laptop | `reports/tables/cf_scaling.csv`, `src/cf_scaling.py:ladder_rungs`, `src/utils.py:run_with_limits` | No (no rung hit a cap) |
| D32 | 28 Oct 19:58 | LightGBM grid gets `num_leaves` 7 and 15 | Keep the Phase 3 grid | In Phase 3 Criteo picked 31, the smallest value tried (T1 19:40) | `src/config.py` (grids), `reports/tables/tuning_criteo.csv` | No |
| D33 | 28 Oct 19:58 | 5 repeated splits (seeds 42 to 46), each fully retrained, each test set scored once | One split | Variance across splits | `src/config.py` (`EVAL_SEEDS`), `logs/runs.csv` (train rows for seeds 42-46, 28 Oct 20:16 to 23:07) | Hillstrom extended by D50 |
| D34 | 28 Oct 20:18 | Verdict rule: Nadeau-Bengio corrected resampled t CI. "Significant" only when the CI excludes 0. Bootstrap bands on the seed-42 test set only (200 resamples). | Plain t-test; bootstrap CIs as verdicts | Overlapping training sets make a plain t-test overconfident | `src/metrics.py:corrected_resampled_ci`, `src/metrics.py:bootstrap_qini_bands` | Changed by D39 (Holm added) |
| D35 | 28 Oct 20:20 | The Phase 5 summary is generated from the CSVs by code, so every "significant" comes from a CI | Hand-written summary | Wording cannot drift from numbers; a test checks it | `src/report.py:write_summary`, `tests/test_phase5.py` | Extended by D58 (README autogen) |
| D36 | 28 Oct 20:53 | Delete stale Phase 3 outputs (old 10%-Criteo tables, PNGs, predictions, models) | Leave them | Nothing should quietly read old 10% results | T1 20:53 | No |
| D37 | 28 Oct 22:20 | After the session ended mid-run, resume only missing seed/model combos, detached with `nohup caffeinate -i`, and chain evaluate, report and pytest in `logs/after_train.sh` | Restart all training | Checkpoints existed; the detached job survives a session end | user brief T2 22:19; T2 22:21; `logs/train_p5_resume.out`, `logs/after_train.sh` | No (used again in D50) |

### Phase 5 outcome, which drove what came next

At T2 23:30 (28 Oct) the 5-seed report said:

- all five uplift models "significantly" beat naive on Hillstrom B / visit;
- the S-learner beat naive on Criteo / visit;
- naive beat the T-learner and the transformed outcome on Criteo / conversion;
- the causal forest never significantly beat naive.

No multiple-comparison correction had been applied yet. The assistant flagged this itself ("Treat it as weak evidence").

## D. Phases 6 to 7 (29 Oct, 16:46 to 17:25)

Brief pasted at T2 16:46. Report at T2 17:18.

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D38 | 29 Oct 16:46 (`PLAN.md` edited 17:11) | Reframe: meta-learners are the main result, the causal forest is an "advanced comparator" | Keep the forest as the headline | It never significantly beat naive at 5 seeds | user brief T2 16:46; `PLAN.md` §1 "reframed 2026-10-29", §15 | No |
| D39 | 29 Oct 16:46 to 16:52 | Holm-Bonferroni across the uplift models within each dataset/outcome pair. Three tiers: significant (CI excludes 0 and Holm p < 0.05), marginal, noise. | Raw CIs only; Bonferroni | 5 models tested per pair inflates false wins | `src/metrics.py:holm_adjust`, `src/metrics.py:corrected_resampled_p`, `src/evaluate.py:tier`, `reports/tables/vs_naive.csv` | No. Its result triggered D50. |
| D40 | 29 Oct 17:14 | Random gets its own "baseline" tier, outside the Holm family | Count random like a model | Random is a reference line, not a candidate | T2 17:14; `src/evaluate.py:tier`; README §4 | No |
| D41 | 29 Oct 16:46 | Hillstrom conversion and spend are exploratory, never headline | Report them as results | 19 to 57 buyers per arm per test split (T1 report; `reports/phase5_summary.md`) | user brief T2 16:46 | No |
| D42 | 29 Oct 16:46 to 16:57 | Hillstrom profit prices incremental visits: value per visit = control-arm spend / control-arm visits on seed-42 train rows x ₹85/$, giving ₹504.21 (A) and ₹548.24 (B). Criteo prices conversions at ₹500. | Margin % on spend; price conversions on Hillstrom | Too few Hillstrom buyers to price conversions reliably | `reports/tables/sim_assumptions.json`, `src/simulate.py:value_per_visit_usd` | No |
| D43 | 29 Oct (before profits were computed) | Criteo customers are ranked for profit by the visit models; the conversion ranking is a sensitivity check | Rank by conversion models | `PLAN.md` says "train on visit, profit sim on conversion"; chosen before any profit was seen | T2 17:18 report; README §8 | No |
| D44 | 29 Oct 16:57 | Budget grid 1% to 100%; the best budget is marked "unstable" (curve only) when its spread across seeds is more than 20 points | Always show one recommended budget | Noise can produce a fake optimum (`PLAN.md` §8 fallback) | `src/simulate.py:spread`, `src/simulate.py:summarise` | Rule changed by D61 |
| D45 | 29 Oct 16:57 | Phase 6 picked the best budget on the test splits themselves | Validation | Not considered at the time | T2 17:18 report | Changed by D52 (this was the optimistic error) |
| D46 | 29 Oct 16:59 to 17:01 | Explanations: SHAP on an LGBM surrogate fitted to the S-learner's predicted uplift (surrogate R² reported on test); EconML forest importance; model-free segment uplift with 95% CIs; Cochran's Q per variable with Holm (an extra) | SHAP directly on the S-learner; permutation importance (kept as fallback) | SHAP on a difference of two predictions is awkward; the surrogate explains the uplift directly. The segment table is the causal evidence. | `src/explain.py:fit_surrogate`, `src/explain.py:segment_uplift`, `src/explain.py:heterogeneity_test`, `reports/explain_summary.md` | No |
| D47 | 29 Oct 16:46 to 17:06 | Persona rules v1, as written in the brief: Persuadable = uplift above the 70th percentile; Sleeping dog = uplift < 0; Sure thing = baseline above the 70th percentile and uplift below the median; Lost cause = everything else | Other cut-offs | Your brief | user brief T2 16:46; T2 17:06 | Changed by D56 (medium-uplift customers fell into Lost cause, 58%) |
| D48 | 29 Oct 17:04 | App split into one module per page (`app/views/`), 5 pages | One long script | Easier to test and change | `app/views/common.py` | Re-routed by D62 |
| D49 | 29 Oct 17:07 to 17:12 | Pin `shap` and `scipy`; clean-install test in a throwaway `/tmp` venv; `pip cache purge` (520 MB) first | Skip the clean install | Disk had fallen to 4.8 GB; the test proves `requirements.txt` works | T2 17:08 to 17:18; `logs/clean_install.out`; README §8 | No |

### Phase 6 outcome

At T2 17:18 the assistant reported "After the Holm correction, no uplift model significantly beats naive anywhere."

`reports/tables/vs_naive.csv` still shows this. Of 34 model-vs-naive comparisons (random excluded):

- 9 had a raw CI excluding 0;
- after Holm: 1 significant (Criteo / conversion T-learner, worse), 8 marginal (6 better, 2 worse), 25 noise.

This is re-derived from the `tier` and `mean_diff` columns. On Hillstrom B / visit the five models had raw p 0.0104 to 0.0247 and Holm p 0.0519 to 0.0542.

## E. Phase 8 (29 Oct, 17:28 to 18:16)

Brief pasted at T2 17:28. Report at T2 18:16.

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D50 | 29 Oct 17:30:14 | Pre-registered 30-seed extension (seeds 42 to 71) for Hillstrom A and B / visit only. Written before any split or model for seeds 47 to 71 existed; sha256 recorded; code hashes frozen; commitment to report any result. Criteo stays at 5 seeds. | Stop at 5 seeds and report "marginal"; add seeds without registering; add Criteo seeds (about 25 min per seed) | 5 seeds give the t-test only 4 degrees of freedom. The registration limits optional stopping and openly discloses the interim look. | `reports/preregistration.md`, `logs/preregistration.sha256` (both 17:30), `logs/runs.csv` (seed 47+ train rows from 17:30) | No (no further seeds, as committed) |
| D51 | 29 Oct 17:30 | In the registration, Hillstrom B / visit is the "primary pair" and A the "secondary pair". This reverses D08. | Keep A primary | B was where the 5-seed signal was | `reports/preregistration.md` "Primary pair" | No. It is a data-informed choice: know it for the viva (see Viva traps). |
| D52 | 29 Oct 17:36 to 17:42 | Budgets chosen on VALIDATION predictions per seed and scored on TEST. The "best uplift plan" (model, budget) pair is also chosen on validation. Test-chosen numbers are kept only as `optimistic_superseded_*` columns. | Test-chosen budgets (D45) | Choosing on the test set and then reporting the test profit is selection on test | `src/simulate.py:choose_on_validation`, `src/evaluate.py:predict_split` (`--score-val`), `reports/tables/profit_summary.csv` | No |
| D53 | 29 Oct 17:40:53 | Per-dataset contact cost: ₹5 per e-mail (Hillstrom), ₹0.2 per display impression (Criteo). Both labelled assumptions everywhere. | Keep ₹5 for Criteo | ₹5 per impression is a ₹5,000 CPM. At ₹5 Criteo profits were hugely negative (T2 16:57). Contacting everyone breaks even at only ₹0.59 per impression (`reports/tables/break_even_cost.csv`, random row, 0.5856). | `src/config.py` (`DEFAULT_COST_PER_CONTACT`), `src/simulate.py:default_cost`, `reports/preregistration_deviations.md` | No |
| D54 | 29 Oct 17:42 | Cost crossover analysis: on a cost grid (Hillstrom ₹1 to 50, Criteo ₹0.05 to 2), find where the best uplift plan beats both blanket send and naive | One cost only | Shows where targeting pays, not just whether | `src/simulate.py:cost_curve`, `src/simulate.py:crossover`, `reports/tables/cost_crossover.csv` | Wording refined by D60 |
| D55 | 29 Oct 17:44:24 | Fix the top-k tie handling (`_expected_cumsums`) after registration, and record it as a deviation rather than leaving a known bug | Leave the bug to keep hashes frozen | It biased Criteo profit numbers; the registered Qini test does not use the changed functions | `src/metrics.py:_expected_cumsums`, `reports/preregistration_deviations.md` | No |
| D56 | 29 Oct 17:45 | Persona rules v2: Sleeping dog = uplift < 0. Otherwise a 2x2 split on uplift (median among uplift >= 0) and baseline (median), giving Persuadable, Persuadable (high base), Sure thing and Lost cause. Shares: Persuadable 21.8%, Persuadable (high base) 28.0%, Sure thing 21.6%, Lost cause 28.2%, Sleeping dog 0.4%. | Keep v1 (D47) | v1 put 58% in Lost cause; the acceptance check wanted no class over 45% | `src/explain.py:persona_thresholds`, `src/explain.py:persona_label`, `reports/tables/persona_thresholds.json` | Scale changed in the product by D82 |
| D57 | 29 Oct 17:28 | Rupee and source labels everywhere ("Rupee values are assumptions. Data is international (US/EU).") | Small print only | Honesty about the ₹ framing (D04) | user briefs T2 16:46, 17:28 | No |
| D58 | 29 Oct 17:48 | README results are generated by `python -m src.report` between `AUTO` markers; running it twice gives an identical README | Hand-copied numbers (Phase 6 did this) | No number can go stale or be mistyped | `src/report.py:write_readme`, `src/report.py:readme_block`, `tests/test_phase8.py` | Runtimes added by D63 |
| D59 | 29 Oct 18:13 | Deviations go in a separate file (`reports/preregistration_deviations.md`) with times and new hashes. The registration file stays untouched. A robustness check doubles every 30-seed Holm p (two looks): the largest becomes 0.0066, still < 0.05. | Edit the registration | A registration that is edited is worthless | `reports/preregistration_deviations.md`, `reports/tables/vs_naive_30seed.csv` | No |
| D60 | 29 Oct 18:14 | Report the crossover as a window (Hillstrom B: from ₹10 to ₹45, peak +₹50,369 per split at ₹26, 29 of 30 splits ahead) and relabel break-even | "Above ₹X uplift wins" | On Hillstrom B uplift wins inside a band, not above a threshold | `reports/tables/cost_crossover.csv` (`crossover_cost_mean_curve` 10, `ahead_window_end` 45, `peak_advantage_mean` 50,369, `splits_ahead_at_peak` 29) | No |
| D61 | 29 Oct (Phase 8) | "Unstable" budget rule with 30 seeds: the 10th to 90th percentile range of chosen budgets is wider than 20 points | Min to max (D44) | With 30 seeds, min to max is driven by single outliers | README §8 | No |

### Phase 8 outcome

At T2 18:16 the 30-seed verdicts arrived (`reports/tables/vs_naive_30seed.csv`).

- **Hillstrom B / visit:** all five uplift models are significant after Holm, with Holm p 0.0014 to 0.0033 and 29 or 30 wins out of 30.
- **Hillstrom A:** no model beats naive. The standard CT is "marginal" worse (raw p 0.037, Holm 0.185).

The assistant also corrected two earlier claims:

- "S-learner beats blanket send by ₹7,841" (T2 17:18);
- "₹106K vs ₹43K at ₹20".

Both had used test-chosen budgets (T2 18:16). See D52 and [Chapter 14](14_mistakes_and_fixes.md).

## F. Examiner routes and small fixes (30 Oct, 21:23 to 21:52)

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D62 | 30 Oct 21:26 to 21:37 | One Streamlit app with `st.navigation` and explicit URL paths: `/` landing, `/story` (5 steps, `?step=N`), `/story-persona`, `/glossary`, analyst pages under `/analyst-*`. Real-browser QA with Playwright. | A second app; the old sidebar radio | An examiner needs a guided path; deep links let you jump to a step | T2 21:23 brief, 21:37 report; `app/streamlit_app.py`, `app/routes/story.py:current_step`, `tests/browser_qa.py:main` | No |
| D63 | 30 Oct 21:30 | README run times generated from `logs/runs.csv` and the stage logs, not typed by hand | Hand estimates | Same reason as D58 | `src/report.py:readme_runtimes_block`, `src/report.py:last_run_seconds` | No |
| D64 | 30 Oct 21:24 | Disk cleanup limited to what you authorised (pip cache, `__pycache__`, empty checkpoint folders, about 225 MB). The 15 GB uv cache outside the project was left to you. | Delete the big outside cache | Not the assistant's to delete | T2 21:24 to 21:37 | No |
| D65 | 30 Oct 21:40 | Playwright goes in a new `requirements-dev.txt`; `requirements.txt` stays runtime-only | Add it to `requirements.txt` | Your request; keeps the runtime install small | `requirements-dev.txt`; README §2b | No |
| D66 | 30 Oct 21:39 | Planner defaults: Hillstrom B, S-learner, 20% budget, ₹5 per e-mail | Random was the default list strategy | A demo should open on the headline case | your brief T2 21:39; `app/views/planner.py:render` | No |
| D67 | 30 Oct 21:43 to 21:50 | App tables use short names ("CT (...)" plus a caption); the verdict column is dropped because the badge shows it; the area shows "Suburban" | Long names that clip | The screenshot review found clipping (see [Chapter 14](14_mistakes_and_fixes.md)) | T2 21:52 report | No |

## G. Git (1 to 2 Nov)

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D68 | 1 Nov 21:55 to 21:56 | One commit `f4598c1` under your GitHub noreply identity, with no AI attribution. `.gitignore` excludes `data/`, `models/` and `.venv/`, but allows `logs/runs.csv` and `logs/preregistration.sha256` because the README cites them. The README's local path is replaced with `git clone`. | Many commits; commit data and models | Your request ("no trace of claude code in author"); data licence and size | `git log` (one commit, 2026-11-01 21:56 +0530, 178 files); T2 21:56 | No |
| D69 | 1 Nov 21:56, then 2 Nov 10:35 | The push was blocked by the permission system. The assistant did not work around it; you ran `gh repo create ... --private --push` yourself. The repo is private. | Find another way to push | Respect the block | T2 21:56; 2 Nov 10:35 bash input | No |
| D70 | 2 Nov 10:36 | Do not add a second commit to make clone tests skip; offer it instead | Fix it unasked | You had not asked for more commits | T2 10:36 | Still open (see [Chapter 14](14_mistakes_and_fixes.md)) |

## H. Product UI (2 Nov, 17:22 to 20:10)

Brief pasted at T2 17:22. Report at T2 20:10.

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D71 | 2 Nov 17:22 | A separate product: FastAPI (`api/`) plus Next.js App Router, TypeScript, Tailwind, shadcn/ui and Recharts (`web/`). Streamlit stays unchanged as the evidence app. `scripts/dev.sh` starts all three. | Turn Streamlit into the product | Streamlit cannot give a polished marketer UI; keeping the evidence app unchanged protects the verified results | your brief T2 17:22; README §2c | No |
| D72 | 2 Nov 17:22 | Product scope: Hillstrom B only. Score = mean of the 30 seed S-learners, spread = std across seeds; naive = mean of 30 naive models. Criteo is excluded (anonymised features), as stated on About. | Seed 42 only; include Criteo | 30 seeds is where the evidence is; Criteo features cannot be explained to a marketer | `api/scoring.py:Ensemble.per_seed`, `api/engine.py:Engine.score` | Calibration added by D79 |
| D73 | 2 Nov 17:32 | Decisions recorded before coding: | | | T2 17:32 | |
| | | (a) reasons come from the seed-42 surrogate, which fits the 30-seed mean with R² 0.86 (vs 0.998 for seed 42); | train a new surrogate | no retraining allowed | | No |
| | | (b) persona shares counted from the scored rows (Sleeping dog 1.4% there vs 0.4% in the saved table); | reuse the saved shares | the averaged score shifts them | | Scale changed by D82 |
| | | (c) the ₹5 default is kept even though targeting loses there; | raise the default | do not tune defaults to flatter the model | | No |
| | | (d) persona bars instead of a donut | donut | values are close | | No |
| | | (e) the model-valued "vs naive" comparison is labelled circular | hide it | honesty | | Removed by D81 |
| D74 | 2 Nov 17:32 and 19:40 | When free disk fell below your 2 GB limit (about 916 MB, then 1.8 GB), stop and ask. You approved `npm cache clean --force`, which freed about 4.5 GB. | Delete things unasked | Your brief said abort under 2 GB | T2 17:32, 19:40, 19:45; README §8 | No |
| D75 | 2 Nov 19:46 to 19:49 | Replace shadcn's `cn` dependency (an unknown npm package literally named `cn`) with the standard `clsx` + `tailwind-merge` helper. Move the shadcn CLI to dev dependencies. Pick a teal-and-orange chart palette after the validator failed the first one. | Keep the generated code | Supply-chain caution; colour-blind safety | `web/lib/utils.ts:cn`, T2 19:46 to 19:48 | No |
| D76 | 2 Nov 19:28, 19:49 | Plan maths lives once in Python (`api/planning.py:compute_plan`) and is mirrored line by line in `web/lib/plan.ts:planFromPrepared` so sliders run in the browser. Parity is proved by fixtures to 1e-9. | Call the API on every slider move | Instant sliders; the parity test stops drift | `api/export.py:write_fixtures`, `web/tests/plan.test.ts`, `tests/test_api.py:test_plan_endpoint_matches_parity_fixtures` | Updated by D79 |
| D77 | 2 Nov 20:08 | New pins added without reordering the lock file (additions-only diff): `fastapi==0.162.0`, `pydantic==2.14.2`, `uvicorn==0.54.0`, `python-multipart==0.0.32` | Regenerate the lock file | Easy review | `requirements.txt`, `requirements-lock.txt` | No |
| D78 | 2 Nov 19:34, 20:10 | Top-3 reasons use a vectorised rewrite of `src.explain.reason_items`, tested equal to it | The pandas loop | The loop added about 20 s on 50,000 rows | README §8; `api/scoring.py:top_k_contributions`, `tests/test_api.py:test_reasons_are_the_surrogates_top_shap` | No |

## I. Calibration and product hardening (2 Nov, 20:48 to 21:23)

Brief pasted at T2 20:48 (you marked calibration "critical"). Report at T2 21:23.

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D79 | 2 Nov 20:50 to 20:51 | Calibrate predicted uplift to measured uplift. Per seed, on its test rows: 10 deciles of predicted uplift, measured = treated minus control visit rate. An isotonic (monotone) map is fitted on the 300 pooled points (30 seeds x 10). Result: slope 0.996, intercept +0.36 pp; mean predicted 4.20 pp vs measured 4.54 pp. | Linear recalibration; no calibration | Raw model uplift drove money KPIs, so the money needed to match what the experiment measured | `api/calibration.py:build`, `api/calibration.py:fit_map`, `reports/tables/uplift_calibration_summary.json` | No |
| D80 | 2 Nov 21:23 | Rank customers by the RAW score, value them with the CALIBRATED score | Rank by calibrated | The isotonic map is flat in places, so ranking by it would create ties; it never reverses order | T2 21:23; `api/planning.py:compute_plan` | No |
| D81 | 2 Nov 20:52 to 21:01 | Remove the model-valued "vs naive" KPI. Replace it with a "Measured on the held-out experiment" card (e-mail everyone, naive plan, best uplift plan per 1,000 customers, plus the 30-seed verdict). "Vs e-mailing everyone" stays, labelled "model estimate". The card reads `reports/tables/cost_curve_by_seed.csv` (the brief said `reports/tables/cost_crossover.csv`, which has no per-cost profits) and interpolates at cost / value. | Keep the circular KPI | Valuing naive's ranking with the uplift model's own estimates makes uplift win by construction | `api/planning.py:measured_at`, `web/lib/plan.ts:measuredAt`, `web/components/plan/kpis.tsx:MeasuredCard` | No |
| D82 | 2 Nov 21:02 to 21:03 | Personas in both apps use CALIBRATED uplift against the existing thresholds | Raw uplift; refit the thresholds | The bottom decile is predicted 0.08 pp but measured 1.21 pp (`reports/tables/uplift_calibration_summary.json`), so "Sleeping dog" on the raw scale misleads | `api/scoring.py:Ensemble.label` | Open: thresholds not refitted on the calibrated scale (T2 21:23) |
| D83 | 2 Nov 21:02 to 21:03 | One scoring source: `api/scoring.py` is imported by the API and by both Streamlit persona pages, so the same customer gets the same label in both apps | Keep Streamlit on seed 42 | The two apps could label the same customer differently | `api/scoring.py:get_ensemble`, `app/views/persona.py:render`, `tests/test_app.py`; README §8 | No |
| D84 | 2 Nov 20:53 to 20:58 | Lazy reasons: `/score` returns reasons for the top 500 only, and `POST /reasons` fills in others on row expand (POST only, with id and features, because the API keeps no state). Columnar JSON, probabilities rounded to 8 decimals. | Reasons for every row; GET by id | 50,000 rows took about 41 s and 37 MB before (T2 19:34) | `api/engine.py:Engine.score`, `api/engine.py:Engine.reasons_for`, `reports/product_perf.json` | No |
| D85 | 2 Nov 20:54 to 21:18 | Offline demo: fonts self-hosted by `next/font` at build; Swagger UI 5.34.1 served from `api/static/swagger/`; the offline e2e test blocks every non-localhost request | Playwright `offline: true` | `offline: true` also blocks localhost (verified at T2 21:17) | `web/app/layout.tsx`, `api/main.py:docs`, `web/tests/e2e/offline.spec.ts` | No |
| D86 | 2 Nov 21:06 to 21:09 | Model bundle: `scripts/package_models.sh` builds `dist/uplift-models-v1.tar.gz` (5.9 MB, 133 files plus a manifest). `scripts/fetch_models.sh` verifies the checksum and manifest, refuses unsafe paths, and accepts a local path. The GitHub release was not created. | Commit models to git; create the release unasked | Outward-facing step left to you | T2 21:23; `scripts/package_models.sh`, `scripts/fetch_models.sh`, README §2d | Open: release not yet published |
| D87 | 2 Nov 21:01 | Sample-data honesty label: "Demo customers from the experiment; scores slightly optimistic." | No label | Most of the other 29 models were trained on those rows | `api/engine.py` (`SAMPLE_LABEL`); T2 21:23 | No |
| D88 | 2 Nov 21:23 | `web/AGENTS.md` and any `CLAUDE.md` are git-ignored | Commit them | `next dev` writes `AGENTS.md`; neither belongs in the repo | `web/.gitignore` | No |
| D89 | 2 Nov 21:23 | Nothing after 1 Nov is committed (`api/`, `web/`, `scripts/` untracked) | Commit as you go | No commit was requested | `git status` | Open |

## J. Lab report (4 to 5 Nov)

| ID | When | Decision | Alternatives considered | Reason | Source | Later changed? |
|---|---|---|---|---|---|---|
| D90 | 4 Nov 21:52 | Deliver a `.docx` following the faculty template's format. A PDF is rendered only privately to check layout. | PDF | Your instruction "give docx, not pdf" | T2 21:52, 5 Nov 11:55 | No |
| D91 | 5 Nov 12:01 to 12:13 | The template's 17 sections, with its three IoT-only sections replaced by "Datasets and Experimental Design", "Data and API Architecture" and "ML System: 10 Design Steps". Every number is pulled from generated tables; weak results reported next to strong ones. Build sources kept in `reports/report_build/`. | Free-form report | Template required; the honesty rules carry over | T2 12:13 | No |

## Decision chains you must be able to tell as a story

Several rows above are links in one chain. An examiner will probe the chains, not single rows.

### Chain 1: the verdict on Hillstrom B / visit

```mermaid
flowchart LR
    A["Phase 5, 28 Oct 23:30<br/>5 seeds, raw CI only<br/>'significant' x5"] --> B["Phase 6, 29 Oct 17:18<br/>+ Holm (D39)<br/>Holm p 0.052 to 0.054<br/>'marginal'"]
    B --> C["29 Oct 17:30<br/>pre-registration (D50)<br/>30 seeds fixed in advance"]
    C --> D["29 Oct 18:16<br/>30 seeds<br/>Holm p 0.0014 to 0.0033<br/>'significant'"]
    D --> E["Robustness (D59)<br/>double every Holm p<br/>max 0.0066 < 0.05"]
```

Numbers from `reports/tables/vs_naive.csv` (5 seeds) and `reports/tables/vs_naive_30seed.csv` (30 seeds).

The same chain changed two other verdicts:

- **Criteo / visit S-learner:** CI-significant in Phase 5, then marginal after Holm (Holm p 0.0854), and still 5-seed.
- **Hillstrom A / spend T-learner:** CI-significantly worse in Phase 5 (T2 23:30, 28 Oct). At 30 seeds it is noise (Holm p 1.0 in `reports/tables/vs_naive_30seed.csv`).

### Chain 2: how money is computed

| Step | Row | What changed |
|---|---|---|
| 1 | D24 | ₹5 per contact for every dataset; margin on Hillstrom spend |
| 2 | D42 | Hillstrom priced per visit (₹504 A, ₹548 B) |
| 3 | D45 | Best budget picked on test (optimistic) |
| 4 | D52 | Best budget picked on validation, scored on test |
| 5 | D53 | Criteo ₹0.2 per impression |
| 6 | D54, D60 | Crossover window, ₹10 to ₹45 on Hillstrom B |
| 7 | D79, D81 | Product values plans with calibrated uplift and shows the measured result separately |

### Chain 3: personas

| Version | Row | Rule | Largest class |
|---|---|---|---|
| v1 | D47 | 70th percentile rules from your Phase 6 brief | Lost cause 58% (T2 17:18, 29 Oct) |
| v2 | D56 | Median 2x2 + sleeping dog | Lost cause 28.2% (`reports/tables/persona_thresholds.json`) |
| v3 | D82 | v2 thresholds applied to calibrated 30-seed uplift | Shares counted from scored rows, not saved as a table. On the 8,539 seed-42 test rows (computed for this handbook with `api/scoring.py:Ensemble`, the same calculation as `api/engine.py:Engine._reference`, see [Chapter 9](09_explanations.md)): Persuadable 25.6%, Persuadable (high base) 29.2%, Sure thing 19.6%, Lost cause 24.5%, Sleeping dog 1.1% |

### Chain 4: which Hillstrom experiment is "primary"

| When | Primary | Source |
|---|---|---|
| Planning | A (Mens) | `PLAN.md` §2 |
| 28 Oct 19:07 | A ("Experiment A (primary)") | user brief, T1 19:07 |
| 29 Oct 17:30 | B ("Primary pair: Hillstrom B / visit") | `reports/preregistration.md` |

The switch happened after the 5-seed results showed signal only on B.

The registration discloses that seeds 42 to 46 had been seen. It does not say in words that the primary pair changed. Two things limit the damage:

- A is still tested and reported with the same rule, and it shows no win;
- Holm runs within each pair.

But be ready to say it plainly (see Viva traps).

## Open decisions (not yet settled)

| Item | Row | What is pending |
|---|---|---|
| Persona thresholds on the calibrated scale | D82 | Refit the medians on calibrated uplift |
| Model release | D86 | Create the `models-v1` GitHub release, and commit the checksum file that matches the uploaded archive (the archive is not byte-reproducible, T2 21:23) |
| Commit the product work | D89 | `api/`, `web/`, `scripts/`, `docs/` are untracked |
| Clone-safe tests | D70 | App tests and two Phase 8 tests still need pipeline outputs ([Chapter 14](14_mistakes_and_fixes.md)) |

## In 3 sentences

The project's big turns were: Criteo from 10% to 30%, the causal forest from main method to comparator, Holm turning "significant" into "marginal", and a pre-registered 30-seed extension turning it back to significant. The money story moved from test-chosen to validation-chosen budgets, from ₹5 to ₹0.2 per Criteo impression, and from raw to calibrated uplift. Most reversals were triggered by the project's own checks (Holm, validation, calibration, screenshot review), and each one is recorded with its time and reason, which is your strongest defence against "did you cherry-pick?".

## Viva traps

**Q: You added 25 seeds after seeing a marginal result. Isn't that p-hacking?**

It is optional stopping, and the project says so. Three things limit it:

- the seed count, test, alpha and commitment were registered at 17:30:14 on 29 Oct, before any seed 47 to 71 existed (`reports/preregistration.md`, `logs/preregistration.sha256`);
- no further seeds were allowed;
- a conservative check doubles every Holm p for the two looks, and the largest is still 0.0066 (`reports/preregistration_deviations.md`).

**Q: Your plan said Hillstrom A was primary, but your registration says B. Why?**

B was chosen as primary after the 5-seed look showed signal only there. That is a data-informed choice, and you should admit it.

The defence:

- A was tested and reported under exactly the same registered rule, and it found nothing;
- Holm is applied within each pair;
- the B result is backed by model-free evidence. The raw segment table shows the Womens e-mail lifts visits +7.3 pp for past womens buyers vs +1.1 pp for others (`reports/explain_summary.md`, `reports/tables/segment_uplift.csv`).

**Q: Why did Criteo's cost change from ₹5 to ₹0.2? Did you change it to make the numbers look better?**

₹5 per display impression is a ₹5,000 CPM, far above real display prices. Even contacting everyone only breaks even at ₹0.59 per impression (`reports/tables/break_even_cost.csv`).

The change does not favour uplift: at ₹0.2 naive is still the best Criteo plan, and uplift never beats naive on the ₹0.05 to ₹2 grid (`reports/tables/cost_crossover.csv`, Criteo visit row has no crossover).

**Q: The causal forest was your main method. Why is it now only a comparator?**

Because of its results, not because of compute. The `PLAN.md` §8 fallback was about compute ("Run > ~2 hrs or OOM"), and it never fired: the forest trained on all 2,517,180 Criteo train rows (`reports/tables/cf_scaling.csv`). The forest simply never significantly beat naive at 5 seeds (`reports/tables/vs_naive.csv`, cf rows).

The reframe was made on 29 Oct at 16:46, before the 30-seed run, and is disclosed in `PLAN.md` §1 ("reframed 2026-10-29"). At 30 seeds on Hillstrom B the forest is also significant against naive (Holm p 0.0033). Its mean ΔQini (+0.042) is below the S-learner's (+0.049), but there is no direct test between the two models, so do not claim one is significantly better (`reports/tables/vs_naive_30seed.csv`).

## Self-test

1. Name the three checks the project added that each reversed an earlier claim, and say which claim each one reversed.
2. Why are customers in the product ranked by raw uplift but valued with calibrated uplift?
3. Which decision rows are still open, and what exactly is pending for each?
