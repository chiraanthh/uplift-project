# 19. Resume, GitHub and LinkedIn

This chapter turns the project into three things recruiters and interviewers read: resume bullets, the top of the GitHub README, and a LinkedIn post. The rule for all three is the same as for the viva: **every claim must survive a follow-up question.** An interviewer who reads "deployed a causal ML platform" will ask where it is deployed. If the answer is "on my laptop", the bullet has cost you trust. So this chapter also lists what *not* to claim, and why.

## 1. The three resume bullets

Use these as written, or shorten them with the variants in section 2. Each number is followed by its source so you can defend it.

> **Uplift modelling for targeted marketing** (Python, LightGBM, EconML, FastAPI, Next.js)
>
> - Built and compared 5 uplift (causal ML) models (T-learner, S-learner, two class transformations, EconML causal forest) against a response-model baseline on two public randomised marketing experiments (Hillstrom e-mail, 64K customers; Criteo ads, 4.2M-row sample); on the Hillstrom Womens e-mail test, all 5 beat the baseline in a pre-registered 30-split test (best model ahead in 30/30 splits, Holm-adjusted p = 0.0014).
> - Designed a leakage-safe evaluation for overlapping resamples: Nadeau-Bengio corrected t-test, Holm correction across models, a hashed pre-registration before extending from 5 to 30 splits, and budgets chosen on validation only; found and fixed a tie-ordering bias in top-k metrics; metrics match scikit-uplift to 1e-9, 92 automated tests.
> - Built a local campaign planner (FastAPI + Next.js, works offline) on a 30-model ensemble with isotonic calibration against measured uplift (slope 0.996) and SHAP reasons; showed that at ₹5 per e-mail e-mailing everyone wins and targeting pays only between ₹10 and ₹45 per e-mail (assumed costs); scores 50,000 customers in about 5.6 s.

Where each number comes from:

| Claim in the bullets | Value | Source |
|---|---|---|
| 5 uplift models | T, S, CT transformed outcome, CT standard, causal forest | README.md opening and section 5 |
| 64K customers | 64,000 raw Hillstrom rows | reports/cleaning_log.md |
| 4.2M-row sample | 4,195,302 rows (30% of 13,979,592) | reports/cleaning_log.md |
| all 5 beat baseline | 5 "significant" rows, Hillstrom B / visit | reports/tables/vs_naive_30seed.csv |
| 30/30, p = 0.0014 | S-learner wins 30/30, p Holm 0.00139 | reports/tables/vs_naive_30seed.csv |
| pre-registered, hashed | registered 2026-10-29T17:30:14+0530 | reports/preregistration.md, logs/preregistration.sha256 |
| tie-ordering bias fixed | `_expected_cumsums` | reports/preregistration_deviations.md, `src/metrics.py:_expected_cumsums` |
| 1e-9 vs scikit-uplift | on untied scores | README.md section 4, `tests/test_metrics.py:test_matches_sklift` |
| 92 tests | `pytest --collect-only` count | tests/ (run `python -m pytest --collect-only -q`) |
| slope 0.996 | calibration slope | reports/tables/uplift_calibration_summary.json |
| ₹5 blanket wins; ₹10 to ₹45 | crossover band, Hillstrom B | README.md section 5, reports/tables/cost_crossover.csv |
| about 5.6 s for 50,000 | 5,554 ms upload to response | reports/product_perf.json |

Why these three bullets and in this order:

1. **The result first**, scoped to where it holds ("on the Hillstrom Womens e-mail test"). Unscoped, "beat the baseline" would be false for Hillstrom A and Criteo.
2. **The rigour second.** Most student ML projects report one train/test split. The corrected test, Holm and the pre-registration are what make this one stand out, and they are things you can explain at a whiteboard.
3. **The product and the business finding third.** The honest twist (blanket send wins at ₹5) shows judgement, which is rarer than accuracy.

## 2. Variants for different jobs

Keep one master version (section 1). Swap in a variant when the job calls for it. Do not stack all of them; three or four bullets per project is the limit on a one-page resume.

### Data science / analytics roles (emphasise the business decision)

- Priced uplift targeting in rupees with validation-chosen budgets scored on held-out test data; found the cost band where targeting beats both e-mail-everyone and a response model (₹10 to ₹45 per e-mail on Hillstrom, peak about ₹50K per 8.5K-customer campaign at ₹26, ahead in 29/30 splits), under stated cost and value assumptions.
  - Sources: reports/tables/cost_crossover.csv (₹50,369 at ₹26, 29/30); "8.5K customers" is the test-split size (8,539 rows, reports/explain_summary.md section 1).

### ML engineering roles (emphasise the pipeline)

- Built a resumable training pipeline (atomic checkpoints, split fingerprints as a leakage guard, a memory- and time-capped child process for the causal forest) that trained over 1,000 model fits in 2.9 h of logged compute with a 6.7 GB peak on a MacBook.
  - Sources: README.md section 2 runtimes (210 + 800 logged fits, 2.9 h total, 6.7 GB peak), `src/utils.py:run_with_limits`, `src/train.py:load_current_artifact`.
  - Note: "over 1,000" counts 210 + 800 = 1,010 logged fits from logs/runs.csv. Say "logged fits", not "models", because tuning candidates are counted.

### Software / full-stack roles (emphasise the product)

- Built a FastAPI + Next.js planner with one shared scoring module for the API and the Streamlit evidence app, parity tests that hold the TypeScript planner to the Python reference within 1e-9, lazy SHAP reasons (response for 50,000 rows cut from about 37 MB to 5.8 MB), and an offline mode verified by an end-to-end test.
  - Sources: README.md sections 2b and 2c, reports/product_perf.json (5,846,748 bytes). The "about 37 MB" before-figure comes only from the build session notes, not from a repo file; drop it if you cannot show it, or say "cut the response size several-fold".

### Short version (one line, for a skills-heavy resume)

- Causal ML (uplift) on randomised marketing experiments: pre-registered 30-split evaluation, corrected t-test and Holm; rupee campaign planner (FastAPI, Next.js).

## 3. What not to claim, and why

| Tempting phrase | Why not | Say instead |
|---|---|---|
| "Deployed to production" | It runs locally only (`scripts/dev.sh`, localhost ports). No server, no users, no monitoring (README.md section 2c). | "Built a local planner" or "runs locally and offline" |
| "Increased profit by ₹X" | No real business used it. All rupee figures are assumptions on US/EU data (README.md section 6 item 5). At ₹5 the uplift plan *loses* to e-mailing everyone. | "Showed, under stated assumptions, when targeting pays" |
| "Uplift beats response models" (unscoped) | True on Hillstrom B / visit only. Hillstrom A: noise. Criteo conversion: naive is best (README.md section 5). | "On the Hillstrom Womens e-mail test, all 5 beat the baseline" |
| "Dashboard shows ₹ profit gain over response targeting" (PLAN.md section 13's planned resume line) | At the default ₹5 there is no gain; and the product deliberately never values naive with the uplift model (`api/planning.py` docstring). | Use bullet 3 above |
| "1M+ row" causal forest | True (2,517,180 rows), but it was the comparator, not the main result, and it never beat simpler models (PLAN.md section 1). | Mention it only as "EconML causal forest on 2.5M rows" if asked |
| "Public GitHub repo" / a release link | The repo is private and the `models-v1` release has not been created (README.md section 2d). | Make it public first, or say "available on request" |
| "Novel method" | All methods are standard (meta-learners, class transformation, causal forest). The contribution is careful evaluation and an honest business reading. | "Careful evaluation of standard uplift methods" |
| "Solo, built from scratch" without qualification | It was built with heavy AI coding assistance (Claude Code). If asked, say so. | See section 6 |

## 4. GitHub README: what to show first

A recruiter gives a README about 30 seconds. The current README.md is complete and accurate, but it opens with "Phases 0-8" and setup instructions, which reads like a lab log. The suggestions below are for the author to apply; this handbook does not edit README.md (and section 5 of it is generated by `src/report.py:write_readme`, so edits there would be overwritten).

### Order to aim for

1. **One-line problem, one-line twist.** "Who will visit *because* we e-mailed them? On a randomised e-mail test, uplift models find them, but at ₹5 an e-mail it is still best to e-mail everyone."
2. **One picture.** The best candidate is `reports/figures/cost_crossover_hillstrom_b_visit.png` (it shows the twist) or `reports/figures/segment_uplift_hillstrom_b_visit.png` (it shows the cause). One image, not five.
3. **A three-number results box.**
   - +0.0490 Qini over naive, 30/30 splits, Holm p 0.00139 (Hillstrom B, pre-registered) (source: reports/tables/vs_naive_30seed.csv)
   - +7.3 pp vs +1.1 pp visit lift for past womens buyers vs others, raw data (source: reports/explain_summary.md section 4)
   - Targeting pays at ₹10 to ₹45 per e-mail; at ₹5 e-mail everyone (source: reports/tables/cost_crossover.csv)
4. **Two screenshots**: `reports/screenshots/web/03_plan_sample.png` (the planner) and `reports/screenshots/01_story_step1.png` (the walkthrough). A short GIF of the cost slider moving from ₹5 to ₹26 would be even better (PLAN.md section 13 planned a demo GIF; none is in the repo).
5. **"Where it does not work"**: two lines on Hillstrom A and Criteo. This builds trust fast.
6. **"Run it in three commands"** using the model bundle (README.md section 2d), once the release exists.
7. Then everything else: full run order, design decisions, generated results, limitations.

### Before making the repo public (checklist)

- [ ] Commit the product code. Right now `api/`, `web/`, `scripts/` and `docs/` are untracked; only one commit exists, f4598c1 from 2026-11-01 (`git log`, `git status`).
- [ ] Create the `models-v1` release and attach `dist/uplift-models-v1.tar.gz` with the checksum file that matches it (README.md section 2d). This is an outward-facing step and the author's call.
- [ ] Check the Criteo licence line: CC BY-NC-SA 4.0, non-commercial (README.md section 9). Fine for a portfolio, worth one sentence.
- [ ] Re-read README.md section 9 flag 1 ("not checked by eye in a browser") and either check it by eye and update the flag, or keep it.
- [ ] Follow the commit rules the author already uses: commit as the GitHub noreply identity, no AI attribution trailers (author's own rule from earlier work).

## 5. LinkedIn post draft

Plain, honest, no hype. About 250 words. Post it with one image: the crossover chart or the planner screenshot.

> **Should you e-mail the customers most likely to buy? Often not, and sometimes you should just e-mail everyone.**
>
> For my AIML lab project I looked at a question most campaign models skip. A normal model predicts who will buy. But many of those people would buy anyway, so the e-mail does nothing for them. Uplift modelling tries to find the people an e-mail actually changes.
>
> I tested five uplift methods against a standard response model on two public randomised experiments: a US retailer's e-mail test (Hillstrom) and a display-ad test (Criteo).
>
> What I found:
> - On the Womens e-mail test, all five uplift models ranked customers better than the response model in a pre-registered 30-split test. The raw data shows why: the e-mail lifted visits by 7.3 points for past womens buyers and 1.1 points for everyone else.
> - On the Mens e-mail and on Criteo, uplift did not beat the simple model. Where the effect is the same for everyone, there is nothing to target.
> - With assumed costs, at ₹5 an e-mail it was best to e-mail everyone. Targeting paid only between about ₹10 and ₹45 an e-mail.
>
> The part I learned most from was the testing: overlapping splits need a corrected t-test, five models need a multiple-testing correction, and when my first result was a near miss I wrote down the extended test before running it.
>
> I built it with AI coding assistance and spent my time on the decisions and on understanding every result. Code and write-up: [link once the repo is public].
>
> #causalinference #machinelearning #marketinganalytics

Notes on the draft:

- Every number is from README.md section 5 or reports/tables/cost_crossover.csv. "About ₹10 and ₹45" keeps the "assumed costs" caveat visible.
- The AI-assistance line is optional but recommended. If someone later finds out and you did not say it, it looks worse than saying it.
- Do not post the link until the repo is public. A private link in a public post is a dead end.
- Avoid words like "revolutionary", "game-changing", "production-grade". The post's strength is that it reports a loss.

## 6. How to talk about it in an interview

### The 60-second STAR version

- **Situation:** marketing campaigns target likely buyers, which wastes contacts on people who would buy anyway.
- **Task:** find out whether uplift models pick better customers than a response model, and whether that is worth money.
- **Action:** five uplift methods on two randomised experiments, 30 retrained splits, corrected t-test, Holm, a pre-registration, validation-only budget choice, then a planner tool.
- **Result:** a clear win on one experiment with a visible cause (+7.3 vs +1.1 pp), no win on two others, and the finding that targeting pays only in a ₹10 to ₹45 cost band.

### When asked "how much of this did you write?"

Say it straight: "I used an AI coding assistant heavily for the code. The decisions were mine: the topic, uplift instead of click prediction, the datasets, the methods, using visits for comparison, and later the changes like moving budget selection to validation. I can explain every number and every test, and the results don't depend on trusting me: there are 92 tests, a hashed pre-registration and a README generated from the result tables." Then offer to walk through one piece, for example the corrected t-test or the tie fix. See [Chapter 16](16_viva_bank.md), questions 88 to 90.

### Three follow-ups to prepare

1. "Why not just A/B test the e-mail?" An A/B test gives the *average* effect. Uplift asks *for whom*, which needs the A/B test data as input.
2. "What would you do with a real company?" Run a small randomised e-mail test on their list, train on it, and use their real costs in the planner; keep a random holdout in every later campaign to keep measuring.
3. "What was the hardest bug?" The tie-ordering bias: tied scores at a top-k cut were taken in file order, and the Criteo file is sorted by treatment and outcome, which biased top-k numbers. The fix counts ties at their expected value (reports/preregistration_deviations.md).

## In 3 sentences

The resume bullets lead with the scoped result (all five uplift models beat the baseline on the Hillstrom Womens e-mail test, 30/30 splits, Holm p 0.0014), then the evaluation rigour, then the local planner and the honest money finding that targeting pays only between ₹10 and ₹45 per e-mail. Every phrase is chosen to survive a follow-up question, so "deployed", "increased profit", "public repo" and an unscoped "beats response models" are all avoided for reasons written in the repo. The README should open with the problem, the twist, one chart and three numbers, and the LinkedIn post should report the loss as plainly as the win and say the project was built with AI assistance.

## Viva traps

1. **"Your resume says the models beat the baseline. On which data?"** Only on Hillstrom B / visit (the Womens e-mail). On Hillstrom A they are noise and on Criteo conversion naive is best. The bullet says "on the Hillstrom Womens e-mail test" for that reason.
2. **"You wrote 'works offline'. Prove it."** The production build self-hosts its font and the API serves Swagger UI locally; `web/tests/e2e/offline.spec.ts` blocks every non-localhost request and fails if a page tries one (README.md section 2c). Building it needs the internet once.
3. **"Where is it deployed?"** Nowhere: it runs locally. That is why the bullet says "local campaign planner".

## Self-test

1. Rewrite bullet 1 for a one-line resume without losing its scope. Which three words must stay, and why?
2. Name three phrases from the "what not to claim" table and the repo fact that rules each one out.
3. Which image and which three numbers should the GitHub README show first, and where does each number come from?
