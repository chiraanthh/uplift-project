# Uplift Modelling for Targeted Marketing: Final Plan

## 0. One line
Find customers the campaign actually changes, not customers who buy anyway. Prove it with numbers, show profit in rupees, demo locally.

## 1. Locked decisions
| Topic | Decision |
|---|---|
| Team | Solo |
| Main machine | Victus (all training). Mac M4 = writing, slides, light review only |
| Datasets | Criteo v2.1 (scale), Hillstrom (business story), X5 RetailHero (optional robustness) |
| Baseline | Naive response model (ad-click-style "who will respond") |
| Methods | Two-model (T-learner), Single-model (S-learner) = **main result**; Class transformation; Causal forest = **advanced comparator** (reframed 2026-10-29: it never significantly beats naive) |
| Outcomes | Criteo: train on visit, profit sim on conversion. Hillstrom: train on spend (revenue) + visit as secondary |
| Business sim | Rupees, slider-driven assumptions, clearly labelled |
| Explanations | SHAP. Real meaning on Hillstrom, pattern-only on Criteo |
| UI | Streamlit, local |
| Framing | Indian retailer scenario, data stated as international |
| Ambitious layer | Cross-dataset test + budget optimizer, with fallbacks |

## 2. Datasets (facts, confidence tagged)
**Criteo Uplift v2.1**: ~13.9M rows, features f0 to f11 (anonymized), treatment, exposure, visit, conversion. Treatment ~85%. Visit ~4.7%, conversion ~0.3%. (moderate, verify after load)
- Use 10% sample (~1.4M) for dev. Scale to 3M to 5M for final runs if RAM allows.
- Cite the Criteo paper (Diemert et al.) per its terms.

**Hillstrom (MineThatData, 2008)**: 64,000 rows. Columns: recency, history_segment, history, mens, womens, zip_code, newbie, channel, segment (Mens E-Mail / Womens E-Mail / No E-Mail), visit, conversion, spend. (high)
- Three arms, about 1/3 each. Primary experiment: **Mens E-Mail vs No E-Mail** (historically strongest effect, moderate). Secondary: Womens vs control. Report both.
- Readable features = real explanations ("recent buyers from web channel respond most").

**X5 RetailHero**: ~200K clients, ~50% treated, purchase history. Optional, only after the core works. Requires feature engineering from purchase logs (time cost: high).

## 3. Repo structure
```
uplift-project/
  data/raw/  data/processed/
  notebooks/ 01_eda 02_baseline 03_uplift 04_eval 05_business 06_shap
  src/ data.py features.py models.py metrics.py simulate.py
  app/ streamlit_app.py pages/
  models/      (saved .pkl)
  reports/figures/  reports/tables/
  requirements.txt  README.md  PLAN.md
```
Put it on GitHub from day one. Clean README with headline chart = resume asset.

## 4. Environment
- Python 3.10 or 3.11 venv (newer may break scikit-uplift).
- Libraries: pandas, numpy, scikit-learn, lightgbm, scikit-uplift, causalml, econml, shap, plotly, streamlit.
- Risk: scikit-uplift last released 2022, may clash with new numpy/pandas. (moderate) Fix: pin versions; if broken, use loaders only and write Qini/AUUC yourself (about 40 lines).
- Pin working versions in requirements.txt immediately.

## 5. Build order (each phase has a "done when")

**Phase 0: Setup.** Env, installs, load both datasets.
Done when: notebook loads Criteo 10% + Hillstrom, prints shapes.

**Phase 1: Data + EDA.** Missing values, dtypes, duplicates, group sizes, outcome rate per arm, raw ATE (treated rate minus control rate), randomization check (feature means by arm, standardized difference under 0.1).
Done when: 6 to 8 charts, each explainable in one sentence, plus cleaning log.

**Phase 2: Split.** 60/20/20 train/val/test, stratified on treatment x outcome, fixed seed. Test touched once.
Done when: split saved to disk, reused by every model.

**Phase 3: SAFETY NET (build this before anything fancy).**
Naive LightGBM response model + T-learner LightGBM + Qini curve + one Streamlit page with budget slider, on Hillstrom.
Done when: app runs, shows uplift beating or losing to naive, with a number.

**Phase 4: All uplift methods.** S-learner, class transformation, causal forest (EconML CausalForestDML or CausalML). Tune on val only. Causal forest: start 200K rows on Criteo, double until time or RAM hits limit. Log runtime per size.
Done when: results table, all methods, both datasets.

**Phase 5: Evaluation.**
- Qini curve, Qini coefficient, AUUC, uplift at top 10/20/30%, uplift by decile.
- Compare vs naive and random.
- 5 repeated splits, mean ± std. Bootstrap 95% bands on curves.
Done when: one master table + Qini plot per dataset.

**Phase 6: Business simulation (rupees).**
Sliders: cost per contact, profit per purchase (Criteo) or margin % on spend (Hillstrom), budget %.
Profit = incremental outcome x value - contacts x cost.
Output: profit vs budget curve per strategy, break-even point, best budget.
Done when: chart showing "uplift earns ₹X more than naive at 20% budget".

**Phase 7: Explanations.** SHAP on T-learner/causal forest. Fallback: permutation importance.
Done when: top drivers of uplift on Hillstrom in plain words.

**Phase 8: Ambitious layer.** See section 8.

**Phase 9: Dashboard polish.** See section 7.

**Phase 10: Report + slides + rehearsal.**

## 6. Metrics glossary (for viva)
- Qini curve: cumulative extra responders as you contact more top-ranked people.
- AUUC / Qini coefficient: area version, one number per model.
- Uplift by decile: should fall from top decile to bottom. Bottom deciles negative = sleeping dogs found.

## 7. Dashboard pages
1. **Dataset explorer**: preview, sizes, arms, outcome rates, randomization check.
2. **Model comparison**: Qini curves with bands, results table.
3. **Campaign planner**: dataset pick, budget, ₹ sliders, target list, expected extra purchases and profit, download CSV.
4. **Customer persona**: form (Hillstrom features) or CSV upload, gives uplift score, Persuadable / Sure thing / Lost cause / Sleeping dog label, top 3 reasons (SHAP), target or skip.
5. **Segment insights**: most persuadable segments in plain language.
Persona page works on Hillstrom only (Criteo features unreadable). State it.

## 8. Ambitious layer + fallback
| Layer | Risk | Fallback | Trigger |
|---|---|---|---|
| Causal forest on large Criteo | Slow, RAM | T-learner LightGBM as main, forest on small sample | Run > ~2 hrs or OOM |
| Cross-dataset test | Features don't align (Criteo anonymized) | Same pipeline on both, compare conclusions (which method wins, shape of curves) | Always likely, plan on fallback (high) |
| Budget optimizer | Noise gives fake "optimal" | Show profit curve + bands, user picks | Bands overlap heavily |
| X5 third dataset | Feature engineering time | Skip, mention as future work | Core not done |
| Colab | Session limits | Smaller samples locally | N/A |

Honest note: true cross-dataset transfer is near impossible here. Pitch it as "consistency of findings across domains", not transfer. (high)

## 9. Numbers to have ready for presentation
- Rows, columns, treatment share per dataset
- Raw ATE per dataset
- Qini / AUUC per method, mean ± std over 5 splits
- Uplift at top 10/20/30%
- Profit ₹ at 10/20/30% budget per strategy
- Runtime per method per sample size
- Headline: "At 20% budget, uplift targeting earns ₹X vs naive ₹Y vs random ₹Z"

## 10. Slides (15)
Title, problem, 4 customer types, uplift idea, data on screen, randomization check, EDA, methods, Qini results, deciles, ₹ simulation, SHAP drivers, second dataset, live demo, limits + future work.
Backup: screenshots + 2 min screen recording of demo.

## 11. Viva prep (top 5)
- Why not predict buyers? Targets sure things, wastes budget.
- Why causal? Randomized experiment.
- Ground truth? None per person; evaluated on groups.
- Small Criteo control? Hence bands and repeated splits.
- Profit real? No, stated assumptions, sliders.

## 12. Risks
RAM (sample, scale up), Mac heat (Victus only), leakage (split first, test once), library breakage (pin, own metrics), noisy small effects (bands, honest wording), scope creep (safety net first).

## 13. Long-term value (resume + credibility)
- Public GitHub repo, clean README, headline chart, demo GIF.
- Short write-up (blog or LinkedIn): "Why targeting likely buyers wastes ad spend". Distinct voice, causal ML angle is rarer than standard classifiers.
- Resume line: "Built causal uplift models (causal forest, meta-learners) on 1M+ row ad experiment; dashboard shows ₹ profit gain over response targeting."

## 14. First 3 actions
1. Create venv on Victus, install, pin versions.
2. Load Hillstrom + Criteo 10%, verify columns and counts above.
3. Build Phase 3 safety net on Hillstrom.

## 15. Status and reframe (2026-10-29, after Phases 0–8)

Phases 0–8 are built and evaluated. Numbers: README §5, `reports/phase5_summary.md`, `reports/business_summary.md`,
`reports/explain_summary.md`.

- **Main result = meta-learners.** On Hillstrom B / visit, the 5-seed result was marginal after Holm. A pre-registered
  30-seed extension (`reports/preregistration.md`, deviations in `reports/preregistration_deviations.md`) makes all five
  uplift models **significantly better than naive after Holm** (numbers: README §5, generated). The driver is clear in
  the raw data: the Womens e-mail lifts visits far more for past womens buyers. On Hillstrom A no model beats naive.
- **Causal forest = advanced comparator.** EconML CausalForestDML on the full Criteo train split (2.52M rows, 6.7 GB peak);
  it never significantly beats naive.
- **Naive wins stay visible.** Criteo / conversion: naive has the best Qini (rank overlap 0.81); the T-learner is
  significantly worse after Holm.
- **Hillstrom A:** no detectable heterogeneity on any segment variable; blanket send is the best plan at ₹5/e-mail.
- **Profit (Phase 8):** budgets are chosen on validation and scored on test. At ₹5 per e-mail contacting everyone wins on
  both Hillstrom experiments; uplift pays on Hillstrom B only in a middle band of contact costs (README §5 crossover).
- **Hillstrom conversion/spend:** 19–57 buyers per arm per test split, treated as noise (limitation, not headline).
- **Deviations from this plan:** all training ran on the M4 (not the Victus); Criteo uses a 30% sample (4.2M rows);
  X5 RetailHero was not added; the app uses a sidebar page selector (`app/views/`), and the file list differs
  (`split.py`, `train.py`, `cf_scaling.py`, `evaluate.py`, `report.py`, `simulate.py`, `explain.py`).
- **Next (Phases 8–10):** budget optimiser is in place with the "unstable → curve only" fallback; remaining are
  dashboard polish, slides and rehearsal.
