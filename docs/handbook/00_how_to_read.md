# 00. How to read this handbook

This handbook explains the whole uplift-modelling project to its author: what was built, why each choice was
made, how every number was produced, what went wrong, and how to defend it in a viva. It is written for
someone who knows basic Python and basic machine learning but has not studied causal inference.

Each chapter follows the same pattern: a plain-language idea first, then the precise definition and formula,
then a small worked example with real arithmetic, then the place in the code, then what it means for our
results. Every chapter ends with a three-sentence summary, the viva traps for that topic, and three
self-test questions. The answers are in the [answers appendix](appendix_answers.md).

## The map

```mermaid
flowchart TD
    A[01 Problem: why target by effect, not by likelihood] --> B[02 Causal basics: potential outcomes, ATE, uplift]
    B --> C[03 Data: Hillstrom A and B, Criteo]
    C --> D[04 Engineering: pipeline, leakage guard, tests]
    D --> E[05 Models: naive, T, S, class transformation, causal forest]
    E --> F[06 Evaluation: Qini, AUUC, uplift at k, ties]
    F --> G[07 Statistics: corrected t-test, Holm, pre-registration]
    G --> H[08 Results: what is significant, what is noise]
    H --> I[09 Explanations: segments, SHAP, personas]
    H --> J[10 Business: rupee profit, crossover, calibration]
    J --> K[11 Streamlit evidence app]
    J --> L[12 Product UI: FastAPI and Next.js]
    H --> M[13 Decision log and 14 Mistakes and fixes]
    M --> N[15 Limitations]
    N --> O[16 Viva bank, 18 Presentation, 19 Resume]
```

| Chapter | What it answers |
|---|---|
| [01 Problem](01_problem.md) | Why is "e-mail the likely buyers" the wrong question? |
| [02 Causal basics](02_causal_basics.md) | What is uplift, and why does it need a randomised experiment? |
| [03 Data](03_data.md) | What is in each dataset and why was each cleaning decision made? |
| [04 Engineering](04_engineering.md) | How is the code organised, run, checkpointed and tested? |
| [05 Models](05_models.md) | How does each of the six models estimate uplift? |
| [06 Evaluation](06_evaluation.md) | How do you score a model when no customer's true uplift is known? |
| [07 Statistics](07_statistics.md) | How do we know a model really beats the naive one? |
| [08 Results](08_results.md) | What did we find, and what can and cannot be claimed? |
| [09 Explanations](09_explanations.md) | Who responds to the e-mail, and why do the models think so? |
| [10 Business](10_business.md) | When does targeting make money, and how much? |
| [11 Streamlit app](11_streamlit_app.md) | What does each page of the evidence app show? |
| [12 Product UI](12_product_ui.md) | How does the campaign planner work end to end? |
| [13 Decision log](13_decision_log.md) | Every decision in order, with alternatives and reasons |
| [14 Mistakes and fixes](14_mistakes_and_fixes.md) | Every bug and reversal, and what it taught |
| [15 Limitations](15_limitations.md) | What could make the conclusions wrong? |
| [16 Viva bank](16_viva_bank.md) | 70+ likely questions with short, sourced answers |
| [17 Glossary](17_glossary.md) | Every term in one plain line |
| [18 Presentation](18_presentation.md) | Pitches, slide outline, demo script, backup plan |
| [19 Resume](19_resume.md) | Honest resume bullets and a LinkedIn draft |
| [Numbers appendix](appendix_numbers.md) | Every headline number with its source file (generated) |

## Two reading paths

**Fast path (about 1 hour, the night before the viva).**

1. [01 Problem](01_problem.md): the four customer types (10 minutes).
2. [08 Results](08_results.md): the verdict tables and "what I can claim" (15 minutes).
3. [10 Business](10_business.md): the profit formula and the ₹10 to ₹45 crossover (10 minutes).
4. [16 Viva bank](16_viva_bank.md): read the Hard and Hostile groups aloud (20 minutes).
5. [18 Presentation](18_presentation.md): the 2-minute pitch and the demo script (5 minutes).

**Full path (about 8 to 10 hours, spread over a few days).** Read 01 to 19 in order, do the three self-test
questions at the end of every chapter before checking the answers, and keep [17 Glossary](17_glossary.md)
open in another tab.

## Conventions

- **Numbers** always come from a repo file, cited inline, for example "(source: reports/tables/vs_naive_30seed.csv)".
  Numbers in clearly labelled toy examples are made up to show the arithmetic. If something is not recorded
  anywhere in the repo, the text says UNKNOWN and where it would come from.
- **Code locations** are written as a file path and a function name joined by a colon, for example `src/metrics.py:qini_coef`. The
  build script checks that every one of them exists.
- **pp** means percentage points: a visit rate going from 10.62% to 15.14% is a rise of 4.52 pp.
- **Hillstrom A** is the men's e-mail versus no e-mail; **Hillstrom B** is the women's e-mail versus no e-mail.

## How this handbook is built

The chapters live in `docs/handbook/`. The script `scripts/build_handbook.py` regenerates the numbers
appendix from `reports/tables/`, collects the self-test answers into one appendix, and writes the single-file
edition `docs/PROJECT_HANDBOOK.md`. Running it with `--check` also verifies code references, links, dashes and
required sections. Run it from the project root:

```bash
.venv/bin/python scripts/build_handbook.py --check
```

## In 3 sentences

This handbook walks from the business problem through causal basics, data, models, evaluation, statistics and
results to the business case and the two apps. Every number is sourced from a repo file and every code
location is checked by a script. Use the fast path before a viva and the full path to really learn the project.

## Viva traps

1. **"Did you write this yourself?"** Answer: the project was built with AI assistance; this handbook exists so
   that I can explain and defend every choice, and the evidence (pre-registration, tests, generated numbers)
   is in the repo for anyone to check.
2. **"Where does this number come from?"** Answer: name the table. The [numbers appendix](appendix_numbers.md)
   lists every headline number next to its source file.

## Self-test

1. Which two chapters would you read first if you had only 30 minutes before the viva, and why?
2. What does "pp" mean, and why is it used instead of "%" for uplift?
3. Which script regenerates the numbers appendix, and what does its `--check` option verify?
