# Pre-registration: 30-seed power extension (Hillstrom A and B, visit)

**Registered:** 2026-10-29T17:30:14+0530 (local time, Asia/Kolkata), written **before** any split, model or result for seeds 47–71
existed. No git repository exists, so this file's integrity is recorded instead by its sha256 in
`logs/preregistration.sha256` (written immediately after this file) and by the code hashes below.

## Why this extension, and what is already known (disclosure)

- Seeds 42–46 (5 splits) were already trained and evaluated. On Hillstrom B / visit every uplift model beat naive on
  5/5 seeds (raw p 0.010–0.025), but none survived Holm (p Holm 0.052–0.054). On Hillstrom A / visit no model beat
  naive (all noise).
- The extension is motivated by the low power of a 5-seed corrected t-test (4 df). Adding seeds **after** seeing a
  marginal result is a form of optional stopping. To limit that: the number of seeds is fixed here (30, once), the
  analysis is fixed here, and the result is reported whatever it is. **No further seeds will be added.**
- The 5 already-seen seeds (42–46) are included in the 30, as specified in the brief. They are not re-trained.
- Known limitation, stated in advance: the Nadeau–Bengio correction adds n_test/n_train = 1/3 to the variance factor,
  which does not shrink with more seeds. Going from 5 to 30 seeds shrinks the corrected standard error only by
  about 17% (√(1/5 + 1/3) → √(1/30 + 1/3)); most of the gain comes from the t critical value (2.776 at 4 df → 2.045 at
  29 df). A non-significant 30-seed result is therefore a plausible outcome.

## Hypotheses (confirmatory)

For each pair **Hillstrom A / visit** and **Hillstrom B / visit**, and each of the 5 uplift models
(T-learner, S-learner, transformed-outcome class transformation, standard 50/50 class transformation, causal forest):

- H0: mean over splits of ΔQini = Qini(model) − Qini(naive) on the test set is 0.
- H1 (two-sided): it is not 0. A "win" requires a positive mean.

Primary pair: Hillstrom B / visit. Secondary pair: Hillstrom A / visit.

## Test

- Seeds **42–71** (30 stratified 60/20/20 splits, `src.split.make_split`, stratified on treatment × visit).
- Per seed: every model re-tuned on that split's validation rows and retrained on its train rows with the unchanged
  pipeline (`src.train`, same grids, same early stopping), each test set scored once (`src.evaluate`).
- Statistic: Nadeau–Bengio corrected resampled t-test on the 30 paired differences,
  se = sqrt(s² · (1/30 + 0.2/0.6)), t with 29 df, two-sided p (`metrics.corrected_resampled_p`).
- Multiple comparisons: **Holm–Bonferroni across the 5 uplift models within each pair** (`metrics.holm_adjust`).
  Random is not in the family.
- α = 0.05. Tiers (unchanged): significant = raw 95% CI excludes 0 and Holm p < 0.05; marginal = raw CI excludes 0
  but Holm p ≥ 0.05; noise = raw CI includes 0.

## Out of scope / exploratory

- Conversion and spend are trained too (the pipeline trains every outcome) but are **exploratory**: reported, never
  used for a headline claim.
- Criteo stays at 5 seeds (42–46); its verdicts are unchanged and labelled as 5-seed.
- The 5-seed verdicts stay visible as history next to the 30-seed verdicts.

## Commitment

The 30-seed verdicts will be reported exactly as the test above produces them, significant or not, including any
model that becomes significantly *worse* than naive. No model, grid, outcome, seed or test will be changed after
seeing the 30-seed results.

## Frozen code (sha256 at registration)

| file | sha256 |
|---|---|
| `src/models.py` | `dd88978adaed2c5599b3371acccb665c5c88994a6ce71380be59822c5bece4f6` |
| `src/train.py` | `753048836c5ee69ec579d4254121c492ad47eb84e15f04340f0b0d37c22b7b4a` |
| `src/metrics.py` | `4551838cb3bdb0f25ff5b0972847e2e53c426c78566bfb8ce920985064bfc9dd` |
| `src/features.py` | `d7006098064c145bb326c6d5d6ec27059b9aca0afc074408b6243e9b76505190` |
| `src/split.py` | `ace51d34a0f56282b9775ccbf0a8791134a6c7da2858068c387f2de776c14374` |
| `src/config.py` | `0a0f145d7d259ca55a1ab14876db6e73692509091f2b7eec83e7afa94999802c` |
| `src/evaluate.py` | `cbd140f0c15beb4bc7d3e9a92c19248e22775967fdb3f4dd1ffc8b93a872a665` |

`src/evaluate.py` will gain a writer for the 30-seed table only (reporting code); the test itself lives in
`src/metrics.py` (corrected_resampled_ci/p, holm_adjust) and `evaluate.verdict`, whose rule is stated above.
