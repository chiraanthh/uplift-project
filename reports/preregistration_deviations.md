# Deviations from the pre-registration (`reports/preregistration.md`)

The pre-registration file itself is unchanged (its sha256 still matches `logs/preregistration.sha256`). This note
lists every change to a file whose hash was frozen there, made after registration (2026-10-29T17:30:14+0530).

## Files used to train seeds 47–71: unchanged

`src/models.py`, `src/train.py`, `src/features.py`, `src/split.py` still match their registered sha256 exactly.
Training of seeds 47–71 started at 17:30:39 and loaded `src/config.py` at that moment, before the config edit below.

## Files changed after registration

| file | changed at | why | new sha256 |
|---|---|---|---|
| `src/evaluate.py` | 17:36:53 | Reporting only: `--score-val` (score validation rows for budget choice) and the writer for `vs_naive_30seed.csv` / `master_results_30seed.csv`. `verdict`, `tier` and `vs_naive_table` are untouched. | `04dfdb3edad0cc3d1841b659b36ec0b6abccec4c565fc7d5b8843ec9760c125f` |
| `src/config.py` | 17:40:53 | Per-dataset contact-cost defaults for the business simulation (₹5 per e-mail, ₹0.2 per display impression). Not used by training or by the test. | `952fb06e96f27c8032cfcd980461a871fde785d642ecc99a5cd92c271ed50ec9` |
| `src/metrics.py` | 17:44:24 | Bug fix: tied scores at a top-k cut were broken in file order (biased on the sorted Criteo file). Changed: `uplift_at_k`, `uplift_by_decile`, `incremental_at_counts` (new helper `_expected_cumsums`). | `9e12bc7c3975fc388278e6a619004c5d10ac726c1ec1912ab80223b68924da44` |

## The registered test was not touched

The confirmatory statistic uses `qini_coef` (via `qini_curve` / `_cumulative` with tie grouping), then
`corrected_resampled_ci`, `corrected_resampled_p`, `holm_adjust` and `evaluate.verdict`. None of these functions was
edited. Evidence: after the edits, the 5-seed Hillstrom B / visit results recomputed from the saved predictions are
identical to the values reported before registration (S-learner ΔQini +0.0658, p raw 0.0104, p Holm 0.0519; the other
four models p Holm 0.0542).

## Robustness note (not a re-test)

The 30-seed analysis is a second look at Hillstrom after the 5-seed look. As a conservative check only, doubling every
30-seed Holm p-value (a Bonferroni split over the two looks) still leaves all five Hillstrom B / visit models below
0.05 (see `vs_naive_30seed.csv`: largest p Holm 0.0033 → 0.0066). The registered verdict stands as registered.
