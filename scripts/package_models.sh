#!/usr/bin/env bash
# Bundle exactly what the product API needs (no retraining, no Criteo, no predictions) into
#   dist/uplift-models-v1.tar.gz  +  dist/uplift-models-v1.tar.gz.sha256
# and record the checksum in scripts/uplift-models-v1.sha256 (committed; fetch_models.sh verifies against it).
#
# Contents (paths relative to the project root, extracted in place by scripts/fetch_models.sh):
#   models/s42..s71/hillstrom_b/visit/{slearner,naive}.joblib   30 S-learners + 30 naive models
#   models/s42..s71/hillstrom_b/encoder.joblib                  their train-only encoders
#   models/explain/hillstrom_b_visit_surrogate.joblib           SHAP surrogate + persona thresholds
#   data/processed/hillstrom_b.parquet                          sample customers + training ranges (public dataset)
#   data/processed/hillstrom_b_split_s42..s71.npz               split indices (training ranges, sample rows)
#   reports/tables/<the tables /meta reads>                     calibration, thresholds, evidence tables
#   BUNDLE_MANIFEST.sha256                                      sha256 of every file above
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="uplift-models-v1"
OUT="$ROOT/dist/$NAME.tar.gz"
cd "$ROOT"

TABLES="uplift_calibration.csv uplift_calibration_summary.json persona_thresholds.json sim_assumptions.json
        vs_naive_30seed.csv cost_crossover.csv cost_curve_by_seed.csv profit_summary.csv blanket_vs_best.csv
        segment_heterogeneity.csv segment_uplift.csv"

FILES=()
for s in $(seq 42 71); do
  FILES+=("models/s$s/hillstrom_b/visit/slearner.joblib" "models/s$s/hillstrom_b/visit/naive.joblib"
          "models/s$s/hillstrom_b/encoder.joblib" "data/processed/hillstrom_b_split_s$s.npz")
done
FILES+=("models/explain/hillstrom_b_visit_surrogate.joblib" "data/processed/hillstrom_b.parquet")
for t in $TABLES; do FILES+=("reports/tables/$t"); done

missing=0
for f in "${FILES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; missing=1; }
done
[ "$missing" -eq 0 ] || { echo "package_models.sh: run the pipeline (README section 2) and python -m api.calibration first" >&2; exit 1; }

mkdir -p "$ROOT/dist"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
shasum -a 256 "${FILES[@]}" > "$STAGE/BUNDLE_MANIFEST.sha256"
# COPYFILE_DISABLE=1: no macOS ._ metadata files in the archive
COPYFILE_DISABLE=1 tar -czf "$OUT" -C "$ROOT" "${FILES[@]}" -C "$STAGE" BUNDLE_MANIFEST.sha256

(cd "$ROOT/dist" && shasum -a 256 "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
cp "$ROOT/dist/$NAME.tar.gz.sha256" "$ROOT/scripts/$NAME.sha256"

echo "Bundle:   $OUT ($(du -h "$OUT" | cut -f1), ${#FILES[@]} files)"
echo "sha256:   $(cut -d' ' -f1 "$ROOT/dist/$NAME.tar.gz.sha256")"
echo "Recorded in scripts/$NAME.sha256 (commit it). Upload the .tar.gz to the GitHub release that"
echo "scripts/fetch_models.sh points at."
