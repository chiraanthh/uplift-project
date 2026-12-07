#!/usr/bin/env bash
# Download the model bundle made by scripts/package_models.sh, verify it, and extract it into the project.
#
#   scripts/fetch_models.sh                 download from MODELS_URL (below), verify, extract
#   scripts/fetch_models.sh --force         also overwrite files that already exist
#   MODELS_URL=/path/to/uplift-models-v1.tar.gz scripts/fetch_models.sh   (a local file path works too)
#
# The expected checksum is scripts/uplift-models-v1.sha256 (committed with the code). Nothing is extracted
# unless the download matches it and every file inside matches the bundle's own manifest.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="uplift-models-v1"
# Placeholder: create a GitHub release with this tag and attach dist/uplift-models-v1.tar.gz to it.
MODELS_URL="${MODELS_URL:-https://github.com/chiraanthh/uplift-project/releases/download/models-v1/$NAME.tar.gz}"
EXPECTED_FILE="$ROOT/scripts/$NAME.sha256"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

die() { echo "fetch_models.sh: $*" >&2; exit 1; }
[ -f "$EXPECTED_FILE" ] || die "missing $EXPECTED_FILE (the expected checksum)"
EXPECTED="$(cut -d' ' -f1 "$EXPECTED_FILE")"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
if [ -f "$MODELS_URL" ]; then                       # a local file path (spaces are fine)
  echo "Copying $MODELS_URL"
  cp "$MODELS_URL" "$TMP/$NAME.tar.gz"
else
  echo "Downloading $MODELS_URL"
  curl -fL --retry 3 -o "$TMP/$NAME.tar.gz" "$MODELS_URL" || die "download failed (is the release published?)"
fi

GOT="$(shasum -a 256 "$TMP/$NAME.tar.gz" | cut -d' ' -f1)"
[ "$GOT" = "$EXPECTED" ] || die "checksum mismatch: expected $EXPECTED, got $GOT. Not extracting."
echo "Checksum OK ($GOT)"

# Refuse absolute paths or '..' in the archive before extracting anything.
if tar -tzf "$TMP/$NAME.tar.gz" | grep -Eq '(^/|(^|/)\.\.(/|$))'; then die "unsafe paths in the archive"; fi

mkdir -p "$TMP/x"
tar -xzf "$TMP/$NAME.tar.gz" -C "$TMP/x"
(cd "$TMP/x" && shasum -a 256 -c --quiet BUNDLE_MANIFEST.sha256) || die "a file inside the bundle does not match its manifest"

copied=0; kept=0
while read -r _sum path; do
  dest="$ROOT/$path"
  if [ -e "$dest" ] && [ "$FORCE" -eq 0 ]; then kept=$((kept + 1)); continue; fi
  mkdir -p "$(dirname "$dest")"
  cp "$TMP/x/$path" "$dest"
  copied=$((copied + 1))
done < "$TMP/x/BUNDLE_MANIFEST.sha256"
echo "Extracted $copied files into $ROOT ($kept already present and kept; use --force to overwrite)."
echo "Next: scripts/dev.sh"
