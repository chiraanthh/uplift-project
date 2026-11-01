"""Phase 0: download, verify, clean and save the datasets as parquet.

Run:  python -m src.data
Creates data/processed/{hillstrom_a, hillstrom_b, criteo}.parquet,
reports/cleaning_log.md and reports/tables/dataset_stats.json.

Loading strategy (per the brief): try the scikit-uplift (sklift) loader first,
and if it fails, fall back to downloading the raw CSV ourselves.
"""
from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.utils import check_disk, get_logger, track_run, write_json

# Each builder appends human-readable lines here; main() writes them to
# reports/cleaning_log.md so every cleaning decision is documented.
_CLEANING_NOTES: dict[str, list[str]] = {}


def _note(dataset: str, line: str) -> None:
    """Record one cleaning-log line for `dataset`."""
    _CLEANING_NOTES.setdefault(dataset, []).append(line)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def verify_columns(df: pd.DataFrame, expected: list[str], name: str, logger: logging.Logger) -> None:
    """Print the actual columns and fail loudly if any expected column is missing."""
    logger.info("%s actual columns (%d): %s", name, df.shape[1], list(df.columns))
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        raise ValueError(f"{name}: expected columns missing: {missing}")
    if extra:
        logger.warning("%s has unexpected extra columns (ignored): %s", name, extra)


def sha256_of(path: Path, block: int = 2**20) -> str:
    """sha256 hex digest of a file, read 1 MB at a time (never loads it all into RAM)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):   # read until f.read returns b""
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, logger: logging.Logger, expected_sha256: str | None = None) -> Path:
    """Stream `url` to `dest`, via a .part file so an interrupted download never looks complete.

    If `dest` already exists (and matches the checksum, when given) nothing is downloaded.
    """
    if dest.exists():
        if expected_sha256 is None or sha256_of(dest) == expected_sha256:
            logger.info("Using cached raw file %s", dest.name)
            return dest
        logger.warning("Checksum mismatch for %s: deleting and re-downloading", dest.name)
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s", url)
    h = hashlib.sha256()
    done, next_log = 0, 50 * 2**20
    with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out:
        while chunk := resp.read(2**20):        # ":=" assigns and tests in one go
            out.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if done >= next_log:
                logger.info("  ... %.0f MB downloaded", done / 2**20)
                next_log += 50 * 2**20
    if expected_sha256 and h.hexdigest() != expected_sha256:
        part.unlink()
        raise IOError(f"Checksum mismatch for {url}: got {h.hexdigest()}")
    part.rename(dest)
    logger.info("Saved %s (%.1f MB)", dest.name, done / 2**20)
    return dest


def outcome_summary(df: pd.DataFrame, outcomes: list[str]) -> dict:
    """Rows, treatment share, and the mean of each outcome overall and per arm."""
    out = {"rows": int(len(df)), "columns": int(df.shape[1]),
           "treatment_share": float(df["treatment"].mean()), "outcomes": {}}
    for y in outcomes:
        out["outcomes"][y] = {
            "overall": float(df[y].mean()),
            "treated": float(df.loc[df["treatment"] == 1, y].mean()),
            "control": float(df.loc[df["treatment"] == 0, y].mean()),
        }
    return out


# ---------------------------------------------------------------------------
# Hillstrom
# ---------------------------------------------------------------------------
def fetch_hillstrom_raw(logger: logging.Logger) -> tuple[pd.DataFrame, str]:
    """Return all 64,000 raw Hillstrom rows (12 columns) and a string naming the source."""
    try:
        from sklift.datasets import fetch_hillstrom
        # target_col="all" returns visit, conversion and spend together.
        bunch = fetch_hillstrom(target_col="all", data_home=str(config.SKLIFT_CACHE))
        # bunch.data = 8 features, bunch.treatment = "segment", bunch.target = 3 outcomes.
        df = pd.concat([bunch.data, bunch.treatment, bunch.target], axis=1)
        source = "sklift.datasets.fetch_hillstrom(target_col='all')"
    except Exception as exc:  # any failure -> raw CSV fallback
        logger.warning("sklift Hillstrom loader failed (%s); using raw CSV fallback", exc)
        path = download_file(config.HILLSTROM_FALLBACK_URL, config.RAW_DIR / config.HILLSTROM_CSV_NAME, logger)
        df = pd.read_csv(path)
        source = config.HILLSTROM_FALLBACK_URL
    verify_columns(df, config.HILLSTROM_EXPECTED_COLS, "Hillstrom raw", logger)
    return df[config.HILLSTROM_EXPECTED_COLS], source


def clean_hillstrom(raw: pd.DataFrame, key: str, logger: logging.Logger) -> pd.DataFrame:
    """Keep one treated segment + the No E-Mail control, add a 0/1 `treatment` column, shrink dtypes."""
    spec = config.DATASETS[key]
    treated = spec["treated_segment"]
    _note(key, f"Raw rows: {len(raw):,}; segments: {raw['segment'].value_counts().to_dict()}")
    _note(key, f"Missing values in raw data: {int(raw.isna().sum().sum())}")

    keep = raw["segment"].isin([treated, "No E-Mail"])
    df = raw.loc[keep].copy()
    _note(key, f"Kept '{treated}' (treatment=1) and 'No E-Mail' (treatment=0); "
               f"dropped {int((~keep).sum()):,} rows of the other e-mail arm")

    # (df["segment"] == treated) is a True/False Series; .astype gives 1/0.
    df["treatment"] = (df["segment"] == treated).astype("int8")
    df = df.drop(columns="segment")

    dups = int(df.duplicated().sum())
    _note(key, f"Exact duplicate rows: {dups:,}. NOT dropped: each row is a separate customer "
               "who happens to share coarse features; dropping would bias the arms.")
    if "Surburban" in set(df["zip_code"].astype(str)):
        _note(key, "zip_code contains the source typo 'Surburban' (= Suburban). Kept as-is: "
                   "it is a consistent label, so renaming changes nothing for the model.")

    # Smaller dtypes: int8 holds -128..127, float32 has ~7 significant digits.
    for c in ["mens", "womens", "newbie", "visit", "conversion"]:
        df[c] = df[c].astype("int8")
    df["recency"] = df["recency"].astype("int16")
    df["history"] = df["history"].astype("float32")
    df["spend"] = df["spend"].astype("float32")
    for c in config.HILLSTROM_CATEGORICAL:
        df[c] = df[c].astype(str).astype("category")
    _note(key, "Downcast: binary flags -> int8, recency -> int16, history/spend -> float32, "
               "history_segment/zip_code/channel -> category")
    _note(key, f"Final shape: {df.shape}")
    return df.reset_index(drop=True)


def load_hillstrom(experiment: str = "A", rebuild: bool = False) -> pd.DataFrame:
    """Processed Hillstrom experiment "A" (Mens vs none) or "B" (Womens vs none).

    Reads data/processed/hillstrom_<a|b>.parquet, building it first if missing.
    """
    key = f"hillstrom_{experiment.lower()}"
    if key not in config.DATASETS:
        raise ValueError("experiment must be 'A' or 'B'")
    path = config.PROCESSED_DIR / f"{key}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    logger = get_logger("data")
    raw, source = fetch_hillstrom_raw(logger)
    _note(key, f"Source: {source}")
    df = clean_hillstrom(raw, key, logger)
    df.to_parquet(path, index=False)
    logger.info("Saved %s %s", path.name, df.shape)
    return df


# ---------------------------------------------------------------------------
# Criteo
# ---------------------------------------------------------------------------
_CRITEO_DTYPES = {**{f: "float32" for f in config.CRITEO_FEATURES},
                  **{c: "int8" for c in ["treatment", "conversion", "visit", "exposure"]}}


def _criteo_from_sklift(logger: logging.Logger) -> pd.DataFrame:
    """Try sklift's ready-made 10% file. Raises if the download or the columns are bad."""
    from sklift.datasets import fetch_criteo
    bunch = fetch_criteo(percent10=True, target_col="all", treatment_col="all",
                         data_home=str(config.SKLIFT_CACHE))
    df = pd.concat([bunch.data, bunch.treatment, bunch.target], axis=1)
    try:
        verify_columns(df, config.CRITEO_EXPECTED_COLS, "Criteo (sklift)", logger)
    except ValueError:
        # Don't let a bad cached file poison every future run.
        for f in config.SKLIFT_CACHE.rglob("criteo10*"):
            f.unlink()
        raise
    return df[config.CRITEO_EXPECTED_COLS].astype(_CRITEO_DTYPES)


def _criteo_from_raw(logger: logging.Logger) -> pd.DataFrame:
    """Stream the full 13.9M-row gzip in chunks and keep a seeded Bernoulli sample (CRITEO_SAMPLE_FRAC).

    The file is never decompressed to disk and never fully loaded into RAM:
    pandas decompresses on the fly, we keep that share of each chunk and drop the rest.
    """
    path = download_file(config.CRITEO_FALLBACK_URL, config.RAW_DIR / config.CRITEO_GZ_NAME,
                         logger, expected_sha256=config.CRITEO_SHA256)
    header = pd.read_csv(path, nrows=0)          # nrows=0 reads only the header line
    verify_columns(header, config.CRITEO_EXPECTED_COLS, "Criteo raw header", logger)

    # One generator for the whole file. Each row gets a uniform random number and
    # is kept if it is < 0.10. Same seed + same chunk size => same rows every run.
    rng = np.random.default_rng(config.SEED)
    parts, n_seen = [], 0
    reader = pd.read_csv(path, usecols=config.CRITEO_EXPECTED_COLS, dtype=_CRITEO_DTYPES,
                         chunksize=config.CRITEO_CHUNKSIZE)
    for i, chunk in enumerate(reader, start=1):
        mask = rng.random(len(chunk)) < config.CRITEO_SAMPLE_FRAC
        parts.append(chunk.loc[mask])
        n_seen += len(chunk)
        logger.info("  chunk %d: read %s rows so far, kept %s",
                    i, f"{n_seen:,}", f"{sum(len(p) for p in parts):,}")
    df = pd.concat(parts, ignore_index=True)
    _note("criteo", f"Full file rows: {n_seen:,}; Bernoulli sample p={config.CRITEO_SAMPLE_FRAC}, "
                    f"seed={config.SEED}, chunksize={config.CRITEO_CHUNKSIZE:,} -> {len(df):,} rows")
    return df


def load_criteo_sample(rebuild: bool = False) -> pd.DataFrame:
    """Processed Criteo sample (CRITEO_SAMPLE_FRAC, 30% since Phase 4). Reads data/processed/criteo.parquet, building it if missing.

    `exposure` is KEPT in the parquet for EDA but is excluded from model features
    (config.FORBIDDEN_FEATURES) because it happens after treatment assignment.
    """
    path = config.PROCESSED_DIR / "criteo.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    logger = get_logger("data")
    with track_run(f"build Criteo {config.CRITEO_SAMPLE_FRAC:.0%} sample", logger):
        df = None
        # sklift only offers a ready-made 10% file. For any other fraction go straight
        # to the raw file: otherwise a revived sklift link would hand back 10% labelled as 30%.
        if config.CRITEO_SAMPLE_FRAC == 0.10:
            try:
                df = _criteo_from_sklift(logger)
                _note("criteo", "Source: sklift.datasets.fetch_criteo(percent10=True)")
            except Exception as exc:
                logger.warning("sklift Criteo loader failed (%s); using raw CSV fallback", exc)
                _note("criteo", f"sklift percent10 loader failed: {type(exc).__name__}: {exc}")
        else:
            _note("criteo", f"sklift skipped: it only provides a 10% file, sample fraction is "
                            f"{config.CRITEO_SAMPLE_FRAC:.0%}")
        if df is None:
            df = _criteo_from_raw(logger)
            _note("criteo", f"Source: {config.CRITEO_FALLBACK_URL} (sha256 verified)")
            _note("criteo", "NOTE: this seeded sample is NOT the same rows as sklift's old criteo10 file.")
        _note("criteo", f"Missing values: {int(df.isna().sum().sum())}")
        dups = int(df.duplicated().sum())
        _note("criteo", f"Exact duplicate rows: {dups:,}. NOT dropped: features are coarse/anonymised, "
                        "so distinct users can share identical rows.")
        _note("criteo", "Features downcast to float32; treatment/visit/conversion/exposure to int8")
        _note("criteo", "`exposure` kept for EDA only; EXCLUDED from features (post-treatment leakage)")
        _note("criteo", f"Final shape: {df.shape}, memory {df.memory_usage().sum() / 1e6:.0f} MB")
        df.to_parquet(path, index=False)
        logger.info("Saved %s %s", path.name, df.shape)
    return df


def load_dataset(key: str) -> pd.DataFrame:
    """Load a processed dataset by its config key ('hillstrom_a', 'hillstrom_b', 'criteo')."""
    if key == "criteo":
        return load_criteo_sample()
    return load_hillstrom(key[-1].upper())


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def write_cleaning_log() -> None:
    """Write everything recorded with _note() to reports/cleaning_log.md."""
    lines = ["# Cleaning log", "", "Generated by `python -m src.data`.", ""]
    for key, notes in _CLEANING_NOTES.items():
        lines += [f"## {config.DATASETS[key]['label']}", ""] + [f"- {n}" for n in notes] + [""]
    config.CLEANING_LOG.write_text("\n".join(lines))


def verify_and_delete_raw(logger: logging.Logger) -> None:
    """Re-read every processed parquet, check it, and only then delete the raw downloads.

    Deleting first and finding a broken parquet later would cost a 311 MB re-download.
    """
    expected_criteo = 13_979_592 * config.CRITEO_SAMPLE_FRAC
    for key in config.DATASETS:
        df = pd.read_parquet(config.PROCESSED_DIR / f"{key}.parquet")
        expected = (config.CRITEO_EXPECTED_COLS if key == "criteo"
                    else [c for c in config.HILLSTROM_EXPECTED_COLS if c != "segment"] + ["treatment"])
        missing = set(expected) - set(df.columns)
        if missing:
            raise RuntimeError(f"{key}.parquet is missing {missing}; raw files kept")
        if key == "criteo" and abs(len(df) - expected_criteo) > 0.01 * expected_criteo:
            raise RuntimeError(f"criteo.parquet has {len(df):,} rows, expected ~{expected_criteo:,.0f}; raw kept")
    raw_files = [config.RAW_DIR / config.CRITEO_GZ_NAME, config.RAW_DIR / config.HILLSTROM_CSV_NAME,
                 *config.SKLIFT_CACHE.glob("*")]
    for f in raw_files:
        if f.exists():
            size_mb = f.stat().st_size / 1e6
            f.unlink()
            logger.info("Deleted raw file %s (%.0f MB); a rebuild re-downloads it", f.name, size_mb)
            _note("criteo" if "criteo" in f.name else "hillstrom_a",
                  f"Raw file {f.name} deleted after the parquet was verified (rebuild re-downloads it)")


def main() -> None:
    """Build all three processed datasets from scratch, then print shapes and rates."""
    logger = get_logger("data")
    check_disk(logger, what="building the datasets")
    stats = {}
    for key in config.DATASETS:
        df = (load_criteo_sample(rebuild=True) if key == "criteo"
              else load_hillstrom(key[-1].upper(), rebuild=True))
        s = outcome_summary(df, config.DATASETS[key]["outcomes"])
        if key == "criteo":
            s["exposure_rate"] = {"treated": float(df.loc[df.treatment == 1, "exposure"].mean()),
                                  "control": float(df.loc[df.treatment == 0, "exposure"].mean())}
        stats[key] = s
        logger.info("%s: shape %s, treatment share %.3f", key, df.shape, s["treatment_share"])
        for y, r in s["outcomes"].items():
            logger.info("    %-10s overall %.5f | treated %.5f | control %.5f",
                        y, r["overall"], r["treated"], r["control"])
    write_json(stats, config.TABLES_DIR / "dataset_stats.json")
    if config.DELETE_RAW_AFTER_BUILD:
        verify_and_delete_raw(logger)
    write_cleaning_log()
    logger.info("Wrote %s and dataset_stats.json", config.CLEANING_LOG)


if __name__ == "__main__":
    main()
