"""Project-wide settings: paths, seeds, split ratios, dataset specs, tuning grids.

Every other module imports from here, so changing a value in this one file
changes it everywhere. Nothing in here does any work; it only defines constants.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Path(__file__) is this file (src/config.py). .resolve() makes it absolute,
# .parents[1] walks up two levels: src/ -> uplift-project/. Anchoring every path
# here means the code works no matter which directory you launch it from
# (terminal, notebook, or `streamlit run app/...`).
ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
LOGS_DIR = ROOT / "logs"
CLEANING_LOG = REPORTS_DIR / "cleaning_log.md"
RUNS_CSV = LOGS_DIR / "runs.csv"          # runtime + peak memory of every training run
PREDICTIONS_DIR = PROCESSED_DIR / "predictions"

# sklift caches its downloads here instead of the default ~/scikit-uplift-data,
# so everything the project downloads stays inside the project folder.
SKLIFT_CACHE = RAW_DIR / "sklift_cache"

ALL_DIRS = [RAW_DIR, PROCESSED_DIR, MODELS_DIR, CHECKPOINT_DIR,
            FIGURES_DIR, TABLES_DIR, LOGS_DIR]

# ---------------------------------------------------------------------------
# Reproducibility and hardware
# ---------------------------------------------------------------------------
SEED: int = 42

# Fractions for train / validation / test. They must add up to 1.
SPLIT_RATIOS: tuple[float, float, float] = (0.6, 0.2, 0.2)

# Number of CPU cores LightGBM may use. -1 = all cores.
# On a fanless M4 you can limit it to stop thermal throttling, without editing
# code:  UPLIFT_N_JOBS=4 python -m src.train
N_JOBS: int = int(os.environ.get("UPLIFT_N_JOBS", "-1"))

# Soft RAM budget. utils.track_run logs a warning if peak RSS goes above it.
MEMORY_BUDGET_GB: float = 10.0

# Heavy steps refuse to start when free disk space is below this (GB).
# Override for a quick test:  UPLIFT_MIN_FREE_GB=1000 python -m src.train  -> aborts cleanly.
MIN_FREE_DISK_GB: float = float(os.environ.get("UPLIFT_MIN_FREE_GB", "3"))

# Phase 5: every model is retrained and evaluated on 5 different random splits.
EVAL_SEEDS: list[int] = [42, 43, 44, 45, 46]
# Pre-registered power extension (reports/preregistration.md): Hillstrom A/B only, seeds 42-71.
# Criteo stays at EVAL_SEEDS (5 seeds).
EXTENDED_SEEDS: list[int] = list(range(42, 72))
EXTENDED_DATASETS: list[str] = ["hillstrom_a", "hillstrom_b"]

# ---------------------------------------------------------------------------
# Raw data sources
# ---------------------------------------------------------------------------
HILLSTROM_CSV_NAME = "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
HILLSTROM_FALLBACK_URL = f"http://www.minethatdata.com/{HILLSTROM_CSV_NAME}"

# The sklift percent10 URL (criteo-bucket S3) and the official go.criteo.net
# URL both returned HTTP 404 when this project was built (2026-10-28).
# Criteo's own Hugging Face repo hosts the same v2.1 file; its sha256 below
# matches the checksum published by other uplift libraries.
CRITEO_GZ_NAME = "criteo-research-uplift-v2.1.csv.gz"
CRITEO_FALLBACK_URL = ("https://huggingface.co/datasets/criteo/criteo-uplift/"
                       f"resolve/main/{CRITEO_GZ_NAME}")
CRITEO_SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"

# Phase 4+: 30% sample (~4.19M rows). Phase 3 used 0.10. The same seeded uniform
# draws are used, so the old 10% rows are a subset of the new 30% rows.
CRITEO_SAMPLE_FRAC: float = 0.30
# After all parquet files are built and re-checked, delete the raw downloads to
# save disk (~311 MB). Rebuilding later re-downloads them automatically.
DELETE_RAW_AFTER_BUILD: bool = True
# Rows read per chunk from the 13.9M-row gzip file. KEEP THIS CONSTANT: the
# 10% sample draws random numbers chunk by chunk, so a different chunk size
# changes which rows are drawn and the sample is no longer reproducible.
CRITEO_CHUNKSIZE: int = 500_000

# ---------------------------------------------------------------------------
# Dataset specifications
# ---------------------------------------------------------------------------
HILLSTROM_EXPECTED_COLS = [
    "recency", "history_segment", "history", "mens", "womens", "zip_code",
    "newbie", "channel", "segment", "visit", "conversion", "spend",
]
HILLSTROM_NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
HILLSTROM_CATEGORICAL = ["history_segment", "zip_code", "channel"]

CRITEO_FEATURES = [f"f{i}" for i in range(12)]
CRITEO_EXPECTED_COLS = CRITEO_FEATURES + ["treatment", "conversion", "visit", "exposure"]

# Columns that must NEVER be model features. Outcomes would be target leakage.
# `exposure` (did the user actually see an ad) is decided AFTER treatment
# assignment, so it leaks treatment effect. `segment` is the raw treatment label.
FORBIDDEN_FEATURES = {"treatment", "segment", "visit", "conversion", "spend", "exposure"}

# One entry per modelling problem. `outcomes` lists every outcome that gets
# models; `primary` is the outcome used for stratifying the split and the main
# Qini curves; `regression` lists continuous outcomes (LGBMRegressor).
DATASETS: dict[str, dict] = {
    "hillstrom_a": {
        "label": "Hillstrom A: Mens E-Mail vs No E-Mail",
        "family": "hillstrom",
        "treated_segment": "Mens E-Mail",
        "numeric": HILLSTROM_NUMERIC,
        "categorical": HILLSTROM_CATEGORICAL,
        "outcomes": ["visit", "conversion", "spend"],
        "regression": ["spend"],
        "primary": "visit",
    },
    "hillstrom_b": {
        "label": "Hillstrom B: Womens E-Mail vs No E-Mail",
        "family": "hillstrom",
        "treated_segment": "Womens E-Mail",
        "numeric": HILLSTROM_NUMERIC,
        "categorical": HILLSTROM_CATEGORICAL,
        "outcomes": ["visit", "conversion", "spend"],
        "regression": ["spend"],
        "primary": "visit",
    },
    "criteo": {
        "label": f"Criteo Uplift v2.1 ({CRITEO_SAMPLE_FRAC:.0%} sample)",
        "family": "criteo",
        "numeric": CRITEO_FEATURES,
        "categorical": [],
        "outcomes": ["visit", "conversion"],
        "regression": [],
        "primary": "visit",
    },
}

# ---------------------------------------------------------------------------
# LightGBM tuning
# ---------------------------------------------------------------------------
# Light grid search: every combination is fitted with early stopping on the
# VALIDATION set, so n_estimators is "up to MAX_ESTIMATORS, stop when the
# validation loss hasn't improved for EARLY_STOPPING_ROUNDS rounds".
# Hillstrom is small and noisy, so it gets smaller trees than Criteo.
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "hillstrom": {"num_leaves": [7, 15, 31], "learning_rate": [0.03, 0.1]},
    "criteo": {"num_leaves": [7, 15, 31, 63, 127], "learning_rate": [0.05, 0.1]},
}
MAX_ESTIMATORS: int = 2000
EARLY_STOPPING_ROUNDS: int = 50

# Fixed LightGBM settings shared by all models.
LGBM_BASE_PARAMS: dict = {
    "min_child_samples": 50,     # at least 50 rows per leaf: avoids fitting noise
    "subsample": 0.8,            # row subsampling per tree (needs subsample_freq)
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "random_state": SEED,
    "deterministic": True,       # same result on every run (slightly slower)
    "force_row_wise": True,      # required for `deterministic` to hold; also avoids a warning
    "verbose": -1,
}

# ---------------------------------------------------------------------------
# Phase 4 models
# ---------------------------------------------------------------------------
# Model keys used everywhere (file names, table rows, app). Display labels below.
MODEL_LABELS: dict[str, str] = {
    "random": "Random",
    "naive": "Naive response",
    "tlearner": "T-learner",
    "slearner": "S-learner",
    "ct": "Class transformation (transformed outcome)",
    "ct_standard": "Class transformation (standard 50/50)",
    "cf": "Causal forest",
}
TRAINED_MODELS = ["naive", "tlearner", "slearner", "ct", "ct_standard", "cf"]


def models_for(key: str, outcome: str) -> list[str]:
    """Which trained models apply to a dataset/outcome.

    Class transformation is defined for binary outcomes only. The standard
    (Jaskowski-Jaroszewicz) version assumes a 50/50 treatment split, so it is
    only run on Hillstrom (~50/50), never on Criteo (~85/15).
    """
    spec = DATASETS[key]
    models = ["naive", "tlearner", "slearner"]
    if outcome not in spec["regression"]:
        models.append("ct")
        if spec["family"] == "hillstrom":
            models.append("ct_standard")
    models.append("cf")
    return models


# Causal forest (EconML CausalForestDML). Tuned on validation Qini.
# Bigger leaves on Criteo: forest size on disk/RAM grows with rows / min_samples_leaf,
# and tiny leaves are pure noise when the effect is ~1 percentage point.
CF_GRIDS: dict[str, dict[str, list]] = {
    "hillstrom": {"min_samples_leaf": [10, 50, 200], "model_t": ["constant", "lgbm"]},
    "criteo": {"min_samples_leaf": [100, 400, 1600], "model_t": ["constant", "lgbm"]},
}
CF_N_ESTIMATORS: int = 100
CF_MAX_SAMPLES: float = 0.45          # share of rows per tree (half of it used for honest estimates)
CF_CV_FOLDS: int = 2                  # cross-fitting folds for the DML nuisance models
CF_TUNE_ROWS: int = 400_000           # Criteo: tune the grid on a seeded subsample this size
# Criteo scaling ladder (rows of the train split). Rungs bigger than the train split are skipped.
CF_LADDER: list[int] = [200_000, 400_000, 800_000, 1_600_000, 3_200_000]
CF_MAX_SECONDS: int = 2 * 3600        # stop the ladder at the first rung over 2 hours ...
CF_MAX_GB: float = 10.0               # ... or over 10 GB peak RAM (child process + its workers)
CF_SIZE_FILE = MODELS_DIR / "cf_size.json"   # written by src.cf_scaling, read by src.train

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
UPLIFT_AT_K = [0.1, 0.2, 0.3]
N_BOOTSTRAP: int = 200      # resamples for the Qini coefficient confidence interval
N_DECILES: int = 10

# Streamlit defaults (rupee values are assumptions; the data is international)
# Cost per contact differs by channel (both are ASSUMPTIONS):
#   Hillstrom = one e-mail, ₹5;  Criteo = one display-ad impression, ₹0.2.
DEFAULT_COST_PER_CONTACT: dict[str, float] = {"hillstrom": 5.0, "criteo": 0.2}
COST_CHANNEL: dict[str, str] = {"hillstrom": "e-mail", "criteo": "display impression"}
DEFAULT_VALUE_PER_CONVERSION = 500.0
DEFAULT_MARGIN_PCT = 30.0
