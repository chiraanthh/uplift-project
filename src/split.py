"""Fixed 60/20/20 train/validation/test splits: one per dataset per seed.

Run:  python -m src.split
Saves data/processed/<dataset>_split_s<seed>.npz (seeds = config.EVAL_SEEDS, 42..46)
holding three integer arrays of row positions. Seed 42 is the main split; the
other four exist for Phase 5's repeated evaluation. Every model trained for a
seed uses that seed's split. Test rows are loaded only by evaluate.py: training
code goes through load_train_val(), which can't return them.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data import load_dataset
from src.utils import get_logger


def strat_key(df: pd.DataFrame, outcome: str) -> pd.Series:
    """Combine treatment and outcome into a single label: '0_0', '0_1', '1_0', '1_1'.

    Stratifying on this label keeps the share of each (arm, outcome) pair
    the same in train, validation and test.
    """
    return df["treatment"].astype(str) + "_" + df[outcome].astype(str)


def make_split(df: pd.DataFrame, outcome: str, seed: int = config.SEED,
               ratios: tuple[float, float, float] = config.SPLIT_RATIOS) -> dict[str, np.ndarray]:
    """Stratified train/val/test row positions.

    Done in two steps: first cut off the test set, then split the rest into train and val.
    The validation fraction of the remainder is val / (train + val), e.g. 0.2 / 0.8 = 0.25.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("split ratios must sum to 1")
    _, val_frac, test_frac = ratios
    positions = np.arange(len(df))
    key = strat_key(df, outcome).to_numpy()
    trval, test = train_test_split(positions, test_size=test_frac, stratify=key, random_state=seed)
    train, val = train_test_split(trval, test_size=val_frac / (1 - test_frac),
                                  stratify=key[trval], random_state=seed)
    # Sorting keeps rows in file order (nicer to inspect; doesn't change anything).
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def split_path(key: str, seed: int = config.SEED):
    return config.PROCESSED_DIR / f"{key}_split_s{seed}.npz"


def save_split(key: str, split: dict[str, np.ndarray], seed: int = config.SEED) -> None:
    """Save the index arrays as one compressed .npz file."""
    np.savez_compressed(split_path(key, seed), **split)


def _load_indices(key: str, seed: int) -> dict[str, np.ndarray]:
    path = split_path(key, seed)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} missing: run `python -m src.split` first")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_train_val(key: str, seed: int = config.SEED) -> tuple[np.ndarray, np.ndarray]:
    """Train and validation row positions: the ONLY split accessor training code should use."""
    idx = _load_indices(key, seed)
    return idx["train"], idx["val"]


def split_fingerprint(train_idx: np.ndarray, val_idx: np.ndarray) -> str:
    """Short hash of the train/val rows. Test rows are simply "everything else".

    Saved inside every model bundle and folded into the checkpoint folder name, so
    models fitted on an OLD split (e.g. after changing SPLIT_RATIOS or the Criteo
    sample) are never silently reused: that could put training rows in the test set.
    """
    h = hashlib.sha1(np.asarray(train_idx, dtype=np.int64).tobytes())
    h.update(np.asarray(val_idx, dtype=np.int64).tobytes())
    return h.hexdigest()[:10]


def load_test_indices(key: str, seed: int = config.SEED) -> np.ndarray:
    """Test row positions. Call this from evaluate.py only."""
    return _load_indices(key, seed)["test"]


def main() -> None:
    """Create and save the split for every dataset, then print a stratification check.

    Default: seeds 42-46 for all datasets. The 30-seed Hillstrom extension uses
    python -m src.split --seeds 47 48 ... 71 --datasets hillstrom_a hillstrom_b
    """
    import argparse
    parser = argparse.ArgumentParser(description="Create per-seed stratified splits")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.EVAL_SEEDS)
    parser.add_argument("--datasets", nargs="+", default=list(config.DATASETS), choices=list(config.DATASETS))
    args = parser.parse_args()
    logger = get_logger("split")
    for key in args.datasets:
        spec = config.DATASETS[key]
        df = load_dataset(key)
        old = config.PROCESSED_DIR / f"{key}_split.npz"     # Phase 3 single-split file
        if old.exists():
            old.unlink()
            logger.info("Removed old single-split file %s", old.name)
        for seed in args.seeds:
            split = make_split(df, spec["primary"], seed=seed)
            save_split(key, split, seed)
            # Sanity check: each part should have (almost) the same treatment share and outcome rate.
            for part, idx in split.items():
                sub = df.iloc[idx]
                logger.info("%s seed %d %-5s n=%9s  treat=%.4f  %s=%.5f", key, seed, part, f"{len(idx):,}",
                            sub["treatment"].mean(), spec["primary"], sub[spec["primary"]].mean())
            # The three parts must not overlap and must cover every row.
            allidx = np.concatenate(list(split.values()))
            assert len(np.unique(allidx)) == len(df) == len(allidx), "split overlap or gap"
    logger.info("Splits saved to %s", config.PROCESSED_DIR)


if __name__ == "__main__":
    main()
