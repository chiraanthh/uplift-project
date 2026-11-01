"""Training entry point for every model. Uses train + validation rows only; never the test set.

Run:
    python -m src.train                                   # seed 42, all datasets/outcomes/models
    python -m src.train --seeds 42 43 44 45 46            # Phase 5: all five splits
    python -m src.train --datasets criteo --models naive cf
    python -m src.train --force                           # rebuild artifacts (reuses candidate checkpoints)
    python -m src.train --fresh                           # also delete checkpoints and refit everything

Criteo's causal forest needs `python -m src.cf_scaling` first (it picks the row count).

Outputs:
    models/s<seed>/<dataset>/encoder.joblib                   one-hot encoder (fitted on that split's train rows)
    models/s<seed>/<dataset>/<outcome>/<model>.joblib         fitted model + split fingerprint + params
    models/checkpoints/s<seed>/<dataset>/<outcome>/split_<fp>/<model>/   per-candidate checkpoints
                                                              (deleted once the model's artifact is saved)
    models/params.json                     best params per seed/dataset/outcome/model
    reports/tables/tuning_<dataset>.csv    validation score of every tuning candidate
    logs/runs.csv                          runtime + peak memory of every training run
    logs/train.log                         timestamped progress log

Interrupt it (Ctrl+C) at any time and rerun the same command: finished models are
skipped, and finished tuning candidates are loaded from their checkpoints.
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data import load_dataset
from src.features import FeatureEncoder, build_encoder
from src.models import (CausalForestModel, ClassTransformationModel, NaiveResponseModel, SLearner, TLearner,
                        TransformedOutcomeModel, cf_child_job, nuisance_y_params, tune_causal_forest)
from src.split import load_train_val, split_fingerprint
from src.utils import (append_run, check_disk, ensure_dirs, get_logger, run_with_limits, save_checkpoint,
                       track_run, write_json)

LGBM_MODELS = {"naive": NaiveResponseModel, "tlearner": TLearner, "slearner": SLearner,
               "ct": TransformedOutcomeModel, "ct_standard": ClassTransformationModel}
PARAMS_JSON = config.MODELS_DIR / "params.json"


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def artifact_path(seed: int, key: str, outcome: str, model: str) -> Path:
    return config.MODELS_DIR / f"s{seed}" / key / outcome / f"{model}.joblib"


def encoder_path(seed: int, key: str) -> Path:
    return config.MODELS_DIR / f"s{seed}" / key / "encoder.joblib"


def checkpoint_dir(seed: int, key: str, outcome: str, fp: str, model: str) -> Path:
    return config.CHECKPOINT_DIR / f"s{seed}" / key / outcome / f"split_{fp}" / model


def load_current_artifact(path: Path, fp: str) -> dict | None:
    """The saved artifact if it exists AND was trained on the current split, else None (leakage guard)."""
    if not path.exists():
        return None
    art = joblib.load(path)
    return art if art.get("split_fingerprint") == fp else None


# ---------------------------------------------------------------------------
# Data for one (seed, dataset)
# ---------------------------------------------------------------------------
@dataclass
class SplitData:
    """Encoded train/val rows of one split. Built by prepare_split; test rows are never included."""
    seed: int
    key: str
    fp: str
    encoder: FeatureEncoder
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    X_tr: pd.DataFrame
    X_va: pd.DataFrame

    def y(self, outcome: str) -> tuple[np.ndarray, np.ndarray]:
        return (self.train_df[outcome].to_numpy(np.float64), self.val_df[outcome].to_numpy(np.float64))

    def t(self) -> tuple[np.ndarray, np.ndarray]:
        return self.train_df["treatment"].to_numpy(), self.val_df["treatment"].to_numpy()


def prepare_split(seed: int, key: str, logger) -> SplitData:
    """Load train/val rows of one seed's split and encode them (encoder fitted on train only)."""
    df = load_dataset(key)
    tr_idx, va_idx = load_train_val(key, seed)          # test indices are never loaded here
    fp = split_fingerprint(tr_idx, va_idx)
    train_df, val_df = df.iloc[tr_idx], df.iloc[va_idx]
    del df                                              # only train/val needed from now on
    enc_art = load_current_artifact(encoder_path(seed, key), fp)
    if enc_art is None:
        encoder = build_encoder(key, train_df)
        save_checkpoint({"encoder": encoder, "split_fingerprint": fp}, encoder_path(seed, key))
    else:
        encoder = enc_art["encoder"]
    X_tr, X_va = encoder.transform(train_df), encoder.transform(val_df)
    logger.info("seed %d %s: train %s, val %s, %d features, split %s",
                seed, key, X_tr.shape, X_va.shape, X_tr.shape[1], fp)
    return SplitData(seed, key, fp, encoder, train_df, val_df, X_tr, X_va)


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------
def update_params_json(seed: int, key: str, outcome: str, model: str, params: dict) -> None:
    """Record best params in models/params.json as {s<seed>: {dataset: {outcome: {model: params}}}}."""
    data = json.loads(PARAMS_JSON.read_text()) if PARAMS_JSON.exists() else {}
    data.setdefault(f"s{seed}", {}).setdefault(key, {}).setdefault(outcome, {})[model] = params
    write_json(data, PARAMS_JSON)


def save_tuning(key: str, tables: list[pd.DataFrame]) -> None:
    """Merge new tuning rows into reports/tables/tuning_<dataset>.csv (replacing re-tuned models)."""
    if not tables:
        return
    path = config.TABLES_DIR / f"tuning_{key}.csv"
    new = pd.concat(tables, ignore_index=True)
    if path.exists():
        old = pd.read_csv(path)
        if "seed" in old.columns:   # drop rows of exactly the (seed, outcome, model) combos re-tuned now
            done = set(zip(new.seed, new.outcome, new.model))
            old = old[[k not in done for k in zip(old.seed, old.outcome, old.model)]]
            new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def cf_rows(key: str, n_train: int) -> int | None:
    """Rows the causal forest trains on: all train rows for Hillstrom; the ladder's choice for Criteo."""
    if config.DATASETS[key]["family"] == "hillstrom":
        return None
    if not config.CF_SIZE_FILE.exists():
        raise SystemExit("Criteo causal forest size not chosen yet: run `python -m src.cf_scaling` first.")
    return min(json.loads(config.CF_SIZE_FILE.read_text())["rows"], n_train)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_cf(sd: SplitData, outcome: str, task: str, naive_best: dict, ckpt: Path, path: Path,
             logger) -> tuple[dict, dict, pd.DataFrame]:
    """Tune + fit the causal forest. Returns (best params, run stats, tuning table).

    Hillstrom: everything in this process. Criteo: tuning on a 400K subsample in this
    process, then the big final fit in a memory/time-limited child process that writes
    the artifact itself.
    """
    grid = config.CF_GRIDS[config.DATASETS[sd.key]["family"]]
    my = nuisance_y_params(naive_best)
    y_tr, y_va = sd.y(outcome)
    t_tr, t_va = sd.t()
    if config.DATASETS[sd.key]["family"] == "hillstrom":
        with track_run(f"s{sd.seed} {sd.key}/{outcome} cf", logger) as st:
            model = CausalForestModel().fit(sd.X_tr, y_tr, t_tr, sd.X_va, y_va, t_va, ckpt, logger,
                                            model_y_params=my, grid=grid, tune_rows=None, seed=sd.seed)
        save_checkpoint(_artifact(sd, outcome, "cf", task, model, model.rows_), path, compress=3)
        return model.best_params_, {"seconds": st.seconds, "peak_gb": st.peak_gb, "rows": model.rows_}, \
            model.tuning_table_

    with track_run(f"s{sd.seed} {sd.key}/{outcome} cf tuning", logger) as st_tune:
        best, table, _ = tune_causal_forest(sd.X_tr, y_tr, t_tr, sd.X_va, y_va, t_va, grid, my, ckpt, logger,
                                            tune_rows=config.CF_TUNE_ROWS, seed=sd.seed)
    rows = cf_rows(sd.key, len(sd.X_tr))
    res = run_with_limits(cf_child_job, dict(key=sd.key, outcome=outcome, seed=sd.seed, n_rows=rows,
                                             cf_params=best, model_y_params=my, tuning_table=table,
                                             out_path=str(path), metrics_path=str(ckpt / "final_metrics.json")),
                          f"s{sd.seed} {sd.key}/{outcome} cf final ({rows:,} rows)", logger,
                          config.CF_MAX_SECONDS, config.CF_MAX_GB)
    if res["status"] != "ok":
        raise RuntimeError(f"causal forest final fit stopped ({res['status']}); rerun cf_scaling with a "
                           "smaller ladder or lower N_JOBS")
    stats = {"seconds": st_tune.seconds + res["seconds"], "peak_gb": max(st_tune.peak_gb, res["peak_gb"]),
             "rows": rows}
    return {**best, "rows": rows, "n_estimators": config.CF_N_ESTIMATORS}, stats, table


def _artifact(sd: SplitData, outcome: str, model_name: str, task: str, model, rows: int) -> dict:
    return {"model": model, "model_name": model_name, "dataset": sd.key, "outcome": outcome, "seed": sd.seed,
            "task": task, "split_fingerprint": sd.fp, "best_params": model.best_params_, "rows": rows}


def train_dataset(seed: int, key: str, outcomes: list[str] | None = None, models: list[str] | None = None,
                  force: bool = False, fresh: bool = False, keep_checkpoints: bool = False) -> None:
    """Train every requested model for every outcome of one dataset on one seed's split."""
    logger = get_logger("train")
    spec = config.DATASETS[key]
    grid = config.PARAM_GRIDS[spec["family"]]
    sd = prepare_split(seed, key, logger)
    tuning_tables = []
    for outcome in outcomes or spec["outcomes"]:
        task = "regression" if outcome in spec["regression"] else "classification"
        todo = [m for m in config.models_for(key, outcome) if models is None or m in models]
        # The causal forest reuses the naive model's tuned settings, so make sure that exists.
        if "cf" in todo and "naive" not in todo and \
                load_current_artifact(artifact_path(seed, key, outcome, "naive"), sd.fp) is None:
            todo.insert(0, "naive")
        for name in todo:
            path = artifact_path(seed, key, outcome, name)
            ckpt = checkpoint_dir(seed, key, outcome, sd.fp, name)
            if fresh and ckpt.exists():
                shutil.rmtree(ckpt)
            if not (force or fresh) and load_current_artifact(path, sd.fp) is not None:
                logger.info("s%d %s/%s %s: up to date, skipping", seed, key, outcome, name)
                continue
            if path.exists():
                logger.warning("s%d %s/%s %s: retraining (forced, or trained on a different split)",
                               seed, key, outcome, name)
            logger.info("=== seed %d | %s / %s | %s (%s) ===", seed, key, outcome, name, task)

            if name == "cf":
                naive_best = joblib.load(artifact_path(seed, key, outcome, "naive"))["best_params"]
                params, stats, table = train_cf(sd, outcome, task, naive_best, ckpt, path, logger)
            else:
                y_tr, y_va = sd.y(outcome)
                t_tr, t_va = sd.t()
                with track_run(f"s{seed} {key}/{outcome} {name} [{task}]", logger) as st:
                    if name == "naive":
                        model = NaiveResponseModel(task, grid).fit(sd.X_tr, y_tr, sd.X_va, y_va, ckpt, logger)
                    else:
                        model = LGBM_MODELS[name](task, grid).fit(sd.X_tr, y_tr, t_tr, sd.X_va, y_va, t_va,
                                                                  ckpt, logger)
                save_checkpoint(_artifact(sd, outcome, name, task, model, len(sd.X_tr)), path)
                params, table = model.best_params_, model.tuning_table_
                stats = {"seconds": st.seconds, "peak_gb": st.peak_gb, "rows": len(sd.X_tr)}

            logger.info("Saved %s", path.relative_to(config.ROOT))
            append_run({"stage": "train", "seed": seed, "dataset": key, "outcome": outcome, "model": name,
                        **stats})
            update_params_json(seed, key, outcome, name, params)
            tuning_tables.append(table.assign(seed=seed, dataset=key, outcome=outcome, model=name))
            if not keep_checkpoints and ckpt.exists():
                shutil.rmtree(ckpt)     # artifact is safely on disk; candidate checkpoints no longer needed
    save_tuning(key, tuning_tables)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train uplift models")
    parser.add_argument("--seeds", nargs="+", type=int, default=[config.SEED])
    parser.add_argument("--datasets", nargs="+", default=list(config.DATASETS), choices=list(config.DATASETS))
    parser.add_argument("--outcomes", nargs="+", default=None, help="subset of outcomes (default: all)")
    parser.add_argument("--models", nargs="+", default=None, choices=config.TRAINED_MODELS)
    parser.add_argument("--force", action="store_true", help="rebuild artifacts that already exist")
    parser.add_argument("--fresh", action="store_true", help="delete checkpoints and refit from scratch")
    parser.add_argument("--keep-checkpoints", action="store_true", help="don't delete candidate checkpoints")
    args = parser.parse_args()

    ensure_dirs()
    logger = get_logger("train")
    logger.info("Training seeds %s with N_JOBS=%s", args.seeds, config.N_JOBS)
    try:
        with track_run("train all", logger):
            for seed in args.seeds:
                for key in args.datasets:
                    check_disk(logger, what=f"training seed {seed} {key}")
                    valid = config.DATASETS[key]["outcomes"]
                    outs = [o for o in (args.outcomes or valid) if o in valid]
                    with track_run(f"seed {seed} dataset {key}", logger):
                        train_dataset(seed, key, outs, args.models, args.force, args.fresh, args.keep_checkpoints)
    except KeyboardInterrupt:
        logger.warning("Interrupted. Finished models/candidates are saved; rerun the same command to resume.")
        raise


if __name__ == "__main__":
    main()
