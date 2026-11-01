"""Criteo causal-forest scaling ladder: how many training rows can the forest afford?

Run:  python -m src.cf_scaling            (seed 42, outcome visit)

Steps
1. Make sure the seed-42 naive model exists (its tuned settings drive the forest's outcome model).
2. Tune the forest grid on a seeded 400K-row subsample, scored by validation Qini (checkpointed;
   src.train reuses the same checkpoints).
3. Fit the best settings on 200K, 400K, 800K, 1.6M, 3.2M train rows, each in a child process
   watched by utils.run_with_limits. A rung bigger than the train split (~2.52M) is capped at
   the full train split. The ladder stops at the first rung over 2 hours or 10 GB, or one whose
   projection from the previous rung is clearly over (more than 30% above a limit).
4. Write reports/tables/cf_scaling.csv (rows, runtime, peak RAM, validation Qini, status) and
   models/cf_size.json (the largest successful size, used by src.train for every seed/outcome).
   The largest successful rung IS the seed-42 visit forest, so it is moved into place for src.train.

Every finished rung is checkpointed (a JSON per rung); rerun after Ctrl+C to resume.
"""
from __future__ import annotations

import argparse
import json
import shutil

import joblib
import pandas as pd

from src import config
from src.models import cf_child_job, nuisance_y_params, tune_causal_forest
from src.train import (artifact_path, checkpoint_dir, prepare_split, save_tuning, train_dataset,
                       update_params_json)
from src.utils import append_run, check_disk, get_logger, params_hash, run_with_limits, track_run, write_json

KEY = "criteo"
SAFETY = 1.3      # skip a rung only if its projection is more than 30% over a limit


def ladder_rungs(n_train: int) -> list[tuple[int, int, str]]:
    """(target rows, rows actually used, note) per rung; rungs above the train size are capped once."""
    rungs = []
    for target in config.CF_LADDER:
        if target <= n_train:
            rungs.append((target, target, ""))
        else:
            rungs.append((target, n_train, f"capped: train split has only {n_train:,} rows"))
            break
    return rungs


def main() -> None:
    parser = argparse.ArgumentParser(description="Criteo causal forest scaling ladder")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--outcome", default="visit", choices=config.DATASETS[KEY]["outcomes"])
    args = parser.parse_args()
    seed, outcome = args.seed, args.outcome
    logger = get_logger("cf_scaling")
    check_disk(logger, what="the causal forest scaling ladder")

    # 1. naive model (needed for the forest's outcome-model settings)
    train_dataset(seed, KEY, [outcome], models=["naive"])
    naive_best = joblib.load(artifact_path(seed, KEY, outcome, "naive"))["best_params"]
    my = nuisance_y_params(naive_best)

    # 2. tune on a 400K subsample (in this process; candidate results are checkpointed)
    sd = prepare_split(seed, KEY, logger)
    ckpt = checkpoint_dir(seed, KEY, outcome, sd.fp, "cf")
    with track_run(f"cf tuning on {config.CF_TUNE_ROWS:,} rows", logger) as st:
        best, table, _ = tune_causal_forest(sd.X_tr, *_ys(sd, outcome), config.CF_GRIDS["criteo"], my, ckpt,
                                            logger, tune_rows=config.CF_TUNE_ROWS, seed=seed)
    append_run({"stage": "cf_tuning", "seed": seed, "dataset": KEY, "outcome": outcome, "model": "cf",
                "rows": config.CF_TUNE_ROWS, "seconds": st.seconds, "peak_gb": st.peak_gb})
    n_train, fp = len(sd.X_tr), sd.fp
    del sd                       # free the parent's copy of the data before the big child fits

    # 3. the ladder
    ladder_dir = config.CHECKPOINT_DIR / "cf_ladder" / f"split_{fp}_{params_hash({**best, 'y': my})}"
    ladder_dir.mkdir(parents=True, exist_ok=True)
    rows_out, prev, stop = [], None, False
    for target, rows, note in ladder_rungs(n_train):
        rung_json = ladder_dir / f"rung_{rows}.json"
        if stop:
            rows_out.append({"target_rows": target, "rows": rows, "status": "not run", "note": note})
            continue
        if rung_json.exists():
            row = json.loads(rung_json.read_text())
            logger.info("resume: rung %s already done (%s)", f"{rows:,}", row["status"])
        else:
            row = {"target_rows": target, "rows": rows, "note": note}
            if prev is not None and prev["status"] == "ok":
                row["projected_seconds"] = prev["seconds"] * rows / prev["rows"]
                row["projected_peak_gb"] = prev["peak_gb"] * rows / prev["rows"]
                logger.info("rung %s: projected %.0f s, %.1f GB (from the %s rung)", f"{rows:,}",
                            row["projected_seconds"], row["projected_peak_gb"], f"{prev['rows']:,}")
            if row.get("projected_seconds", 0) > SAFETY * config.CF_MAX_SECONDS or \
                    row.get("projected_peak_gb", 0) > SAFETY * config.CF_MAX_GB:
                row.update(status="skipped (projection over limit)", seconds=None, peak_gb=None, val_qini=None)
            else:
                metrics_path = ladder_dir / f"rung_{rows}_child.json"
                res = run_with_limits(cf_child_job, dict(key=KEY, outcome=outcome, seed=seed, n_rows=rows,
                                                         cf_params=best, model_y_params=my, tuning_table=table,
                                                         out_path=str(ladder_dir / f"rung_{rows}.joblib"),
                                                         metrics_path=str(metrics_path)),
                                      f"cf ladder rung {rows:,} rows", logger,
                                      config.CF_MAX_SECONDS, config.CF_MAX_GB)
                child = json.loads(metrics_path.read_text()) if res["status"] == "ok" else {}
                row.update(status=res["status"], seconds=res["seconds"], peak_gb=res["peak_gb"],
                           val_qini=child.get("val_qini"))
                append_run({"stage": "cf_scaling", "seed": seed, "dataset": KEY, "outcome": outcome,
                            "model": "cf", "rows": rows, "seconds": res["seconds"], "peak_gb": res["peak_gb"],
                            "status": res["status"]})
            write_json(row, rung_json)       # rung checkpoint
        rows_out.append(row)
        if row["status"] == "ok":
            # keep only the largest successful forest on disk
            if prev is not None and prev["status"] == "ok":
                (ladder_dir / f"rung_{prev['rows']}.joblib").unlink(missing_ok=True)
            prev = row
        else:
            stop = True
            logger.warning("Ladder stopped at %s rows: %s", f"{rows:,}", row["status"])

    table_out = pd.DataFrame(rows_out)
    table_out.insert(0, "params", str(best))
    table_out.to_csv(config.TABLES_DIR / "cf_scaling.csv", index=False)
    logger.info("cf_scaling.csv:\n%s", table_out.drop(columns="params").to_string(index=False))

    # 4. choose the largest successful size and hand its forest to src.train
    if prev is None:
        raise SystemExit("No ladder rung succeeded; causal forest cannot be trained on Criteo.")
    write_json({"rows": prev["rows"], "seed": seed, "outcome": outcome, "params": best,
                "val_qini": prev["val_qini"], "train_rows_available": n_train}, config.CF_SIZE_FILE)
    final = artifact_path(seed, KEY, outcome, "cf")
    final.parent.mkdir(parents=True, exist_ok=True)
    rung_forest = ladder_dir / f"rung_{prev['rows']}.joblib"
    if rung_forest.exists():
        shutil.move(str(rung_forest), final)
    elif not final.exists():     # a rerun after a finished ladder has nothing left to move
        raise SystemExit(f"Forest for the {prev['rows']:,}-row rung is missing; delete {ladder_dir} and rerun.")
    append_run({"stage": "train", "seed": seed, "dataset": KEY, "outcome": outcome, "model": "cf",
                "rows": prev["rows"], "seconds": prev["seconds"] + st.seconds, "peak_gb": prev["peak_gb"]})
    update_params_json(seed, KEY, outcome, "cf", {**best, "rows": prev["rows"],
                                                  "n_estimators": config.CF_N_ESTIMATORS})
    save_tuning(KEY, [table.assign(seed=seed, dataset=KEY, outcome=outcome, model="cf")])
    shutil.rmtree(ckpt, ignore_errors=True)
    logger.info("Chosen causal forest size: %s rows -> %s; seed-%d %s forest saved to %s",
                f"{prev['rows']:,}", config.CF_SIZE_FILE.name, seed, outcome, final.relative_to(config.ROOT))


def _ys(sd, outcome: str):
    """(y_tr, t_tr, X_va, y_va, t_va) in the argument order tune_causal_forest expects after X_tr."""
    y_tr, y_va = sd.y(outcome)
    t_tr, t_va = sd.t()
    return y_tr, t_tr, sd.X_va, y_va, t_va


if __name__ == "__main__":
    main()
