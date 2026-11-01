"""Small helpers: logging, timing + peak-memory tracking, atomic checkpoints."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import joblib
import psutil

from src import config


def ensure_dirs() -> None:
    """Create every output folder listed in config (no-op if they exist)."""
    for d in config.ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes timestamped lines to the console and logs/<name>.log.

    Calling it twice with the same name returns the same logger without adding
    duplicate handlers (otherwise every line would be printed twice).
    """
    ensure_dirs()
    logger = logging.getLogger(f"uplift.{name}")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logfile = logging.FileHandler(config.LOGS_DIR / f"{name}.log")
    logfile.setFormatter(fmt)
    logger.addHandler(console)
    logger.addHandler(logfile)
    logger.propagate = False   # don't also send lines to the root logger
    return logger


def rss_gb() -> float:
    """Current resident memory (RAM actually in use) of this Python process, in GB."""
    return psutil.Process(os.getpid()).memory_info().rss / 1e9


@dataclass
class RunStats:
    """Filled in by track_run when its `with` block ends."""
    label: str
    seconds: float = 0.0
    peak_gb: float = 0.0


@contextmanager
def track_run(label: str, logger: logging.Logger, poll_s: float = 0.2) -> Iterator[RunStats]:
    """Time a block of code and record its peak memory.

    Usage:
        with track_run("criteo visit naive", log) as stats:
            model.fit(...)
        print(stats.seconds, stats.peak_gb)

    A background thread samples RSS every `poll_s` seconds, because the process
    only reports its *current* memory and the peak can happen mid-fit.
    """
    stats = RunStats(label)
    stop = threading.Event()
    peak = [rss_gb()]   # a list so the inner function can modify it

    def _sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], rss_gb())
            stop.wait(poll_s)   # sleeps, but wakes immediately when stop is set

    sampler = threading.Thread(target=_sample, daemon=True)
    sampler.start()
    start = time.perf_counter()
    logger.info("START %s (RSS %.2f GB)", label, peak[0])
    status = "ABORTED"          # stays ABORTED if the block raises (error or Ctrl+C)
    try:
        yield stats
        status = "DONE "
    finally:
        stop.set()
        sampler.join()
        stats.seconds = time.perf_counter() - start
        stats.peak_gb = max(peak[0], rss_gb())
        logger.info("%s %s | runtime %.1fs | peak RSS %.2f GB", status, label, stats.seconds, stats.peak_gb)
        if stats.peak_gb > config.MEMORY_BUDGET_GB:
            logger.warning("%s exceeded the %.0f GB memory budget", label, config.MEMORY_BUDGET_GB)


def params_hash(params: dict) -> str:
    """Short, stable fingerprint of a parameter dict, used in checkpoint filenames.

    If you change the grid or base params, the hash changes, so stale checkpoints
    are ignored instead of being silently reused.
    """
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def save_checkpoint(obj: Any, path: Path, compress: int = 0) -> None:
    """Save `obj` with joblib *atomically*.

    We write to `<path>.tmp` first and then rename. A rename is atomic on macOS,
    so if the process is killed mid-write you're left with a stray .tmp file,
    never a half-written checkpoint that would crash (or mislead) a resume.
    compress=3 shrinks big objects (causal forests) a lot, at some CPU cost.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp, compress=compress)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> Any | None:
    """Load a checkpoint saved by save_checkpoint, or return None if it doesn't exist."""
    if not path.exists():
        return None
    return joblib.load(path)


def write_json(obj: Any, path: Path) -> None:
    """Pretty-print `obj` to a JSON file (numpy numbers are converted via default=float)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


# ---------------------------------------------------------------------------
# Phase 4/5 helpers: disk guard, run log, child process with resource limits
# ---------------------------------------------------------------------------
def free_disk_gb(path: Path = config.ROOT) -> float:
    """Free space (GB) on the disk that holds `path`."""
    return shutil.disk_usage(path).free / 1e9


def check_disk(logger: logging.Logger, min_gb: float | None = None, what: str = "this step") -> None:
    """Abort (SystemExit, no traceback) if free disk space is below `min_gb`.

    Called before every heavy step, so a nearly full disk stops the run with a
    clear message instead of failing halfway through a write.
    """
    min_gb = config.MIN_FREE_DISK_GB if min_gb is None else min_gb
    free = free_disk_gb()
    if free < min_gb:
        msg = (f"ABORT: only {free:.2f} GB free on disk, {what} needs at least {min_gb:.1f} GB. "
               "Free some space (or lower UPLIFT_MIN_FREE_GB) and rerun; finished work is checkpointed.")
        logger.error(msg)
        raise SystemExit(msg)
    logger.info("Disk check OK for %s: %.1f GB free (minimum %.1f GB)", what, free, min_gb)


RUN_FIELDS = ["timestamp", "stage", "seed", "dataset", "outcome", "model", "rows",
              "seconds", "peak_gb", "n_jobs", "status"]


def append_run(row: dict) -> None:
    """Append one row (runtime, peak RAM, ...) to logs/runs.csv, writing the header the first time."""
    config.RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not config.RUNS_CSV.exists()
    full = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_jobs": config.N_JOBS,
            "status": "ok", **row}
    with open(config.RUNS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(full)


def _tree_rss_gb(proc: psutil.Process) -> float:
    """RAM of a process plus all its child processes (e.g. joblib workers), in GB."""
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:   # a worker finished between listing and reading
            pass
    return total / 1e9


def run_with_limits(target: Callable, kwargs: dict, label: str, logger: logging.Logger,
                    max_seconds: float, max_gb: float, poll_s: float = 0.5) -> dict:
    """Run `target(**kwargs)` in a separate process and kill it if it breaks a limit.

    Why a separate process: the parent can watch the child's memory from the
    outside and stop it cleanly (in-process code cannot interrupt itself at 10 GB).
    `target` must be a module-level function and must save its own results to disk.

    Returns {"status": ok|timeout|memory|error, "seconds", "peak_gb", "exitcode"}.
    """
    ctx = mp.get_context("spawn")      # fresh interpreter: no copy of the parent's big DataFrames
    proc = ctx.Process(target=target, kwargs=kwargs, name=label)
    start = time.perf_counter()
    proc.start()
    watcher = psutil.Process(proc.pid)
    peak, status = 0.0, "ok"
    logger.info("START [child pid %d] %s (limits: %.0f s, %.1f GB)", proc.pid, label, max_seconds, max_gb)
    try:
        while proc.is_alive():
            try:
                peak = max(peak, _tree_rss_gb(watcher))
            except psutil.NoSuchProcess:
                break
            if peak > max_gb:
                status = "memory"
                break
            if time.perf_counter() - start > max_seconds:
                status = "timeout"
                break
            proc.join(poll_s)          # wait up to poll_s seconds, then check limits again
    finally:
        # Runs on normal exit, on a limit breach, AND on Ctrl+C: never leave an orphan child.
        if proc.is_alive():
            for child in watcher.children(recursive=True):
                child.kill()
            proc.kill()
        proc.join()
    seconds = time.perf_counter() - start
    if status == "ok" and proc.exitcode != 0:
        status = "error"
    level = logging.INFO if status == "ok" else logging.WARNING
    logger.log(level, "%s %s | runtime %.1fs | peak RSS %.2f GB (child + workers)",
               "DONE " if status == "ok" else f"STOPPED ({status})", label, seconds, peak)
    return {"status": status, "seconds": seconds, "peak_gb": peak, "exitcode": proc.exitcode}
