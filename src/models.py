"""Uplift models. All LightGBM-based ones share the tuning helper `tune_lgbm`.

Phase 3:

NaiveResponseModel  ignores treatment: learns P(outcome | features) on all rows and
                    targets whoever is most likely to respond anyway. This is the
                    "classic" response-model baseline that uplift modelling should beat.
TLearner            two models: one on treated rows, one on control rows.
                    uplift(x) = prediction_if_treated(x) - prediction_if_control(x).

Phase 4:
SLearner            ONE model with `treatment` as an extra feature.
                    uplift(x) = prediction(x, t=1) - prediction(x, t=0).
TransformedOutcomeModel   class transformation that works for ANY treatment share:
                    regress z = y * (t - p) / (p * (1 - p)) on x; E[z | x] = uplift(x).
ClassTransformationModel  the classic 50/50 version: classify z = 1 if (treated and y=1)
                    or (control and y=0); uplift = 2 * P(z=1 | x) - 1. Biased unless p = 0.5.
CausalForestModel   EconML CausalForestDML (double machine learning + generalised random forest).

Every uplift model has fit(X, y, t, X_val, y_val, t_val, checkpoint_dir, logger)
and predict_uplift(X). Every model (naive included) has score(X): the number
used to rank customers (higher = contact first).

LightGBM models support task="classification" (binary outcome -> probabilities)
and task="regression" (e.g. spend -> expected revenue).

Tuning: a small grid (config.PARAM_GRIDS), each candidate fitted with early stopping
on the VALIDATION rows; the candidate with the lowest validation loss wins.
Every fitted candidate is checkpointed, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import itertools
import logging
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger, load_checkpoint, params_hash, save_checkpoint, track_run, write_json

TASKS = ("classification", "regression")
# Loss used for early stopping and model selection (lower is better).
VAL_METRIC = {"classification": "binary_logloss", "regression": "l2"}


def make_lgbm(task: str, params: dict) -> lgb.LGBMModel:
    """Create an (unfitted) LightGBM classifier or regressor."""
    if task == "classification":
        return lgb.LGBMClassifier(**params)
    if task == "regression":
        return lgb.LGBMRegressor(**params)
    raise ValueError(f"task must be one of {TASKS}")


def predict_lgbm(model: lgb.LGBMModel, X: pd.DataFrame) -> np.ndarray:
    """P(outcome=1) for a classifier, the predicted value for a regressor.

    LightGBM's sklearn API automatically uses the best early-stopping iteration.
    """
    if isinstance(model, lgb.LGBMClassifier):
        return model.predict_proba(X)[:, 1]    # column 1 = probability of class 1
    return model.predict(X)


def grid_candidates(grid: dict[str, list]) -> list[dict]:
    """Expand {"a": [1, 2], "b": [3]} into [{"a": 1, "b": 3}, {"a": 2, "b": 3}]."""
    keys = list(grid)
    # itertools.product gives every combination of the value lists.
    return [dict(zip(keys, combo)) for combo in itertools.product(*grid.values())]


def tune_lgbm(task: str, grid: dict[str, list], X_tr: pd.DataFrame, y_tr: np.ndarray,
              X_val: pd.DataFrame, y_val: np.ndarray, checkpoint_dir: Path, tag: str,
              logger: logging.Logger) -> tuple[lgb.LGBMModel, pd.DataFrame]:
    """Fit every grid candidate with early stopping on validation; return (best model, results table).

    Checkpoint file per candidate: <checkpoint_dir>/<tag>__<hash of params>.joblib.
    If it already exists the candidate is loaded instead of re-fitted (resume).
    """
    metric = VAL_METRIC[task]
    results, models = [], {}
    for cand in grid_candidates(grid):
        params = {**config.LGBM_BASE_PARAMS, **cand,
                  "n_estimators": config.MAX_ESTIMATORS, "n_jobs": config.N_JOBS}
        # n_jobs changes speed (and at most float-level noise), so it's left out of
        # the hash: resuming with a different core count still reuses checkpoints.
        h = params_hash({k: v for k, v in params.items() if k != "n_jobs"} | {"task": task})
        ckpt = checkpoint_dir / f"{tag}__{h}.joblib"
        saved = load_checkpoint(ckpt)
        if saved is not None:
            logger.info("  resume: %s %s loaded from checkpoint (skipping fit)", tag, cand)
        else:
            with track_run(f"fit {tag} {cand}", logger) as stats:
                model = make_lgbm(task, params)
                # eval_X/eval_y = the validation rows watched for early stopping
                # (LightGBM >= 4.7 name; the older `eval_set` argument is deprecated).
                model.fit(X_tr, y_tr, eval_X=X_val, eval_y=y_val, eval_metric=metric,
                          callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
            saved = {"model": model, "params": cand,
                     "val_loss": float(model.best_score_["valid_0"][metric]),
                     "best_iteration": int(model.best_iteration_ or config.MAX_ESTIMATORS),
                     "fit_seconds": stats.seconds, "peak_gb": stats.peak_gb}
            save_checkpoint(saved, ckpt)
        models[h] = saved["model"]
        results.append({"tag": tag, **cand, "val_metric": metric, "val_loss": saved["val_loss"],
                        "best_iteration": saved["best_iteration"],
                        "fit_seconds": saved["fit_seconds"], "hash": h})
    table = pd.DataFrame(results).sort_values("val_loss").reset_index(drop=True)
    best = table.iloc[0]
    # .item() turns numpy numbers (np.int64(15)) into plain Python ones (15) for a clean log line.
    best_params = {k: best[k].item() if hasattr(best[k], "item") else best[k] for k in grid}
    logger.info("  best %s: %s val %s=%.6f (iter %d)", tag,
                best_params, metric, best["val_loss"], best["best_iteration"])
    return models[best["hash"]], table


class NaiveResponseModel:
    """LightGBM on features only (no treatment column); score = predicted outcome."""

    def __init__(self, task: str = "classification", grid: dict | None = None) -> None:
        self.task = task
        self.grid = grid or config.PARAM_GRIDS["hillstrom"]
        self.model: lgb.LGBMModel | None = None
        self.tuning_table_: pd.DataFrame | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray,
            checkpoint_dir: Path, logger: logging.Logger) -> "NaiveResponseModel":
        """Train on ALL training rows (treated and control alike)."""
        self.model, self.tuning_table_ = tune_lgbm(
            self.task, self.grid, X, y, X_val, y_val, checkpoint_dir, "naive", logger)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Score used to rank customers: P(outcome) or expected spend."""
        return predict_lgbm(self.model, X)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict(X)

    @property
    def best_params_(self) -> dict:
        return best_params_from(self.tuning_table_, self.grid)


class TLearner:
    """Two LightGBM models (treated / control); uplift = treated prediction - control prediction."""

    def __init__(self, task: str = "classification", grid: dict | None = None) -> None:
        self.task = task
        self.grid = grid or config.PARAM_GRIDS["hillstrom"]
        self.model_t: lgb.LGBMModel | None = None
        self.model_c: lgb.LGBMModel | None = None
        self.tuning_table_: pd.DataFrame | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray, t: np.ndarray,
            X_val: pd.DataFrame, y_val: np.ndarray, t_val: np.ndarray,
            checkpoint_dir: Path, logger: logging.Logger) -> "TLearner":
        """Each arm model is trained and early-stopped on its own arm's rows only."""
        t, t_val = np.asarray(t), np.asarray(t_val)
        # Boolean masks: (t == 1) is True on treated rows; X[mask] keeps only those rows.
        tr1, va1 = t == 1, t_val == 1
        self.model_t, tab_t = tune_lgbm(self.task, self.grid, X[tr1], y[tr1], X_val[va1], y_val[va1],
                                        checkpoint_dir, "tlearner_treated", logger)
        self.model_c, tab_c = tune_lgbm(self.task, self.grid, X[~tr1], y[~tr1], X_val[~va1], y_val[~va1],
                                        checkpoint_dir, "tlearner_control", logger)
        self.tuning_table_ = pd.concat([tab_t, tab_c], ignore_index=True)
        return self

    def predict_arms(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(predicted outcome if treated, predicted outcome if not treated)."""
        return predict_lgbm(self.model_t, X), predict_lgbm(self.model_c, X)

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Estimated treatment effect per customer. Higher = more worth contacting."""
        p_t, p_c = self.predict_arms(X)
        return p_t - p_c

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_uplift(X)

    @property
    def best_params_(self) -> dict:
        t = self.tuning_table_
        return {"treated": best_params_from(t[t.tag == "tlearner_treated"], self.grid),
                "control": best_params_from(t[t.tag == "tlearner_control"], self.grid)}


def fit_with_tracking(name: str, fit_fn, logger: logging.Logger) -> tuple[object, dict]:
    """Run `fit_fn()` inside track_run and return (result, {seconds, peak_gb})."""
    with track_run(name, logger) as stats:
        result = fit_fn()
    return result, {"seconds": stats.seconds, "peak_gb": stats.peak_gb}


def best_params_from(table: pd.DataFrame, grid: dict) -> dict:
    """Best row of a tune_lgbm table as plain Python values (+ the early-stopping iteration)."""
    best = table.sort_values("val_loss").iloc[0]
    out = {k: best[k].item() if hasattr(best[k], "item") else best[k] for k in grid}
    out["n_estimators"] = int(best["best_iteration"])
    return out


# ---------------------------------------------------------------------------
# Phase 4: S-learner and class transformation
# ---------------------------------------------------------------------------
def with_treatment(X: pd.DataFrame, t) -> pd.DataFrame:
    """Copy of X with a `treatment` column appended (a scalar t sets the same value for every row)."""
    out = X.copy()
    out["treatment"] = np.float32(t) if np.isscalar(t) else np.asarray(t, dtype=np.float32)
    return out


class SLearner:
    """One LightGBM on [features + treatment]; uplift = f(x, 1) - f(x, 0).

    Known weakness: if the effect is small, the trees may barely split on
    `treatment`, so many customers get an uplift of exactly 0 (ties).
    """

    def __init__(self, task: str = "classification", grid: dict | None = None) -> None:
        self.task = task
        self.grid = grid or config.PARAM_GRIDS["hillstrom"]
        self.model: lgb.LGBMModel | None = None
        self.tuning_table_: pd.DataFrame | None = None

    def fit(self, X, y, t, X_val, y_val, t_val, checkpoint_dir: Path, logger: logging.Logger) -> "SLearner":
        self.model, self.tuning_table_ = tune_lgbm(
            self.task, self.grid, with_treatment(X, t), y, with_treatment(X_val, t_val), y_val,
            checkpoint_dir, "slearner", logger)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return (predict_lgbm(self.model, with_treatment(X, 1))
                - predict_lgbm(self.model, with_treatment(X, 0)))

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_uplift(X)

    @property
    def best_params_(self) -> dict:
        return best_params_from(self.tuning_table_, self.grid)


def transformed_outcome(y, t, p: float) -> np.ndarray:
    """z = y * (t - p) / (p * (1 - p)).

    For a treated row (t=1) this is y / p; for a control row it is -y / (1 - p).
    Under random assignment with probability p, the average of z among customers
    like x equals treated mean - control mean among them, i.e. E[z | x] = uplift(x).
    Dividing by p and (1 - p) re-weights each arm to fix an unequal split
    (Criteo: p ~ 0.85), which is why this version is unbiased and the 50/50 one is not.
    """
    if not 0 < p < 1:
        raise ValueError("treatment share p must be strictly between 0 and 1")
    y, t = np.asarray(y, dtype=np.float64), np.asarray(t, dtype=np.float64)
    return y * (t - p) / (p * (1 - p))


class TransformedOutcomeModel:
    """Class transformation via the transformed outcome: LGBMRegressor on z; prediction = uplift."""

    def __init__(self, task: str = "classification", grid: dict | None = None) -> None:
        self.grid = grid or config.PARAM_GRIDS["hillstrom"]
        self.p_: float | None = None
        self.model: lgb.LGBMModel | None = None
        self.tuning_table_: pd.DataFrame | None = None

    def fit(self, X, y, t, X_val, y_val, t_val, checkpoint_dir: Path, logger: logging.Logger):
        self.p_ = float(np.mean(t))      # treatment share of the TRAIN rows; reused for val
        z, z_val = transformed_outcome(y, t, self.p_), transformed_outcome(y_val, t_val, self.p_)
        logger.info("  ct: p (train treatment share) = %.4f, z ranges %.2f .. %.2f", self.p_, z.min(), z.max())
        self.model, self.tuning_table_ = tune_lgbm(
            "regression", self.grid, X, z, X_val, z_val, checkpoint_dir, "ct", logger)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_uplift(X)

    @property
    def best_params_(self) -> dict:
        return {**best_params_from(self.tuning_table_, self.grid), "p": self.p_}


class ClassTransformationModel:
    """Standard (Jaskowski & Jaroszewicz 2012) class transformation. Assumes a 50/50 split.

    z = 1 for treated responders and control non-responders, else 0.
    With p = 0.5: uplift(x) = 2 * P(z = 1 | x) - 1.
    """

    def __init__(self, task: str = "classification", grid: dict | None = None) -> None:
        self.grid = grid or config.PARAM_GRIDS["hillstrom"]
        self.model: lgb.LGBMModel | None = None
        self.tuning_table_: pd.DataFrame | None = None

    @staticmethod
    def target(y, t) -> np.ndarray:
        y, t = np.asarray(y), np.asarray(t)
        return (y * t + (1 - y) * (1 - t)).astype(np.float64)

    def fit(self, X, y, t, X_val, y_val, t_val, checkpoint_dir: Path, logger: logging.Logger):
        share = float(np.mean(t))
        if abs(share - 0.5) > 0.05:
            logger.warning("  ct_standard: treatment share %.3f is far from 0.5, estimates are biased", share)
        self.model, self.tuning_table_ = tune_lgbm(
            "classification", self.grid, X, self.target(y, t), X_val, self.target(y_val, t_val),
            checkpoint_dir, "ct_standard", logger)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return 2 * predict_lgbm(self.model, X) - 1

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_uplift(X)

    @property
    def best_params_(self) -> dict:
        return best_params_from(self.tuning_table_, self.grid)


# ---------------------------------------------------------------------------
# Phase 4: causal forest (EconML)
# ---------------------------------------------------------------------------
def nuisance_y_params(naive_best: dict) -> dict:
    """LightGBM settings for the causal forest's outcome model E[Y | X].

    That is exactly what the naive model predicts, so we reuse its
    validation-tuned settings (num_leaves, learning_rate, number of trees).
    """
    return {**config.LGBM_BASE_PARAMS, "num_leaves": naive_best["num_leaves"],
            "learning_rate": naive_best["learning_rate"],
            "n_estimators": max(10, naive_best["n_estimators"]), "n_jobs": config.N_JOBS}


def make_causal_forest(params: dict, model_y_params: dict, seed: int = config.SEED):
    """Build an (unfitted) CausalForestDML.

    params["model_t"] chooses the propensity model P(treated | x):
      "constant" -> DummyClassifier(prior): predicts the overall treatment share for
                    everyone. Correct here because treatment was randomised.
      "lgbm"     -> a small LGBMClassifier, as you would need for observational data.
    """
    from econml.dml import CausalForestDML        # imported here: only causal-forest code pays the import cost
    from sklearn.dummy import DummyClassifier
    if params["model_t"] == "constant":
        model_t = DummyClassifier(strategy="prior")
    else:
        model_t = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.05,
                                     random_state=seed, n_jobs=config.N_JOBS, verbose=-1)
    return CausalForestDML(
        model_y=lgb.LGBMRegressor(**model_y_params), model_t=model_t, discrete_treatment=True,
        n_estimators=config.CF_N_ESTIMATORS, min_samples_leaf=params["min_samples_leaf"],
        max_samples=config.CF_MAX_SAMPLES, cv=config.CF_CV_FOLDS,
        inference=False,      # no per-customer confidence intervals: not needed for ranking, saves time
        n_jobs=config.N_JOBS, random_state=seed)


def subsample_rows(n_total: int, n_rows: int | None, seed: int) -> np.ndarray:
    """Sorted random row positions (without replacement); all rows if n_rows is None or too big."""
    if n_rows is None or n_rows >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, size=n_rows, replace=False))


def _as_array(X) -> np.ndarray:
    return np.asarray(X, dtype=np.float64)


class CausalForestModel:
    """Wrapper so the forest has the same predict_uplift/score API as the other models."""

    def __init__(self, est=None, params: dict | None = None, rows: int | None = None,
                 tuning_table: pd.DataFrame | None = None) -> None:
        self.est = est
        self.params = params or {}
        self.rows_ = rows
        self.tuning_table_ = tuning_table

    def fit(self, X, y, t, X_val, y_val, t_val, checkpoint_dir: Path, logger: logging.Logger,
            model_y_params: dict, grid: dict, tune_rows: int | None = None,
            seed: int = config.SEED) -> "CausalForestModel":
        """Tune on validation Qini, then fit the final forest on all of X (in this process).

        Used for Hillstrom and tests. Criteo's big final fit goes through
        cf_child_job instead, so its memory can be watched and capped.
        """
        best, table, best_est = tune_causal_forest(X, y, t, X_val, y_val, t_val, grid, model_y_params,
                                                   checkpoint_dir, logger, tune_rows, seed)
        self.tuning_table_, self.params = table, best
        if best_est is None:      # tuned on a subsample: refit the winner on all rows
            with track_run(f"fit cf final {best} on {len(X):,} rows", logger):
                best_est = make_causal_forest(best, model_y_params, seed)
                _fit_cf(best_est, X, y, t)
        self.est, self.rows_ = best_est, len(X)
        return self

    def predict_uplift(self, X) -> np.ndarray:
        return np.ravel(self.est.effect(_as_array(X)))

    def score(self, X) -> np.ndarray:
        return self.predict_uplift(X)

    @property
    def best_params_(self) -> dict:
        return {**self.params, "rows": self.rows_, "n_estimators": config.CF_N_ESTIMATORS}


def _fit_cf(est, X, y, t) -> None:
    """est.fit with EconML's chatty warnings silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(np.asarray(y, dtype=np.float64), np.asarray(t), X=_as_array(X))


def tune_causal_forest(X, y, t, X_val, y_val, t_val, grid: dict, model_y_params: dict,
                       checkpoint_dir: Path, logger: logging.Logger, tune_rows: int | None,
                       seed: int) -> tuple[dict, pd.DataFrame, object | None]:
    """Fit every grid candidate (on a seeded subsample if tune_rows is set) and score it by
    Qini on the VALIDATION rows. Each candidate's result is checkpointed (resume).

    Returns (best params, table, fitted best forest or None if it was fitted on a subsample).
    Candidate forests are only kept on disk when they were fitted on all rows (Hillstrom:
    small and reused as the final model); subsample candidates are stored as metrics only.
    """
    from src.metrics import qini_coef
    idx = subsample_rows(len(X), tune_rows, seed)
    keep = len(idx) == len(X)
    Xs, ys, ts = (X.iloc[idx] if hasattr(X, "iloc") else X[idx]), np.asarray(y)[idx], np.asarray(t)[idx]
    rows, ests = [], {}
    for cand in grid_candidates(grid):
        h = params_hash({**cand, "rows": len(idx), "seed": seed, "y": model_y_params,
                         "n_est": config.CF_N_ESTIMATORS, "ms": config.CF_MAX_SAMPLES})
        ckpt = checkpoint_dir / f"cf_cand__{h}.joblib"
        saved = load_checkpoint(ckpt)
        if saved is not None:
            logger.info("  resume: cf %s loaded from checkpoint (skipping fit)", cand)
        else:
            with track_run(f"fit cf {cand} on {len(idx):,} rows", logger) as st:
                est = make_causal_forest(cand, model_y_params, seed)
                _fit_cf(est, Xs, ys, ts)
                q = qini_coef(y_val, np.ravel(est.effect(_as_array(X_val))), t_val)
            saved = {"params": cand, "val_qini": float(q), "fit_seconds": st.seconds,
                     "peak_gb": st.peak_gb, "rows": len(idx), "est": est if keep else None}
            save_checkpoint(saved, ckpt, compress=3)
        ests[h] = saved["est"]
        rows.append({"tag": "cf", **cand, "rows": saved["rows"], "val_metric": "qini_coef",
                     "val_qini": saved["val_qini"], "fit_seconds": saved["fit_seconds"],
                     "peak_gb": saved["peak_gb"], "hash": h})
    table = pd.DataFrame(rows).sort_values("val_qini", ascending=False).reset_index(drop=True)
    best_row = table.iloc[0]
    best = {k: (best_row[k].item() if hasattr(best_row[k], "item") else best_row[k]) for k in grid}
    # Log the propensity-model comparison the brief asks for (same leaf size, both model_t).
    for leaf, g in table.groupby("min_samples_leaf"):
        q = g.set_index("model_t")["val_qini"]
        if {"constant", "lgbm"} <= set(q.index):
            logger.info("  cf leaf=%s: val Qini constant propensity %.4f vs LGBM propensity %.4f (diff %+.4f)",
                        leaf, q["constant"], q["lgbm"], q["lgbm"] - q["constant"])
    logger.info("  best cf: %s val Qini=%.4f", best, best_row["val_qini"])
    return best, table, ests[best_row["hash"]]


def cf_child_job(key: str, outcome: str, seed: int, n_rows: int | None, cf_params: dict,
                 model_y_params: dict, tuning_table: pd.DataFrame | None, out_path: str,
                 metrics_path: str) -> None:
    """Fit ONE causal forest in a separate process (see utils.run_with_limits).

    The child loads only the train/val rows of the given split itself, fits the
    forest on a seeded subsample of n_rows train rows, scores validation Qini,
    and writes the finished artifact (same format as src.train) plus a small JSON
    with the metrics. Test rows are never loaded here.
    """
    # Imports inside the function: a spawned child starts from a blank interpreter.
    from src.data import load_dataset
    from src.features import build_encoder
    from src.metrics import qini_coef
    from src.split import load_train_val, split_fingerprint
    logger = get_logger("cf_child")
    start = time.perf_counter()
    df = load_dataset(key)
    tr, va = load_train_val(key, seed)
    train_df, val_df = df.iloc[tr], df.iloc[va]
    del df
    enc = build_encoder(key, train_df)
    X_tr, X_va = enc.transform(train_df), enc.transform(val_df)
    idx = subsample_rows(len(X_tr), n_rows, seed)
    task = "regression" if outcome in config.DATASETS[key]["regression"] else "classification"
    logger.info("child: %s/%s seed %d, fitting cf %s on %s of %s train rows", key, outcome, seed,
                cf_params, f"{len(idx):,}", f"{len(X_tr):,}")
    est = make_causal_forest(cf_params, model_y_params, seed)
    _fit_cf(est, X_tr.iloc[idx], train_df[outcome].to_numpy(float)[idx], train_df["treatment"].to_numpy()[idx])
    fit_s = time.perf_counter() - start
    val_q = qini_coef(val_df[outcome].to_numpy(float), np.ravel(est.effect(_as_array(X_va))),
                      val_df["treatment"].to_numpy())
    model = CausalForestModel(est, cf_params, rows=len(idx), tuning_table=tuning_table)
    artifact = {"model": model, "model_name": "cf", "dataset": key, "outcome": outcome, "seed": seed,
                "task": task, "split_fingerprint": split_fingerprint(tr, va),
                "best_params": model.best_params_, "rows": len(idx), "val_qini": float(val_q)}
    save_checkpoint(artifact, Path(out_path), compress=3)
    write_json({"rows": len(idx), "val_qini": float(val_q), "fit_seconds": fit_s,
                "total_seconds": time.perf_counter() - start}, Path(metrics_path))
    logger.info("child: done, val Qini %.4f, %.0f s", val_q, time.perf_counter() - start)
