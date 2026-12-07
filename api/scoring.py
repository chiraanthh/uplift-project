"""The ONE scoring source for the product API and the Streamlit persona pages.

Loads the 30 Hillstrom B / visit seed models once and scores raw customer rows:
    uplift_raw         mean S-learner uplift f(x,1) - f(x,0) over the 30 seeds (probability)
    uplift_calibrated  uplift_raw through the isotonic map fitted on held-out test rows (api.calibration)
    uplift_std         std (ddof=1) of the 30 raw uplifts: model disagreement, not a CI
    baseline           mean f(x,0) = P(visit | no e-mail)
    naive_score        mean of the 30 naive response models
    persona            src.explain.persona_label(uplift_calibrated, baseline) with persona_thresholds.json
    reasons            top-3 per-customer SHAP of the existing seed-42 surrogate (src.explain), plain English

Ranking uses uplift_raw (the isotonic map is non-decreasing, so this is the calibrated order with ties broken
by the model). This module has no web-framework imports: FastAPI (api/engine.py) and Streamlit
(app/views/persona.py, app/routes/story_persona.py) both import it, so the same customer gets the same
numbers and label in both apps.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src import config
from src.explain import (PERSONA_FEATURES, SUGGESTION, group_values, history_segment_for, load_persona_bundle,
                         persona_label, slearner_parts)
from src.train import artifact_path, encoder_path
from api.calibration import TABLE as CALIBRATION_TABLE, apply_map, load_map

KEY, OUTCOME = "hillstrom_b", "visit"
SEEDS = list(config.EXTENDED_SEEDS)
T = config.TABLES_DIR

CATEGORY_LABELS = {"Surburban": "Suburban"}
ACTION = {"Persuadable": "target", "Persuadable (high base)": "target", "Sure thing": "skip",
          "Lost cause": "skip", "Sleeping dog": "skip"}


# ---------------------------------------------------------------------------
# Plain-English reasons
# ---------------------------------------------------------------------------
def reason_phrase(feature: str, value) -> str:
    if feature == "recency":
        v = int(value)
        return f"Last bought {v} month{'s' if v != 1 else ''} ago"
    if feature == "history":
        return f"Spent ${float(value):,.0f} in the past year"
    if feature == "history_segment":
        return f"Past-year spend band {str(value).split(') ', 1)[-1]}"
    if feature in ("mens", "womens"):
        kind = "men's" if feature == "mens" else "women's"
        return f"Bought {kind} items in the past year" if int(value) else f"No {kind} items in the past year"
    if feature == "newbie":
        return "New customer this year" if int(value) else "Not a new customer"
    if feature == "zip_code":
        return f"Lives in a {CATEGORY_LABELS.get(value, value).lower()} area"
    if feature == "channel":
        return {"Web": "Buys on the web", "Phone": "Buys by phone",
                "Multichannel": "Buys through several channels"}.get(value, f"Channel {value}")
    return f"{feature} = {value}"


def reason_text(feature: str, value, effect_pp: float) -> str:
    if abs(effect_pp) < 0.005:
        return f"{reason_phrase(feature, value)}: barely changes the e-mail effect"
    return f"{reason_phrase(feature, value)}: {'raises' if effect_pp > 0 else 'lowers'} the e-mail effect"


def top_k_contributions(g: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised src.explain.reason_items: indices and values of the k largest |SHAP| per row (tested equal)."""
    idx = np.argsort(-np.abs(g), axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(g, idx, axis=1)


def _py(v):
    return v.item() if hasattr(v, "item") else v


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------
class Ensemble:
    def __init__(self) -> None:
        missing = [p for s in SEEDS for p in (artifact_path(s, KEY, OUTCOME, "slearner"),
                                              artifact_path(s, KEY, OUTCOME, "naive"), encoder_path(s, KEY))
                   if not p.exists()]
        if not CALIBRATION_TABLE.exists():
            missing.append(CALIBRATION_TABLE)
        if missing:
            raise RuntimeError(f"{len(missing)} model files missing (e.g. {missing[0]}). Run the pipeline in "
                               "README section 2 or scripts/fetch_models.sh first.")
        self.slearners = [joblib.load(artifact_path(s, KEY, OUTCOME, "slearner"))["model"] for s in SEEDS]
        self.naives = [joblib.load(artifact_path(s, KEY, OUTCOME, "naive"))["model"] for s in SEEDS]
        self.encoders = [joblib.load(encoder_path(s, KEY))["encoder"] for s in SEEDS]
        self.bundle = load_persona_bundle(KEY)                     # seed-42 surrogate + its encoder
        self.sur_encoder = self.encoders[SEEDS.index(self.bundle["seed"])]
        self.groups_order = list(dict.fromkeys(self.bundle["groups"]))
        self.thresholds = json.loads((T / "persona_thresholds.json").read_text())
        self.cal_x, self.cal_y = load_map()
        # Encoders with identical columns and categories give identical matrices: transform once per signature.
        self._sig = [self._signature(e) for e in self.encoders]

    @staticmethod
    def _signature(enc) -> tuple:
        cats = tuple(tuple(map(str, c)) for c in enc.ohe.categories_) if enc.ohe is not None else ()
        return tuple(enc.numeric), tuple(enc.categorical), cats, tuple(enc.feature_names_)

    @property
    def categories(self) -> dict[str, list[str]]:
        enc = self.encoders[0]
        return {c: [str(x) for x in cats] for c, cats in zip(enc.categorical, enc.ohe.categories_)}

    # -- raw rows -> matrices --------------------------------------------------------
    @staticmethod
    def frame(rows) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=PERSONA_FEATURES) if not isinstance(rows, pd.DataFrame) else \
            rows[PERSONA_FEATURES].copy()
        for c in ("recency", "mens", "womens", "newbie"):
            df[c] = df[c].astype(int)
        df["history"] = df["history"].astype(float)
        df["history_segment"] = df["history"].map(history_segment_for)
        return df.reset_index(drop=True)

    def per_seed(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(uplift, baseline, naive), each [n_seeds x n_rows], in SEEDS order."""
        cache: dict[tuple, pd.DataFrame] = {}
        U, B, N = [], [], []
        for m, nm, enc, sig in zip(self.slearners, self.naives, self.encoders, self._sig):
            if sig not in cache:
                cache[sig] = enc.transform(df)
            X = cache[sig]
            u, b = slearner_parts(m, X)
            U.append(u)
            B.append(b)
            N.append(nm.score(X))
        return np.array(U), np.array(B), np.array(N)

    def calibrate(self, uplift_raw) -> np.ndarray:
        return apply_map(uplift_raw, self.cal_x, self.cal_y)

    def label(self, uplift_calibrated: float, baseline: float) -> str:
        return persona_label(uplift_calibrated, baseline, self.thresholds)

    def score_arrays(self, df: pd.DataFrame) -> dict[str, np.ndarray | list]:
        U, B, N = self.per_seed(df)
        raw = U.mean(0)
        cal = self.calibrate(raw)
        base = B.mean(0)
        return {"uplift_raw": raw, "uplift_calibrated": cal, "uplift_std": U.std(0, ddof=1), "baseline": base,
                "naive_score": N.mean(0), "persona": [self.label(c, b) for c, b in zip(cal, base)]}

    def contributions(self, df: pd.DataFrame) -> np.ndarray:
        """Per-customer SHAP of the surrogate per original feature (probability). LightGBM pred_contrib is
        TreeSHAP, identical to shap.TreeExplainer on this model (tested)."""
        X = self.sur_encoder.transform(df)
        contrib = self.bundle["surrogate"].predict(X, pred_contrib=True)[:, :-1]
        return group_values(contrib, self.bundle["groups"])[self.groups_order].to_numpy()

    def reasons(self, df: pd.DataFrame) -> list[list[dict]]:
        if len(df) == 0:
            return []
        idx, vals = top_k_contributions(self.contributions(df))
        out = []
        for i in range(len(df)):
            items = []
            for j, v in zip(idx[i], vals[i]):
                f = self.groups_order[j]
                val = _py(df[f].iat[i])
                items.append({"feature": f, "value": val, "effect_pp": float(v * 100),
                              "text": reason_text(f, val, float(v * 100))})
            out.append(items)
        return out

    def score_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Table form for the Streamlit pages: one row per customer, the same numbers the API returns."""
        missing = [c for c in PERSONA_FEATURES if c not in raw.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        df = self.frame(raw)
        s = self.score_arrays(df)
        reasons = self.reasons(df)
        out = df.copy()
        out["uplift_pp"] = s["uplift_calibrated"] * 100
        out["uplift_raw_pp"] = s["uplift_raw"] * 100
        out["uplift_spread_pp"] = s["uplift_std"] * 100
        out["baseline_visit_prob"] = s["baseline"]
        out["naive_visit_prob"] = s["naive_score"]
        out["label"] = s["persona"]
        out["suggestion"] = out["label"].map(SUGGESTION)
        out["reasons"] = [" | ".join(r["text"] for r in rs) for rs in reasons]
        out["reason_items"] = [[(r["feature"], r["value"], r["effect_pp"]) for r in rs] for rs in reasons]
        return out


@lru_cache(maxsize=1)
def get_ensemble() -> Ensemble:
    """Process-wide singleton (the API and Streamlit each load the models once)."""
    return Ensemble()
