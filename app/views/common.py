"""Shared helpers for the app pages: cached file loaders, colours, labels, verdict badges.

The app never trains or tunes anything. It reads files written by the pipeline
(src.evaluate, src.simulate, src.explain) and, on the persona page only, scores the
customer you type in through api/scoring.py (mean of the 30 Hillstrom B seed S-learners, calibrated).
"""
from __future__ import annotations

import json

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from src import config

T = config.TABLES_DIR
LABEL = config.MODEL_LABELS
COLORS = {"random": "#8d8d8d", "naive": "#d1495b", "tlearner": "#00798c", "slearner": "#6a4c93",
          "ct": "#edae49", "ct_standard": "#8c564b", "cf": "#2a9d8f"}
# Shorter model names for app tables (Streamlit caps column width); "CT" = class transformation.
TABLE_LABEL = {**LABEL, "ct": "CT (transformed outcome)", "ct_standard": "CT (standard 50/50)"}
ASSUMPTION_NOTE = "**Rupee values are assumptions. Data is international (US/EU).**"
BADGE = {("significant", "better"): "🟢 significant ▲ better", ("significant", "worse"): "🔴 significant ▼ worse",
         ("marginal", "better"): "🟡 marginal ▲ better", ("marginal", "worse"): "🟠 marginal ▼ worse"}
PLAIN = {"noise": "⚪ noise", "not testable": "⚫ not testable", "baseline": "⚫ baseline (random, uncorrected)"}


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(T / name)


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((T / name).read_text())


@st.cache_data
def load_preview(key: str, n: int = 10) -> pd.DataFrame:
    """First n rows of the processed parquet, without loading the whole file."""
    batch = next(pq.ParquetFile(config.PROCESSED_DIR / f"{key}.parquet").iter_batches(batch_size=n))
    return batch.to_pandas()


@st.cache_data
def load_predictions(key: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    path = config.PREDICTIONS_DIR / f"s{config.SEED}" / f"{key}.parquet"
    return pd.read_parquet(path, columns=list(columns) if columns else None)


def ds_label(key: str) -> str:
    return config.DATASETS[key]["label"]


def badge(tier: str, mean_diff: float) -> str:
    """Tier from vs_naive.csv plus direction vs naive; green/yellow = better, red/orange = worse."""
    if tier in PLAIN:
        return PLAIN[tier]
    return BADGE.get((tier, "better" if mean_diff > 0 else "worse"), tier)


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


REQUIRED = ["master_results.csv", "vs_naive.csv", "overlap.csv", "dataset_stats.json", "profit_curves.csv",
            "sim_assumptions.json", "segment_uplift.csv", "segment_heterogeneity.csv", "persona_thresholds.json"]


def missing_outputs() -> list[str]:
    need = [T / n for n in REQUIRED] + [config.PREDICTIONS_DIR / f"s{config.SEED}" / f"{k}.parquet"
                                         for k in config.DATASETS]
    need.append(config.MODELS_DIR / "explain" / "hillstrom_b_visit_surrogate.joblib")
    return [str(p.relative_to(config.ROOT)) for p in need if not p.exists()]
