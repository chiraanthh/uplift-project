"""Feature encoding. The encoder is fitted on TRAIN rows only, then reused unchanged.

Fitting on train only matters: if the one-hot categories (or any statistics)
were learned from validation/test rows too, information from those rows would
leak into the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src import config


def feature_columns(key: str) -> tuple[list[str], list[str]]:
    """(numeric, categorical) raw feature columns for a dataset, with a leakage guard."""
    spec = config.DATASETS[key]
    numeric, categorical = list(spec["numeric"]), list(spec["categorical"])
    leaked = config.FORBIDDEN_FEATURES & set(numeric + categorical)
    if leaked:
        raise ValueError(f"Leakage: {leaked} must never be used as features")
    return numeric, categorical


class FeatureEncoder:
    """Numeric columns pass through as float32; categoricals are one-hot encoded.

    fit() must be given training rows only. transform() works on any split;
    categories never seen in training become all-zeros (handle_unknown="ignore")
    instead of crashing.
    """

    def __init__(self, numeric: list[str], categorical: list[str]) -> None:
        self.numeric = numeric
        self.categorical = categorical
        self.ohe: OneHotEncoder | None = None
        self.feature_names_: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> "FeatureEncoder":
        """Learn the category levels from the training rows."""
        names = list(self.numeric)
        if self.categorical:
            # sparse_output=False -> a normal dense numpy array (our data is small).
            self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
            # pandas 3 uses a dedicated string dtype; casting to plain `object`
            # keeps scikit-learn's category handling predictable.
            self.ohe.fit(train_df[self.categorical].astype(object))
            names += list(self.ohe.get_feature_names_out(self.categorical))
        # LightGBM rejects some characters in feature names (e.g. ")" "$" ","),
        # so replace anything that isn't a letter, digit or underscore.
        self.feature_names_ = [_safe_name(n) for n in names]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the encoded float32 feature matrix as a DataFrame."""
        if not self.feature_names_:
            raise RuntimeError("Call fit() on training data first")
        blocks = [df[self.numeric].to_numpy(dtype=np.float32)]
        if self.ohe is not None:
            blocks.append(self.ohe.transform(df[self.categorical].astype(object)))
        # np.hstack glues the blocks side by side (same rows, more columns).
        return pd.DataFrame(np.hstack(blocks), columns=self.feature_names_, index=df.index)


def _safe_name(name: str) -> str:
    """'history_segment_1) $0 - $100' -> 'history_segment_1___0____100'."""
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)


def build_encoder(key: str, train_df: pd.DataFrame) -> FeatureEncoder:
    """Convenience: create the right encoder for dataset `key` and fit it on train rows."""
    numeric, categorical = feature_columns(key)
    return FeatureEncoder(numeric, categorical).fit(train_df)
