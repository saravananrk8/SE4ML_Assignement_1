"""Pipeline Stage 2 - Data Preparation / Preprocessing.

Builds the reusable scikit-learn preprocessing transformer (the second filter in
the pipe-and-filter chain). Encapsulating cleaning + encoding + scaling inside a
single ``ColumnTransformer`` guarantees that the *exact* same transformations are
applied at training time and at inference time (train/serve skew prevention).
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor() -> ColumnTransformer:
    """Create the column-wise preprocessing transformer.

    Numeric features  -> median imputation + standard scaling.
    Categorical feats -> most-frequent imputation + one-hot encoding.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, config.NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def split_features_target(frame: pd.DataFrame):
    """Separate the feature matrix from the target vector."""
    features = frame[config.FEATURES].copy()
    target = frame[config.TARGET].copy()
    return features, target


def basic_data_quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column data-quality summary (used in the report/EDA).

    Columns: dtype, missing_count, missing_pct, n_unique.
    """
    report = pd.DataFrame(
        {
            "dtype": frame.dtypes.astype(str),
            "missing_count": frame.isna().sum(),
            "missing_pct": (frame.isna().mean() * 100).round(2),
            "n_unique": frame.nunique(),
        }
    )
    return report
