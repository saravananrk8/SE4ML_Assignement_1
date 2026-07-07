"""Pipeline Stage 3 - Model Training + Model Registry.

Trains the end-to-end estimator (preprocessing filter + classifier filter joined
into one ``Pipeline``) and persists it to a versioned Model Registry on disk.
The registry pattern decouples *training* from *serving*: the inference layer
only ever loads a governed, versioned artifact, never retrains inline.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import config
from .data_ingestion import load_dataset
from .data_preprocessing import build_preprocessor, split_features_target


def build_model() -> Pipeline:
    """Assemble the full pipe-and-filter estimator (preprocess -> classify)."""
    preprocessor = build_preprocessor()
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", classifier)])


def train_and_register(
    test_size: float = 0.2,
    regenerate_data: bool = False,
):
    """Train the model and register it. Returns fitted pipeline + split data.

    Returns
    -------
    dict with keys: pipeline, X_train, X_test, y_train, y_test, metadata.
    """
    frame = load_dataset(regenerate=regenerate_data)
    features, target = split_features_target(frame)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=config.RANDOM_STATE,
    )

    pipeline = build_model()
    pipeline.fit(X_train, y_train)

    # --- Register the versioned artifact --------------------------------- #
    joblib.dump(pipeline, config.MODEL_REGISTRY_PATH)

    metadata = {
        "model_name": "loan_default_random_forest",
        "model_version": "1.0.0",
        "algorithm": "RandomForestClassifier",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": config.FEATURES,
        "target": config.TARGET,
        "decision_threshold": config.DECISION_THRESHOLD,
        "random_state": config.RANDOM_STATE,
    }
    with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "metadata": metadata,
    }


if __name__ == "__main__":  # pragma: no cover - manual CLI use
    result = train_and_register(regenerate_data=True)
    md = result["metadata"]
    print("Model trained and registered.")
    print(f"  Registry : {config.MODEL_REGISTRY_PATH}")
    print(f"  Version  : {md['model_version']}")
    print(f"  Train/Test: {md['n_train']} / {md['n_test']}")
