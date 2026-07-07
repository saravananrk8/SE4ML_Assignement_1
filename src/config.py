"""Central configuration for the Loan Default Prediction system.

Keeping paths and the feature schema in one place is a concrete expression of
the Layered architecture: every layer (ingestion, preprocessing, training,
serving) depends on this single configuration contract rather than on each
other's internal details.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
ASSETS_DIR: Path = ROOT_DIR / "assets"
MODELS_DIR: Path = ROOT_DIR / "models"

for _directory in (DATA_DIR, ASSETS_DIR, MODELS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

DATASET_PATH: Path = DATA_DIR / "loan_applications.csv"
MODEL_REGISTRY_PATH: Path = MODELS_DIR / "loan_default_model.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42

# --------------------------------------------------------------------------- #
# Feature schema (data contract shared across all layers)
# --------------------------------------------------------------------------- #
TARGET: str = "default"

NUMERIC_FEATURES: list[str] = [
    "age",
    "annual_income",
    "employment_length",
    "loan_amount",
    "interest_rate",
    "debt_to_income",
    "credit_score",
    "num_open_accounts",
    "num_delinquencies",
    "credit_history_length",
]

CATEGORICAL_FEATURES: list[str] = [
    "loan_term",
    "home_ownership",
    "loan_purpose",
]

FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# --------------------------------------------------------------------------- #
# Business decision threshold
# --------------------------------------------------------------------------- #
# Probability above which an application is flagged as "likely to default"
# and routed to manual review / rejection. Tuned in evaluate.py.
DECISION_THRESHOLD: float = 0.35
