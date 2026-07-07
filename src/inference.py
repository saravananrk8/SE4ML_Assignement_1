"""Serving Layer - Inference.

Loads the governed artifact from the Model Registry and scores new loan
applications. This module represents the *Model / Inference layer* of the
Layered architecture and is the only component the API/service layer talks to
for predictions. It never trains a model inline.
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from . import config


class LoanDefaultScorer:
    """Thin serving wrapper around the registered model pipeline."""

    def __init__(self, registry_path=config.MODEL_REGISTRY_PATH,
                 metadata_path=config.MODEL_METADATA_PATH):
        if not registry_path.exists():
            raise FileNotFoundError(
                f"No registered model at {registry_path}. Run `python -m src.train` first."
            )
        self.pipeline = joblib.load(registry_path)
        self.metadata = {}
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as handle:
                self.metadata = json.load(handle)
        self.threshold = float(self.metadata.get("decision_threshold", config.DECISION_THRESHOLD))

    def score(self, application: dict | pd.DataFrame) -> dict:
        """Score a single application (dict) or the first row of a DataFrame.

        Returns a business-facing decision object.
        """
        if isinstance(application, dict):
            frame = pd.DataFrame([application])
        else:
            frame = application.copy()

        frame = frame[config.FEATURES]
        probability = float(self.pipeline.predict_proba(frame)[:, 1][0])
        is_high_risk = probability >= self.threshold
        return {
            "default_probability": round(probability, 4),
            "decision": "REVIEW/REJECT" if is_high_risk else "AUTO-APPROVE",
            "risk_band": _risk_band(probability),
            "threshold": self.threshold,
            "model_version": self.metadata.get("model_version", "unknown"),
        }

    def score_batch(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score many applications at once (batch serving path)."""
        features = frame[config.FEATURES]
        probabilities = self.pipeline.predict_proba(features)[:, 1]
        result = frame.copy()
        result["default_probability"] = probabilities.round(4)
        result["decision"] = [
            "REVIEW/REJECT" if p >= self.threshold else "AUTO-APPROVE" for p in probabilities
        ]
        result["risk_band"] = [_risk_band(p) for p in probabilities]
        return result


def _risk_band(probability: float) -> str:
    if probability < 0.15:
        return "LOW"
    if probability < 0.35:
        return "MEDIUM"
    if probability < 0.60:
        return "HIGH"
    return "VERY_HIGH"


# Example application used by the CLI / notebook demo.
SAMPLE_APPLICATION = {
    "age": 34,
    "annual_income": 52000.0,
    "employment_length": 5.0,
    "loan_amount": 18000.0,
    "interest_rate": 14.5,
    "debt_to_income": 22.0,
    "credit_score": 640,
    "num_open_accounts": 7,
    "num_delinquencies": 1,
    "credit_history_length": 8,
    "loan_term": 60,
    "home_ownership": "RENT",
    "loan_purpose": "small_business",
}


if __name__ == "__main__":  # pragma: no cover - manual CLI use
    scorer = LoanDefaultScorer()
    print("Scoring sample application:")
    print(json.dumps(scorer.score(SAMPLE_APPLICATION), indent=2))
