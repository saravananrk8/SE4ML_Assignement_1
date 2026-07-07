"""Pipeline Stage 4 - Model Evaluation.

Computes the business-relevant classification metrics and renders the evaluation
charts (ROC curve, confusion matrix, precision-recall, feature importance) that
are embedded as screenshots in the report.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe rendering for CI / notebook export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config


def compute_metrics(pipeline, X_test, y_test, threshold: float = config.DECISION_THRESHOLD) -> dict:
    """Return the headline evaluation metrics as a dict."""
    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "average_precision": float(average_precision_score(y_test, proba)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "threshold": float(threshold),
        "ks_statistic": _ks_statistic(y_test, proba),
    }


def _ks_statistic(y_true, proba) -> float:
    """Kolmogorov-Smirnov separation - a standard credit-risk KPI."""
    y_true = np.asarray(y_true)
    order = np.argsort(proba)
    y_sorted = y_true[order]
    cum_bad = np.cumsum(y_sorted) / max(y_sorted.sum(), 1)
    cum_good = np.cumsum(1 - y_sorted) / max((1 - y_sorted).sum(), 1)
    return float(np.max(np.abs(cum_good - cum_bad)))


def text_report(pipeline, X_test, y_test, threshold: float = config.DECISION_THRESHOLD) -> str:
    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)
    return classification_report(y_test, preds, target_names=["Repaid", "Default"])


def plot_confusion_matrix(pipeline, X_test, y_test, threshold: float = config.DECISION_THRESHOLD,
                          save_path: Path | None = None):
    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)
    matrix = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["Repaid", "Default"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion Matrix (Loan Default)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_roc_curve(pipeline, X_test, y_test, save_path: Path | None = None):
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(pipeline, X_test, y_test, ax=ax, name="RandomForest")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def feature_importance(pipeline, top_n: int = 12) -> pd.DataFrame:
    """Extract impurity-based feature importances with human-readable names."""
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_
    frame = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    # Strip the ColumnTransformer prefixes for readability.
    frame["feature"] = frame["feature"].str.replace(
        r"^(numeric__|categorical__)", "", regex=True
    )
    return frame


def plot_feature_importance(pipeline, top_n: int = 12, save_path: Path | None = None):
    frame = feature_importance(pipeline, top_n=top_n)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(frame["feature"][::-1], frame["importance"][::-1], color="#2a6ebb")
    ax.set_title("Top Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


if __name__ == "__main__":  # pragma: no cover - manual CLI use
    from .train import train_and_register

    result = train_and_register()
    metrics = compute_metrics(result["pipeline"], result["X_test"], result["y_test"])
    print("Evaluation metrics:")
    for key, value in metrics.items():
        print(f"  {key:18s}: {value:.4f}")
