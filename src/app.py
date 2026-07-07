"""Layered application entrypoint / CLI orchestrator.

This is the *Presentation / Application layer*. It exposes the whole system
through a small command-line interface and delegates downward to the service
layers (ingestion -> preprocessing -> training -> evaluation -> serving),
demonstrating the Layered architecture end-to-end.

Usage
-----
    python -m src.app pipeline     # run the full pipe-and-filter flow + save assets
    python -m src.app train        # train + register the model only
    python -m src.app evaluate     # print evaluation metrics
    python -m src.app predict      # score the built-in sample application
"""
from __future__ import annotations

import argparse
import json

from . import config
from .data_ingestion import load_dataset
from .evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    text_report,
)
from .inference import SAMPLE_APPLICATION, LoanDefaultScorer
from .train import train_and_register


def cmd_train(_args) -> None:
    result = train_and_register(regenerate_data=True)
    print("[train] Model registered:", config.MODEL_REGISTRY_PATH)
    print("[train] Version:", result["metadata"]["model_version"])


def cmd_evaluate(_args) -> None:
    result = train_and_register()
    metrics = compute_metrics(result["pipeline"], result["X_test"], result["y_test"])
    print("[evaluate] Metrics:")
    print(json.dumps(metrics, indent=2))
    print(text_report(result["pipeline"], result["X_test"], result["y_test"]))


def cmd_predict(_args) -> None:
    scorer = LoanDefaultScorer()
    decision = scorer.score(SAMPLE_APPLICATION)
    print("[predict] Sample application decision:")
    print(json.dumps(decision, indent=2))


def cmd_pipeline(_args) -> None:
    """Run every filter of the pipeline and export report assets."""
    print("[pipeline] Stage 1: ingest data")
    frame = load_dataset(regenerate=True)
    print(f"           -> {frame.shape[0]} rows, default rate {frame[config.TARGET].mean():.3f}")

    print("[pipeline] Stage 2-3: preprocess + train + register")
    result = train_and_register()

    print("[pipeline] Stage 4: evaluate + export charts")
    metrics = compute_metrics(result["pipeline"], result["X_test"], result["y_test"])
    plot_confusion_matrix(result["pipeline"], result["X_test"], result["y_test"],
                          save_path=config.ASSETS_DIR / "confusion_matrix.png")
    plot_roc_curve(result["pipeline"], result["X_test"], result["y_test"],
                   save_path=config.ASSETS_DIR / "roc_curve.png")
    plot_feature_importance(result["pipeline"],
                            save_path=config.ASSETS_DIR / "feature_importance.png")
    print("[pipeline] Metrics:", json.dumps(metrics, indent=2))
    print("[pipeline] Assets saved to:", config.ASSETS_DIR)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Loan Default Prediction system CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="train and register the model").set_defaults(func=cmd_train)
    sub.add_parser("evaluate", help="print evaluation metrics").set_defaults(func=cmd_evaluate)
    sub.add_parser("predict", help="score the sample application").set_defaults(func=cmd_predict)
    sub.add_parser("pipeline", help="run the full pipeline + export assets").set_defaults(func=cmd_pipeline)
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
