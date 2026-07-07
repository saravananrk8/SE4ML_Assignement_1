"""Pipeline Stage 1 - Data Ingestion.

Generates a realistic, fully reproducible synthetic loan-application dataset so
the whole assignment runs top-to-bottom with no external download or
authentication. The data-generating process embeds genuine, learnable credit
risk signal (credit score, debt-to-income, delinquencies, interest rate, etc.)
so the trained model is meaningful rather than random.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _zscore(values: np.ndarray) -> np.ndarray:
    """Standardise an array to zero mean / unit variance."""
    values = values.astype(float)
    std = values.std()
    if std == 0:
        return np.zeros_like(values)
    return (values - values.mean()) / std


def generate_loan_dataset(
    n_samples: int = 8000,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Create a synthetic but realistic loan dataset with a learnable target.

    Parameters
    ----------
    n_samples:
        Number of loan applications to generate.
    random_state:
        Seed for full reproducibility.

    Returns
    -------
    pandas.DataFrame
        Columns = FEATURES + [TARGET].
    """
    rng = np.random.default_rng(random_state)

    # --- Applicant / loan attributes ------------------------------------- #
    age = rng.integers(21, 70, n_samples)
    annual_income = np.round(rng.lognormal(mean=10.9, sigma=0.5, size=n_samples), 2)
    employment_length = rng.integers(0, 31, n_samples).astype(float)
    loan_amount = np.round(rng.uniform(1_000, 40_000, n_samples), 2)
    loan_term = rng.choice([36, 60], n_samples, p=[0.70, 0.30])
    interest_rate = np.round(rng.uniform(5.0, 25.0, n_samples), 2)
    credit_score = np.clip(rng.normal(680, 70, n_samples), 300, 850).astype(int)
    debt_to_income = np.round(np.clip(rng.normal(18, 8, n_samples), 0, 45), 2)
    num_open_accounts = rng.integers(1, 20, n_samples)
    num_delinquencies = rng.poisson(0.5, n_samples)
    credit_history_length = rng.integers(1, 30, n_samples)
    home_ownership = rng.choice(
        ["RENT", "MORTGAGE", "OWN"], n_samples, p=[0.45, 0.40, 0.15]
    )
    loan_purpose = rng.choice(
        [
            "debt_consolidation",
            "credit_card",
            "home_improvement",
            "major_purchase",
            "small_business",
        ],
        n_samples,
        p=[0.35, 0.25, 0.15, 0.15, 0.10],
    )

    # --- Categorical risk effects ---------------------------------------- #
    purpose_effect = np.select(
        [
            loan_purpose == "small_business",
            loan_purpose == "debt_consolidation",
            loan_purpose == "credit_card",
        ],
        [0.55, 0.20, 0.15],
        default=0.0,
    )
    home_effect = np.select(
        [home_ownership == "RENT", home_ownership == "OWN"],
        [0.30, -0.15],
        default=0.0,  # MORTGAGE
    )

    # --- Latent risk score (log-odds of default) ------------------------- #
    logit = (
        -1.45
        + 0.90 * _zscore(debt_to_income)
        + 1.05 * _zscore(interest_rate)
        - 1.25 * _zscore(credit_score.astype(float))
        + 0.80 * _zscore(num_delinquencies.astype(float))
        - 0.50 * _zscore(np.log(annual_income))
        + 0.40 * _zscore(loan_amount)
        - 0.30 * _zscore(employment_length)
        + purpose_effect
        + home_effect
        + rng.normal(0, 0.25, n_samples)  # irreducible noise
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    default = rng.binomial(1, probability)

    frame = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "employment_length": employment_length,
            "loan_amount": loan_amount,
            "interest_rate": interest_rate,
            "debt_to_income": debt_to_income,
            "credit_score": credit_score,
            "num_open_accounts": num_open_accounts,
            "num_delinquencies": num_delinquencies,
            "credit_history_length": credit_history_length,
            "loan_term": loan_term,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            config.TARGET: default,
        }
    )

    # --- Inject realistic missingness (after target is fixed) ------------ #
    missing_emp = rng.random(n_samples) < 0.08
    frame.loc[missing_emp, "employment_length"] = np.nan
    missing_dti = rng.random(n_samples) < 0.04
    frame.loc[missing_dti, "debt_to_income"] = np.nan

    return frame


def save_dataset(frame: pd.DataFrame, path=config.DATASET_PATH) -> None:
    """Persist the dataset to CSV (raw data layer)."""
    frame.to_csv(path, index=False)


def load_dataset(
    path=config.DATASET_PATH,
    regenerate: bool = False,
    n_samples: int = 8000,
) -> pd.DataFrame:
    """Load the dataset, generating and caching it on first use.

    This is the single ingestion entrypoint used by every downstream stage.
    """
    if regenerate or not path.exists():
        frame = generate_loan_dataset(n_samples=n_samples)
        save_dataset(frame, path)
        return frame
    return pd.read_csv(path)


if __name__ == "__main__":  # pragma: no cover - manual CLI use
    df = load_dataset(regenerate=True)
    print(f"Generated dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Default rate: {df[config.TARGET].mean():.3f}")
    print(f"Saved to: {config.DATASET_PATH}")
