# Loan Default Prediction — SE4ML Assignment I

**Course:** AIMLCZG546 – Software Engineering for Machine Learning
**Assignment:** I — Requirements Formulation (GR4ML) & System Architecture
**Domain:** Credit Risk / Loan Default Prediction

A complete, reproducible ML system that predicts the probability a loan applicant
will default, built to demonstrate software-engineering practice for ML: GR4ML
requirements modelling, a system architecture separating ML and non-ML
components, and two implemented architectural patterns
(**Pipe-and-Filter Pipeline** + **Layered / Client-Server serving with a Model Registry**).

> **Group No:** `TODO_FILL_BY_STUDENT` — fill member names & contributions in
> [`report_submission.md`](report_submission.md) and the notebook title cell.

## Project structure

```
Assignment-1/
├── <GroupID>.ipynb              # Main submission notebook (rename to your group id)
├── report_submission.md         # Final report (export to PDF/DOCX for Taxila)
├── submission_checklist.md      # Requirement-by-requirement coverage audit
├── requirements.txt
├── README.md
├── architecture_diagram.mmd     # System architecture (ML vs non-ML)
├── business_view.mmd            # GR4ML Business View
├── analytics_design_view.mmd    # GR4ML Analytics Design View
├── data_preparation_view.mmd    # GR4ML Data Preparation View
├── assets/                      # Generated charts & rendered diagrams (screenshots)
├── data/                        # Cached synthetic dataset (auto-generated)
├── models/                      # Model Registry: versioned artifact + metadata
└── src/
    ├── config.py                # Shared configuration / feature schema
    ├── data_ingestion.py        # Pipeline Stage 1
    ├── data_preprocessing.py    # Pipeline Stage 2
    ├── train.py                 # Pipeline Stage 3 + Model Registry
    ├── evaluate.py              # Pipeline Stage 4
    ├── inference.py             # Serving layer (scoring)
    └── app.py                   # Layered CLI entrypoint
```

## Setup

```powershell
py -m pip install -r requirements.txt
```

## Run

Full pipe-and-filter flow (ingest → preprocess → train → evaluate → export charts):

```powershell
py -m src.app pipeline
```

Other commands:

```powershell
py -m src.app train       # train + register the model
py -m src.app evaluate    # print evaluation metrics + classification report
py -m src.app predict     # score the built-in sample application
```

Or open the notebook and run all cells top-to-bottom.

## Architectural patterns implemented

1. **Pipe-and-Filter (Pipeline) Architecture** — each stage in `src/` is an
   independent filter connected by well-defined data contracts; the scikit-learn
   `Pipeline` binds preprocessing and the classifier into a single reproducible flow.
2. **Layered / Client-Server Architecture with a Model Registry** —
   presentation (`app.py`) → service/inference (`inference.py`) → model layer
   (registered artifact in `models/`) → data layer (`data/`). Serving loads only a
   governed, versioned model and never retrains inline.

## Reproducibility

All randomness is seeded (`RANDOM_STATE = 42`). The dataset is generated
deterministically, so results are identical on every run and require no
downloads or credentials.
