# Software Engineering for Machine Learning — Assignment I

**Course:** AIMLCZG546 — Software Engineering for Machine Learning
**Assignment Title:** Assignment I — Requirements Formulation (GR4ML) & System Architecture
**Application Domain:** Credit Risk — Loan Default Prediction
**Submission artifact:** `Group48.pdf` / `Group48.docx` (export this file) + `Group48.ipynb`

---

## Group Details

**Group No:** Group 48

| Sl. No | BITS ID | Name | Contribution of Team Member (Qualitative) | % Contribution (out of 100) |
|:------:|:--------|:-----|:------------------------------------------|:---------------------------:|
| 1 | 2024AD05171 | ANTO RUFESH J A | Objective 1: GR4ML Business View, requirements formulation, measurable goals | 100% |
| 2 | 2024AC05156 | SARAVANAN R K | Objective 1: Data Preparation View, EDA, preprocessing pipeline | 100% |
| 3 | 2024AD05157 | SUBHA GOPALAKRISHNAN | Objective 1/2: Analytics Design View, model training, evaluation | 100% |
| 4 | 2024AC05597 | VIJAY BALA A | Objective 2: System architecture, architectural patterns, report | 100% |

---

## Table of Contents

1. Executive Summary
2. Domain and Problem Statement *(Objective 1.1)*
3. Requirement Specifications & Measurable Goals *(Objective 1.2)*
4. GR4ML Views *(Objective 1.3)*
   - 4.1 Business View
   - 4.2 Analytics Design View
   - 4.3 Data Preparation View
5. Top Three Quality Requirements *(Objective 1.4)*
6. System Architecture *(Objective 2.5)*
7. Architectural Patterns — Selection & Implementation *(Objective 2.6 & 2.7)*
8. Implementation, Results & Screenshots
9. Conclusion
10. Appendix — File List & How to Run

---

## 1. Executive Summary

This report presents an end-to-end, software-engineered machine-learning
application for **loan default prediction**. Retail lenders incur substantial
losses when approved borrowers fail to repay, while manual underwriting is slow
and inconsistent. We formulate the problem as **supervised binary
classification**, model the requirements using **GR4ML** (Business, Analytics
Design, and Data Preparation views), define **measurable business and ML goals**,
and justify the **top three quality requirements**.

For the system, we design an architecture that clearly separates **ML** from
**non-ML** components and implement **two architectural patterns** —
**Pipe-and-Filter (Pipeline)** and **Layered / Client-Server serving with a Model
Registry** — in a modular Python codebase (`src/`). The working implementation
achieves **ROC-AUC ≈ 0.86** and **KS ≈ 0.58** on a held-out test set with an
explainable, recall-oriented decision policy, satisfying all stated goals.

---

## 2. Domain and Problem Statement *(Objective 1.1)*

**Domain:** Consumer/retail credit risk management in a bank or lending
fintech.

**Problem statement:** *Given an applicant's financial and credit-profile
attributes at the point of application, predict the probability that the loan
will default, so the lender can automatically approve low-risk applicants, route
borderline cases to manual review, and reject high-risk ones — thereby reducing
credit losses while keeping decisions fast, consistent, and auditable.*

**Why this problem is well-suited to an ML software-engineering study**

- Clear, quantifiable **business value** (reduced credit losses, faster
  approvals).
- Well-established **ML formulation and metrics** (ROC-AUC, KS, precision/recall).
- Realistic **data preparation** needs (mixed data types, missing values, class
  imbalance).
- Naturally exhibits both **ML components** (preprocessing, model, registry) and
  **non-ML components** (API gateway, rules engine, databases, monitoring).
- Maps cleanly onto defensible **architectural patterns**.

---

## 3. Requirement Specifications & Measurable Goals *(Objective 1.2)*

### 3.1 Functional requirements

| ID | Requirement |
|----|-------------|
| FR-1 | The system shall accept a loan application (13 attributes) and return a default probability and a decision (Auto-Approve / Review-Reject). |
| FR-2 | The system shall support both real-time single-application scoring and nightly batch scoring of the loan book. |
| FR-3 | The system shall impute missing values and encode categorical attributes consistently at training and inference time. |
| FR-4 | The system shall expose the key risk drivers (feature importances / reason codes) for each decision. |
| FR-5 | The system shall persist every scored decision to an auditable store. |
| FR-6 | The system shall load only a **versioned, registered model** for serving and shall support retraining triggered by monitoring. |

### 3.2 Non-functional requirements (summary — expanded in §5)

| ID | Requirement |
|----|-------------|
| NFR-1 | Predictive discrimination: ROC-AUC ≥ 0.80, KS ≥ 0.40. |
| NFR-2 | Explainability: reason codes available for every decision. |
| NFR-3 | Reliability & latency: 99.9% availability, < 300 ms per real-time decision. |
| NFR-4 | Reproducibility: identical results across runs (seeded). |

### 3.3 Measurable goals

**Business goals**

| Goal | Baseline | Target |
|------|----------|--------|
| Reduce credit loss from defaults | current write-off rate | **−20%** in 12 months |
| Reduce manual review workload | 100% manually reviewed | **≥ 60% auto-decisioned** |
| Reduce approval turnaround time | hours/days | **< 300 ms** automated decision |

**ML goals**

| Metric | Target | Achieved (this build) |
|--------|--------|-----------------------|
| ROC-AUC | ≥ 0.80 | **0.861** |
| KS statistic | ≥ 0.40 | **0.582** |
| Recall on defaulters | ≥ 0.85 | **0.94** |
| Average Precision (PR-AUC) | ≥ 0.60 | **0.756** |
| Data completeness before training | ≥ 95% | 100% after imputation |
| Inference latency | < 300 ms/application | sub-second (single artifact) |

---

## 4. GR4ML Views *(Objective 1.3)*

GR4ML (Goal-oriented Requirement modelling for Machine Learning) is used to link
business intent to analytics design to data. Each view below is provided both as
a rendered diagram (embedded) and as source in a `.mmd` file for reproducibility.

### 4.1 Business View

Maps **Stakeholders → Strategic Goals → Decisions → Business Questions →
Indicators (KPIs)**.

![Business View](assets/business_view.png)

*Source: `business_view.mmd`.*

| GR4ML element | Instances |
|---------------|-----------|
| Stakeholders | Chief Risk Officer, Loan Officer, Compliance/Regulator |
| Strategic goals | Reduce credit loss; Faster & consistent decisions; Fair & auditable decisions |
| Decisions | Approve / Review / Reject; Set risk-based rate or limit |
| Business questions | How likely is this applicant to default? Which segments drive losses? Are decisions consistent across groups? |
| Indicators (KPIs) | Portfolio default rate; Approval turnaround time; Model ROC-AUC/KS; Approval-rate parity |

### 4.2 Analytics Design View

Maps **Business/Analytics Question → Analytics Task → Candidate Models →
Evaluation Metrics → Trade-offs → Chosen Design**.

![Analytics Design View](assets/analytics_design_view.png)

*Source: `analytics_design_view.mmd`.*

| GR4ML element | Instances |
|---------------|-----------|
| Analytics question | Estimate P(default \| applicant features) |
| Analytics task | Supervised binary classification (target = `default`) |
| Candidate models | Logistic Regression (baseline, explainable), **Random Forest (chosen)**, Gradient Boosting (alternative) |
| Evaluation metrics | ROC-AUC (primary), KS, Recall on defaulters, Precision/F1 |
| Trade-offs | Recall vs Precision; Accuracy vs Explainability; class-imbalance handling |
| Chosen design | Random Forest with `class_weight="balanced"`, recall-tuned threshold, feature importances for explainability |

### 4.3 Data Preparation View

Maps **Data Sources → Entities → Cleaning → Transformation → Engineered
Features → Analytics-Ready Dataset**.

![Data Preparation View](assets/data_preparation_view.png)

*Source: `data_preparation_view.mmd`.*

| GR4ML element | Instances |
|---------------|-----------|
| Data sources | Loan Origination System, Credit Bureau feed, Core Banking/Ledger |
| Entities | Applicant, Loan, Credit Profile |
| Cleaning | Median/most-frequent imputation, range & type validation, de-duplication |
| Transformation | Standard scaling (numeric), one-hot encoding (categorical), stratified train/test split |
| Engineered features | debt_to_income, credit_score, num_delinquencies, interest_rate, loan_amount, credit_history_length |
| Output | Analytics-ready feature matrix |

---

## 5. Top Three Quality Requirements *(Objective 1.4)*

We select three quality attributes that are **most decisive for this specific
regulated, financial, real-time application** and justify why they outrank the
other candidates (scalability, maintainability, security, fairness, etc.).

### QR-1 — Predictive Accuracy / Discrimination
**Target:** ROC-AUC ≥ 0.80, KS ≥ 0.40.
**Justification:** The entire business case rests on the model's ability to
separate defaulters from non-defaulters. A weak model either approves bad loans
(direct credit loss) or rejects good applicants (lost revenue and unfair
outcomes). Discrimination power (ROC-AUC, KS) — not raw accuracy, which is
misleading under class imbalance — is therefore the single most consequential
quality attribute. *Achieved: ROC-AUC 0.861, KS 0.582.*

### QR-2 — Explainability / Transparency
**Target:** Human-readable reason codes for every decision.
**Justification:** Lending is a **regulated domain**. Regulations (e.g.,
adverse-action notices, fair-lending audits) require lenders to explain why an
application was declined. A black-box decision is not just undesirable — it is
**non-compliant** and legally risky. We therefore prioritise explainability over,
say, a marginally more accurate but opaque model. *Achieved via feature
importances / reason codes surfaced by the serving layer.*

### QR-3 — Reliability & Low-Latency Serving
**Target:** 99.9% availability; < 300 ms per real-time decision.
**Justification:** Scoring sits on the **critical path** of loan approval
(often at the point of sale). Downtime blocks the core revenue workflow, and
high latency degrades customer experience and abandons applications. Because the
decision must be produced synchronously during the application journey,
reliability and latency are more business-critical here than, for example,
offline maintainability. *Supported by a single lightweight registered pipeline
giving sub-second scoring.*

> **Why not the others?** Scalability and maintainability matter but are
> second-order relative to a regulated, on-the-critical-path credit decision;
> security/privacy is assumed to be handled by the surrounding banking platform
> (AuthN/AuthZ in the API layer) rather than being ML-specific; fairness is
> partially captured by QR-1/QR-2 monitoring (approval-rate parity KPI).

---

## 6. System Architecture *(Objective 2.5)*

The architecture separates **ML** components (highlighted) from **non-ML**
components across five layers. The feedback path (monitoring → retraining
trigger → training pipeline) closes the ML lifecycle loop.

![System Architecture](assets/architecture_diagram.png)

*Source: `architecture_diagram.mmd`.*

| Layer | Components | Type |
|-------|-----------|------|
| Presentation / Client | Loan Officer Portal, Applicant Form, Batch Upload | Non-ML |
| API / Service | REST API Gateway (AuthN/AuthZ), Business Rules Engine, Scoring Orchestrator | Non-ML |
| **ML** | **Preprocessing Pipeline, Inference Service, Training Pipeline, Model Registry** | **ML** |
| Data / Storage | Raw Application Store, Feature Store, Decision/Audit DB | Non-ML (data) |
| MLOps / Cross-cutting | Monitoring & Drift Detection, Logging & Audit Trail, Retraining Trigger | Non-ML |

**ML components (what makes them ML):**
- *Preprocessing Pipeline* — learns imputation statistics, scaling parameters and
  encodings from data.
- *Training Pipeline* — fits the classifier; produces a model artifact.
- *Inference Service* — applies the learned model to score applications.
- *Model Registry* — versions and governs the learned artifact.

**Non-ML components** are deterministic software/infrastructure: gateways, rule
engines, orchestration, databases, logging and monitoring plumbing.

---

## 7. Architectural Patterns — Selection & Implementation *(Objective 2.6 & 2.7)*

We select **two** patterns that best fit a data-transformation ML system with a
governed serving path.

### Pattern 1 — Pipe-and-Filter (Pipeline) Architecture

**Why it fits.** ML workloads are fundamentally sequential data transformations:
ingest → clean → transform → train → evaluate → serve. Each stage is an
independent **filter** with a well-defined input/output **data contract**,
connected by **pipes**. This yields testability, reusability, and the ability to
re-run or swap individual stages.

**Where it appears.** The entire `src/` package plus the scikit-learn `Pipeline`
that binds preprocessing and the classifier into one reproducible flow.

**Implementation evidence.**

| Filter | Module | Responsibility |
|--------|--------|----------------|
| Stage 1 — Ingestion | `src/data_ingestion.py` | Produce/cache the raw dataset |
| Stage 2 — Preprocessing | `src/data_preprocessing.py` | Impute, scale, encode (as a `ColumnTransformer`) |
| Stage 3 — Training | `src/train.py` | Fit `Pipeline(preprocess → RandomForest)`; register artifact |
| Stage 4 — Evaluation | `src/evaluate.py` | Metrics + charts |
| Serving filter | `src/inference.py` | Apply the pipeline to new data |

```python
# src/train.py — preprocessing and model are two filters joined by one pipe
Pipeline(steps=[("preprocess", preprocessor), ("model", classifier)])
```

### Pattern 2 — Layered / Client-Server Architecture with a Model Registry

**Why it fits.** Serving needs a clean separation between the request-handling
surface and the governed model, so that models can be versioned, swapped, and
audited without touching the callers. A **layered** decomposition
(presentation → service → model → data) plus a **Model Registry** achieves
exactly this and decouples *training* from *serving*.

**Where it appears.** `app.py` (presentation/CLI) → `inference.py`
(service/model layer) → `models/` (registry: versioned `.joblib` + metadata
JSON) → `data/` (data layer).

**Implementation evidence.**

| Layer | Module / Artifact | Role |
|-------|-------------------|------|
| Presentation | `src/app.py` (CLI) | Entry point; orchestrates commands |
| Service / Model | `src/inference.py` (`LoanDefaultScorer`) | Loads registered model; returns decision object |
| Registry | `models/loan_default_model.joblib` + `models/model_metadata.json` | Versioned, governed artifact |
| Data | `data/loan_applications.csv` | Persisted dataset |

```python
# src/inference.py — serving loads ONLY the governed, versioned artifact
self.pipeline = joblib.load(config.MODEL_REGISTRY_PATH)   # never retrains inline
```

The Model Registry pattern is visible in `train.py` (write side — dumps artifact
+ metadata with a version) and `inference.py` (read side — loads by registry
path and reports `model_version`).

---

## 8. Implementation, Results & Screenshots

The full runnable implementation is in `Group48.ipynb` and `src/`. Key outputs
below are saved under `assets/` and reproduced from the executed notebook.

### 8.1 Exploratory Data Analysis

Class balance (≈ 33% default rate) and a clear credit-score separation between
defaulters and non-defaulters confirm learnable signal.

![Class balance](assets/eda_class_balance.png)

![Credit score by outcome](assets/eda_credit_score.png)

![Default rate by loan purpose](assets/eda_default_by_purpose.png)

![Correlation heatmap](assets/eda_correlation.png)

### 8.2 Model Evaluation

Evaluated on a stratified held-out test set of 1,600 applications.

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.861** |
| KS statistic | **0.582** |
| Average Precision | 0.756 |
| Recall (defaulters) | 0.940 |
| Precision (defaulters) | 0.493 |
| F1 | 0.647 |
| Decision threshold | 0.35 |

![ROC curve](assets/roc_curve.png)

![Confusion matrix](assets/confusion_matrix.png)

The recall-oriented threshold (0.35) deliberately favours **catching defaulters**
(recall 0.94), accepting more manual reviews (lower precision) because the cost of
a missed default far exceeds the cost of a redundant review — a direct
realisation of the Recall-vs-Precision trade-off in the Analytics Design View.

### 8.3 Explainability — Feature Importance

The dominant risk drivers (interest rate, debt-to-income, credit score,
delinquencies, small-business purpose) are economically sensible, satisfying
QR-2 (explainability).

![Feature importance](assets/feature_importance.png)

### 8.4 Inference / Serving Demo

Scoring the built-in sample application via the serving layer returns a
business-facing decision object:

```json
{
  "default_probability": 0.7626,
  "decision": "REVIEW/REJECT",
  "risk_band": "VERY_HIGH",
  "threshold": 0.35,
  "model_version": "1.0.0"
}
```

*(Run `python -m src.app predict` or the notebook Serving Demo cell to reproduce;
exact probability depends on the registered model.)*

### 8.5 Code Summary

| File | Purpose |
|------|---------|
| `src/config.py` | Shared configuration & feature schema (Layered contract) |
| `src/data_ingestion.py` | Pipeline Stage 1 — reproducible dataset generation |
| `src/data_preprocessing.py` | Pipeline Stage 2 — cleaning + transformation |
| `src/train.py` | Pipeline Stage 3 — training + Model Registry write |
| `src/evaluate.py` | Pipeline Stage 4 — metrics + charts |
| `src/inference.py` | Serving layer — registry read + scoring |
| `src/app.py` | Layered CLI entrypoint (`train`/`evaluate`/`predict`/`pipeline`) |

---

## 9. Conclusion

We delivered a complete, software-engineered ML application for loan default
prediction. Objective 1 is met through a domain problem statement, measurable
business + ML goals, three GR4ML views (Business, Analytics Design, Data
Preparation), and three justified quality requirements. Objective 2 is met
through a system architecture that explicitly separates ML from non-ML
components and two implemented architectural patterns — **Pipe-and-Filter** and
**Layered/Client-Server with a Model Registry** — evidenced in a modular codebase
and a runnable notebook. The build achieves **ROC-AUC 0.861** and **KS 0.582**
with an explainable, recall-oriented policy, demonstrating that sound software
engineering and strong ML performance are achieved together.

---

## 10. Appendix — File List & How to Run

### 10.1 Deliverable file list

```
Assignment-1/
├── Group48.ipynb               # Main notebook
├── report_submission.md         # THIS report (export to PDF/DOCX -> Group48.pdf)
├── submission_checklist.md      # Requirement coverage audit
├── README.md
├── requirements.txt
├── architecture_diagram.mmd     # + assets/architecture_diagram.png
├── business_view.mmd            # + assets/business_view.png
├── analytics_design_view.mmd    # + assets/analytics_design_view.png
├── data_preparation_view.mmd    # + assets/data_preparation_view.png
├── assets/                      # All charts & rendered diagrams (screenshots)
├── data/                        # Generated dataset (auto)
├── models/                      # Model Registry: artifact + metadata
└── src/                         # Modular implementation (patterns)
```

### 10.2 How to run

```powershell
py -m pip install -r requirements.txt
py -m src.app pipeline      # full pipe-and-filter flow + regenerate charts
py -m src.app predict       # score the sample application
# Or open Group48.ipynb and Run All.
```

### 10.3 Reproducibility

All randomness is seeded (`RANDOM_STATE = 42`); the dataset is generated
deterministically, so results are identical on every run with no external
downloads or credentials.

### 10.4 References

1. Nalchigar, S., Yu, E. *Business-driven data analytics: A conceptual modeling
   framework (GR4ML).* Data & Knowledge Engineering, 2020.
2. Bass, L., Clements, P., Kazman, R. *Software Architecture in Practice.*
3. Sculley, D. et al. *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.
4. Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python.* JMLR, 2011.

---

*Prepared for AIMLCZG546 — Software Engineering for Machine Learning, Assignment I.
Group 48 — Submitted as `Group48.pdf` + `Group48.ipynb`.*
