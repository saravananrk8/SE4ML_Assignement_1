# Submission Checklist — SE4ML Assignment I

**Course:** AIMLCZG546 — Software Engineering for Machine Learning
**Domain:** Loan Default Prediction (Credit Risk)

Use this to verify every assignment criterion before uploading to Taxila.

## Objective 1 — Requirements Formulation [5 Marks]

| # | Requirement | Where covered | Status |
|---|-------------|---------------|:------:|
| 1.1 | Select a domain & define an ML problem statement | Report §2; Notebook §1 | ✅ |
| 1.2 | Requirement specifications | Report §3.1–3.2 | ✅ |
| 1.2 | Measurable goals (business + ML) | Report §3.3; Notebook §10 | ✅ |
| 1.3 | GR4ML **Business View** | Report §4.1; `business_view.mmd`; `assets/business_view.png` | ✅ |
| 1.3 | GR4ML **Analytics Design View** | Report §4.2; `analytics_design_view.mmd`; `assets/analytics_design_view.png` | ✅ |
| 1.3 | GR4ML **Data Preparation View** | Report §4.3; `data_preparation_view.mmd`; `assets/data_preparation_view.png` | ✅ |
| 1.4 | Top 3 quality requirements + justification | Report §5; Notebook §10 | ✅ |

## Objective 2 — System Architecture [5 Marks]

| # | Requirement | Where covered | Status |
|---|-------------|---------------|:------:|
| 2.5 | Architecture diagram (ML + non-ML components) | Report §6; `architecture_diagram.mmd`; `assets/architecture_diagram.png` | ✅ |
| 2.6 | Two relevant architectural patterns selected | Report §7 (Pipe-and-Filter; Layered + Model Registry) | ✅ |
| 2.7 | Patterns implemented with technologies/tools | `src/` modules; Notebook §9; Report §7 | ✅ |

## Submission Guidelines

| # | Requirement | Where covered | Status |
|---|-------------|---------------|:------:|
| S1 | Project details + explanation | `report_submission.md` (full) | ✅ |
| S2 | Screenshots of the application | `assets/*.png` embedded in report §8 | ✅ |
| S3 | Code | `src/`, `GroupXX.ipynb` | ✅ |
| S4 | Group member names & contribution table | Report "Group Details"; Notebook §2 | ⬜ `TODO_FILL_BY_STUDENT` |
| S5 | Naming: notebook `<GroupID>.ipynb` | Rename `GroupXX.ipynb` | ⬜ `TODO_FILL_BY_STUDENT` |
| S6 | Naming: report `<GroupID>.pdf` / `.docx` | Export `report_submission.md` | ⬜ `TODO_FILL_BY_STUDENT` |

## Content quality checks

| Item | Status |
|------|:------:|
| Problem statement is domain-specific & ML-appropriate | ✅ |
| Measurable goals include business + ML metrics | ✅ |
| GR4ML views show stakeholders/goals/decisions/questions/indicators | ✅ |
| Analytics view shows tasks/models/metrics/trade-offs | ✅ |
| Data prep view shows sources/entities/cleaning/features | ✅ |
| Quality requirements include requirement **and** justification | ✅ |
| Architecture visibly separates ML vs non-ML | ✅ |
| Patterns shown in module structure & data flow (not just theory) | ✅ |
| Notebook runs top-to-bottom with no errors | ✅ (verified) |
| Charts saved to `assets/` for screenshots | ✅ |
| Reproducible (seeded, no external downloads) | ✅ |

## Actions still required by the student (before upload)

1. Fill all `TODO_FILL_BY_STUDENT` fields:
   - Group number (report + notebook title cell).
   - BITS IDs, names, qualitative + percentage contributions (must sum to 100).
2. Rename `GroupXX.ipynb` → `<YourGroupID>.ipynb`.
3. Export `report_submission.md` → `<YourGroupID>.pdf` (or `.docx`).
   - VS Code: install a Markdown-to-PDF extension, or
   - Pandoc: `pandoc report_submission.md -o <GroupID>.pdf`.
4. (Optional) Re-run `py -m src.app pipeline` to refresh charts.
5. Upload `<GroupID>.pdf`/`.docx` (and `<GroupID>.ipynb`) to Taxila.

## Achieved results snapshot

| Metric | Target | Achieved |
|--------|--------|----------|
| ROC-AUC | ≥ 0.80 | **0.861** |
| KS statistic | ≥ 0.40 | **0.582** |
| Recall (defaulters) | ≥ 0.85 | **0.940** |
| Average Precision | ≥ 0.60 | **0.756** |
