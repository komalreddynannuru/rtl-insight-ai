# RTL Insight AI

**An Explainable and Data-Quality-Aware Intelligent Platform for RTL Defect Detection and Synthesis Performance Prediction**

> **Project Status:** Phases 0–6 are **completed** — working end-to-end with two independent trained AI engines, explainability (SHAP), OOD/uncertainty estimation, transparent quality assessment, design comparison, SQLite history (no raw source stored), PDF/CSV/JSON reports, and an **8-page Streamlit dashboard**.

## Quick Start — 3 Ways to Run Locally on Your Laptop

1. **Double-Click Desktop App Mode (Windows):** Double-click `launch_rtl_insight_desktop.bat` to open RTL Insight AI in a standalone Edge desktop window (running 100% locally on `127.0.0.1`).
2. **Streamlit Web UI:**
```powershell
python -m streamlit run app/main.py
```
3. **Standalone Terminal CLI (Zero Web Server / No `localhost`):**
```powershell
python cli.py examples/counter8.v --pdf report.pdf --csv report.csv
python cli.py examples/counter8.v examples/style_review.v --compare --pdf compare.pdf
```

## Run Automated Tests

```powershell
python -m unittest discover -s tests -v
```

## System Architecture

- **Engine 1 — RTL Defect Detection (`backend/defect_detection/`):** Trained independently on validated **VeriBugBench v1.0** (`2,518` rows: `2,427` synthetic mutants + `91` clean baselines across `45` projects; **0 real-world commit bugs**, 26.7:1 imbalance). Never claims a prediction is a confirmed functional bug.
  - Binary (`HistGradientBoosting`): 5-fold project-grouped CV `bal_acc=0.5539`, `macro-F1=0.5286`, `ROC-AUC=0.5858` (vs. Dummy baseline `clean F1=0.0000`).
  - Multi-class 6 fault families (`XGBoost`): `acc=0.4211`, `bal_acc=0.2727`, `macro-F1=0.2420`.
- **Engine 2 — RTL Synthesis Performance Prediction (`backend/synthesis_prediction/`):** Trained independently on **`1,999 / 2,004` canonical unmutated CircuitNet 3.0 pairs** (`1,780` validated, fetched disk-safely via HTTP Range: `7.13 MB`). Silicon **`area` is unavailable**; units are dataset-native (PDK/.lib omitted).
  - 5-fold `GroupKFold` OOF `R²`: `max_cell_delay` `+0.578`, `total_power` `+0.543` (`XGBoost_log1p`, MAE `6.26`, MAPE `56.9%`), `mean_cell_delay` `+0.538` (MAPE `8.9%`), `cell_count` `+0.512` (`XGBoost_log1p`, MAE `592.7`, MAPE `49.9%`), `max_at` `+0.170`, `wns` `+0.123`, `tns` `+0.101`.
- **Advanced Intelligence (`backend/quality_assessment/`, `backend/design_comparison/`, `backend/report_generation/`):** Transparent rubric quality assessment, rule-based improvement suggestions, review-priority risk analysis, compatibility-guarded multi-design comparison, SQLite history (no raw RTL stored), and ReportLab PDF/CSV/JSON exports.
- **Dashboard (`app/`):** 8 Streamlit pages — Home, RTL Upload & Validation, Defect Detection, Synthesis Prediction, Design Comparison, RTL Quality Assessment, Dataset Quality Dashboard, and Reports & History.

## Key Documentation

- [Architecture, Team Plan & Risk Register](docs/architecture_and_plan.md)
- [Data Validation Summary & Approval Gate](docs/data_validation_summary.md)
- [Engine 1 Evaluation Report](docs/engine1_evaluation_report.md)
- [Engine 2 Evaluation Report](docs/engine2_evaluation_report.md)
- [Preprocessing Report](docs/preprocessing_report.md) | [Cleaning Log](docs/dataset_cleaning_log.md) | [Development Log](docs/development_log.md)
- Individual dataset audits: `docs/data_quality_reports/`
