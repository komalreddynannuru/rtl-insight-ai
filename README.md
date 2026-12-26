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
- **Engine 2 — Pre-Synthesis Performance Prediction (`backend/synthesis_prediction/`):** Trained independently on **`24,029` validated pre-layout Verilog modules from MetRex** (Yosys + Skywater 130nm PDK, BSD-3-Clause; `16,801 / 3,648 / 3,580` leakage-free splits). `dynamic_power` is unavailable in MetRex and excluded rather than fabricated.
  - Held-out test `R²(log1p)` / `MdAE` (`XGBoost_log1p`): `area_um2` **`+0.8335`** (`MdAE 90.0 µm²`), `static_power_nw` **`+0.8302`** (`MdAE 34.3 nW`), `cell_count` **`+0.8146`** (`MdAE 11.2 Sky130 cells`), `delay_ns` **`+0.5878`** (`MdAE 0.28 ns`).
- **Advanced Intelligence (`backend/quality_assessment/`, `backend/design_comparison/`, `backend/report_generation/`, `backend/online_training/`):** Transparent rubric quality assessment, rule-based improvement suggestions, review-priority risk analysis, compatibility-guarded multi-design comparison, SQLite history (no raw RTL stored), ReportLab PDF/CSV/JSON exports, and data-quality-gated incremental adaptation on verified uploaded RTL (with 1-click reset to pretrained base models).
- **Dashboard (`app/`):** 9 Streamlit pages — Home, RTL Upload & Validation, Defect Detection, Synthesis Prediction, Design Comparison, RTL Quality Assessment, Dataset Quality Dashboard, Reports & History, and **Train & Improve Models**.

## Key Documentation

- [Architecture, Team Plan & Risk Register](docs/architecture_and_plan.md)
- [Data Validation Summary & Approval Gate](docs/data_validation_summary.md)
- [Engine 1 Evaluation Report](docs/engine1_evaluation_report.md)
- [Engine 2 Evaluation Report](docs/engine2_evaluation_report.md)
- [Preprocessing Report](docs/preprocessing_report.md) | [Cleaning Log](docs/dataset_cleaning_log.md) | [Development Log](docs/development_log.md)
- Individual dataset audits: `docs/data_quality_reports/`
