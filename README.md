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

- **Engine 1 — RTL Defect Detection (`backend/defect_detection/`):** Trained independently on **6,687 balanced validated designs across 10 audited datasets** (`3,126` clean baselines/fixes vs `3,561` real-world `HWE-bench` commit bugs, curated `VeriDebug`/`CirFix` bugs, and `VeriBugBench` synthetic mutations; `dpo_verilog_buggy` audited & excluded due to 53% syntax failures + `// Bug:` comment leakage). Never claims a prediction is a confirmed functional bug.
  - Binary (`XGBoost`, 5-fold design-grouped CV): **`ROC-AUC = 0.8719`**, **`Macro F1 = 0.7564`**, **`Clean F1 = 0.7700`** (up from `0.5858` / `0.5286` / `0.1133` on VeriBugBench-only).
  - Multi-class 6 fault families (`XGBoost`, 2,796 fault-labeled defects): `acc = 0.4503`, `macro-F1 = 0.2542`, `bal_acc = 0.2669`.
- **Engine 2 — Pre-Synthesis Performance Prediction (`backend/synthesis_prediction/`):** Trained independently on **25,603 strictly pre-synthesis (pre-P&R) Verilog designs** synthesized with open-source **Yosys + Skywater 130nm PDK** (`MetRex` `24,029` + `Pluto` `yosys-sky130` `359` + `1,215` clean modules from `Pluto-train`, `PyraNet-Clean`, `VerilogEval-v2`, `VeriBugBench` origins, `RTLLM`, and `a015kh` genuinely synthesized via `yowasp-yosys` + `sky130_fd_sc_hd`). **Zero post-P&R data.** `dynamic_power` is excluded rather than fabricated.
  - Held-out test `R²(log1p)` / `MdAE` (`XGBoost_log1p`): `area_um2` **`+0.8345`** (`MdAE 89.0 µm²`, `MAPE 119.1%`), `static_power_nw` **`+0.8302`** (`MdAE 34.3 nW`), `cell_count` **`+0.8055`** (`MdAE 10.6 Sky130 cells`), `delay_ns` **`+0.5849`** (`MdAE 0.28 ns`).
- **Advanced Intelligence (`backend/quality_assessment/`, `backend/design_comparison/`, `backend/report_generation/`, `backend/online_training/`):** Transparent rubric quality assessment, rule-based improvement suggestions, review-priority risk analysis, compatibility-guarded multi-design comparison, SQLite history (no raw RTL stored), ReportLab PDF/CSV/JSON exports, and data-quality-gated incremental adaptation on verified uploaded RTL (with 1-click reset to pretrained base models).
- **Dashboard (`app/`):** 9 Streamlit pages — Home, RTL Upload & Validation, Defect Detection, Synthesis Prediction, Design Comparison, RTL Quality Assessment, Dataset Quality Dashboard, Reports & History, and **Train & Improve Models**.

## Key Documentation

- [Architecture, Team Plan & Risk Register](docs/architecture_and_plan.md)
- [Data Validation Summary & Approval Gate](docs/data_validation_summary.md)
- [Engine 1 Evaluation Report](docs/engine1_evaluation_report.md)
- [Engine 2 Evaluation Report](docs/engine2_evaluation_report.md)
- [Preprocessing Report](docs/preprocessing_report.md) | [Cleaning Log](docs/dataset_cleaning_log.md) | [Development Log](docs/development_log.md)
- Individual dataset audits: `docs/data_quality_reports/`
