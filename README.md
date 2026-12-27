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

- **Engine 1 — RTL Defect Detection (`backend/defect_detection/`):** Trained independently on **16,322 balanced validated designs across 12 audited datasets** (`8,565` clean baselines/fixes vs `7,757` `BuggyVerilog` curated bugs, real-world `HWE-bench` commit bugs, `RTL_Augmented_v3` bugs, `VeriDebug`, `CirFix`, and `VeriBugBench` synthetic mutations; `dpo_verilog_buggy` audited & excluded due to 53.1% syntax failures + `// Bug:` comment leakage). Never claims a prediction is a confirmed functional bug.
  - Binary (`HistGradientBoosting`, 5-fold 6,278-group CV): **`ROC-AUC = 0.8188`**, **`Bug Recall = 0.8523`**, **`Macro F1 = 0.7360`** (vs Dummy `0.3442`).
  - Multi-class 6 fault families (`XGBoost`, 3,096 fault-labeled defects): `acc = 0.4406`, `macro-F1 = 0.2636`, `bal_acc = 0.2679`.
- **Engine 2 — Pre-Synthesis Performance Prediction (`backend/synthesis_prediction/`):** Trained independently on **26,968 strictly pre-synthesis (pre-P&R) Verilog designs across 10 audited sources** synthesized with open-source **Yosys + Skywater 130nm PDK** (`MetRex` `24,029` + `Pluto-train` `1,672` + `PyraNet-Clean` `587` + `Pluto` `yosys-sky130` `259` + `BuggyVerilog` fixed `187` + `VerilogEval-v2` `114` + `RTL_PPA_Reviewed` `33` + `RTLLM` `31` + `VeriBugBench` origins `29` + `RTL_Augmented_v3` `27`). **Zero post-P&R data.** `dynamic_power` is excluded rather than fabricated.
  - Held-out test `R²(log1p)` / `MdAE` (`XGBoost_Deep_log1p`): `area_um2` **`+0.8425`** (`MdAE 73.5 µm²`, `MAPE 117.7%`), `static_power_nw` **`+0.8371`** (`MdAE 32.3 nW`), `cell_count` **`+0.8250`** (`MdAE 9.06 Sky130 cells`), `delay_ns` **`+0.6118`** (`MdAE 0.253 ns`).
- **Advanced Intelligence (`backend/quality_assessment/`, `backend/design_comparison/`, `backend/report_generation/`, `backend/online_training/`):** Transparent rubric quality assessment, rule-based improvement suggestions, review-priority risk analysis, compatibility-guarded multi-design comparison, SQLite history (no raw RTL stored), ReportLab PDF/CSV/JSON exports, and data-quality-gated incremental adaptation on verified uploaded RTL (with 1-click reset to pretrained base models).
- **Dashboard (`app/`):** 9 Streamlit pages — Home, RTL Upload & Validation, Defect Detection, Synthesis Prediction, Design Comparison, RTL Quality Assessment, Dataset Quality Dashboard, Reports & History, and **Train & Improve Models**.

## Key Documentation

- [Architecture, Team Plan & Risk Register](docs/architecture_and_plan.md)
- [Data Validation Summary & Approval Gate](docs/data_validation_summary.md)
- [Engine 1 Evaluation Report](docs/engine1_evaluation_report.md)
- [Engine 2 Evaluation Report](docs/engine2_evaluation_report.md)
- [Preprocessing Report](docs/preprocessing_report.md) | [Cleaning Log](docs/dataset_cleaning_log.md) | [Development Log](docs/development_log.md)
- Individual dataset audits: `docs/data_quality_reports/`
