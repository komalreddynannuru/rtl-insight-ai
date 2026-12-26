# RTL Insight AI — Architecture, Team Plan & Risk Register

## 1. Environment & Hardware Profile (Verified)

| Item | Measured Value | Implication |
| --- | --- | --- |
| OS | Windows | Handle path lengths (`core.longpaths`) & PowerShell 5.1 syntax |
| Python | `3.13.14` | Check wheel compatibility before installing optional packages (`xgboost`, `shap`, `torch`) |
| Total RAM | `16,417,332 KB` (~15.7 GiB / 16 GB class) | Lightweight tabular/ensemble models first; stream large files; avoid heavyweight LLMs |
| Free RAM (at initial check) | ~3.6 GB | Keep peak training memory well below 2 GB |
| Free Disk (C:) | **7.66 GB** (down from 8.59 GB after Phase 1 sampling) | Never unzip CircuitNet 3.0's 13.55 GiB archive; use selective HTTP Range extraction |
| Installed Key Packages | `scikit-learn 1.9.1`, `pandas 3.1.1`, `numpy 2.5.3`, `scipy 1.18.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `joblib 1.6.0`, `requests 2.34.2`, `Flask 3.1.3`, `keras 3.15.1` | Core ML & data stack already present |
| Not Installed (Needed Later) | `xgboost`, `shap`, `streamlit`, `plotly`, `pytest`, `reportlab` (PDF), `pyverilog` (optional), `torch` (optional) | Install selectively in the phase that needs each package |
| Installed CLI Tools | `git` only (no `iverilog`, `verilator`, `yosys`, `slang`, `node`, `docker`) | Pure-Python RTL parser required; no local simulation/synthesis runs |

## 2. Modular Architecture (Section 12)

```text
PPA Optimization/ (RTL Insight AI)
├── app/                          # Streamlit UI (Phase 5 & 6) — 8 pages
│   ├── main.py
│   ├── pages/                    # Home, Upload, Defect, Synthesis, Compare, Quality, Dataset Quality, History/Reports
│   ├── components/               # Reusable charts, badges, warning banners, tables
│   └── assets/
├── backend/                      # Independent, testable core modules
│   ├── rtl_parser/               # Upload validation + Verilog/SV structural parser (planned move from src/rtl_parser/)
│   ├── feature_extraction/       # Versioned 62-feature extractor & schema contract
│   ├── data_validation/          # Cleaning, label validation, outlier audit (planned move from src/data_pipeline/)
│   ├── preprocessing/            # Train-only fitted scalers/imputers (separate per engine!)
│   ├── defect_detection/         # Engine 1: training, evaluation, inference (independent)
│   ├── synthesis_prediction/     # Engine 2: training, evaluation, inference (independent)
│   ├── explainability/           # SHAP / permutation feature importance + plain-English descriptions
│   ├── uncertainty/              # Calibration, prediction intervals, OOD Mahalanobis/isolation checks
│   ├── quality_assessment/       # Transparent heuristic vs. ML quality indicators
│   ├── design_comparison/        # Multi-design comparison with compatibility guards
│   └── report_generation/        # ReportLab PDF, CSV, JSON + SQLite analysis history
├── src/                          # Working Phase 1/early-Phase 2 code (12/12 tests passing; preserve until approved migration)
│   ├── rtl_parser/
│   └── data_pipeline/
├── datasets/
│   ├── raw/                      # Unmodified fetched artifacts (VeriBugBench, HWE-bench JSONL, CircuitNet3 40-sample)
│   ├── inspected/                # Remote metadata & ZIP CD inventories
│   ├── cleaned/                  # Full audited tables
│   ├── processed/                # Validated training-eligible splits
│   ├── rejected/                 # Excluded / Unverified records with reasons
│   └── reports/                  # Machine-readable JSON audit reports
├── models/
│   ├── defect_detection/         # Separate model + preprocessor + schema + eval metadata
│   └── synthesis_prediction/     # Separate per-target models + preprocessor + schema + eval metadata
├── experiments/                  # Reproducible run configs, metrics, plots, seeds
├── tests/                        # Unit & integration tests (currently 12/12 unittest passing)
├── docs/                         # Data quality reports, preprocessing, cleaning log, validation summary, dev log
├── requirements.txt
└── README.md
```

### Engine Independence Contract
- **Shared read-only interfaces:** `ParseResult` & `FEATURE_COLUMNS` (schema `1.0.0`) from RTL parsing/feature extraction, plus UI & report infrastructure.
- **Strictly separated per engine:** datasets, labels, train/val/test splits, preprocessing objects, saved model binaries, uncertainty estimators, and evaluation reports.
- **Graceful degradation:** Every Streamlit page checks engine artifact availability independently and displays `"Model Not Available"` when missing—never crashing or fabricating predictions.

## 3. Five-Member Team Division & Module Ownership (Section 15)

| Member | Primary Role | Owned Directories | Interface Contract |
| --- | --- | --- | --- |
| **Member 1** | Dataset Research, Auditing & Preprocessing | `backend/data_validation/`, `backend/preprocessing/`, `datasets/`, `docs/data_quality_reports/` | Outputs `*_validated_training_eligible.csv` with `split`, `audit_status`, and JSON audit report |
| **Member 2** | RTL Parser & Feature Extraction | `backend/rtl_parser/`, `backend/feature_extraction/`, `tests/test_rtl_parser.py` | Exposes `parse_rtl_file()` / `parse_rtl_source()` returning `ParseResult` with versioned `FEATURE_COLUMNS` |
| **Member 3** | Defect Detection ML/DL Engine | `backend/defect_detection/`, `models/defect_detection/`, `experiments/defect_*` | Loads Engine 1 CSV & `FEATURE_COLUMNS`; exposes `predict_defect(features) -> dict` with uncertainty & SHAP hooks |
| **Member 4** | Synthesis Prediction ML/DL Engine | `backend/synthesis_prediction/`, `models/synthesis_prediction/`, `experiments/synth_*` | Loads Engine 2 CSV & `FEATURE_COLUMNS`; exposes `predict_synthesis(features) -> dict` per verified target |
| **Member 5** | Dashboard, Reports & Integration | `app/`, `backend/quality_assessment/`, `backend/design_comparison/`, `backend/report_generation/`, `backend/explainability/`, `backend/uncertainty/` | Consumes engine `predict_*` contracts safely; degrades gracefully when a model file is absent |

## 4. Technical Risk Register

| Risk | Severity | Evidence / Context | Mitigation |
| --- | --- | --- | --- |
| Disk exhaustion (7.66 GB free) | High | CircuitNet 3.0 uncompressed zip is `13.55 GiB` | Selective HTTP Range extraction of `.v` + `power_summary.txt` + `feature.json` only (skip `final_netlist.v` & `.eN` dirs) |
| Synthetic-to-real gap in Engine 1 | High | VeriBugBench v1.0 has `2,427` synthetic mutants and `0` real-world commit bugs | Disclose explicitly; never claim confirmed functional bugs; group operators for meaningful multi-class eval |
| Severe class imbalance (26.7:1) | High | VeriBugBench audited: `2,427` mutant vs. `91` clean | Use class weights, project-grouped CV, Precision/Recall/F1/PR-AUC (never accuracy alone) |
| Missing `area` & units in CircuitNet 3.0 | Medium | PDK / `.lib` excluded; `power_summary.txt` has no unit string | Do NOT fabricate `area`; label all metrics as CircuitNet 3.0 dataset-native units |
| Python 3.13 wheel compatibility | Medium | Python `3.13.14` installed | Test `xgboost`, `shap`, `streamlit`, `reportlab` installs cleanly; fallback to `HistGradientBoosting` / permutation importance if any wheel fails |
| Pure-Python parser vs. full SV | Medium | No `iverilog`/`verilator` installed | Flag unsupported SV constructs explicitly (`parse_status="partial_unsupported"`); never silently pass |
| Data leakage across splits | High | Multi-file projects & near-identical baselines | Connected-component grouping by `(project_id/design_family, normalized_sha256)` — already verified 0 overlap |
| Low free RAM (~3.6 GB available) | Medium | 16 GB laptop running desktop OS | Avoid loading all `feature.json` dicts into memory at once; stream & cache only extracted tabular targets |

## 5. Phased Development Roadmap (Phases 0–7)

| Phase | Scope | Status |
| --- | --- | --- |
| **Phase 0** | Project Inspection, Architecture, Environment Check, Risk Register, Audit Plan | **Completed** (aligned in this document) |
| **Phase 1** | Dataset Research, Sampling, Cleaning, Validation & Audit Reports | **Completed — Awaiting Approval** (see [data_validation_summary.md](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_validation_summary.md)) |
| **Phase 2** | Harden RTL Upload Validation, Parser & Feature Extraction (migrate `src/` → `backend/` if approved) | Early prototype done (`src/rtl_parser/`, 8/8 tests); pending upload-validator & migration |
| **Phase 3** | Defect Detection Engine (baselines: RF, XGB/HGB, SVM, optional MLP + SHAP + calibration/OOD) | **Blocked on Approval Gate** |
| **Phase 4** | Synthesis Prediction Engine (extract larger CircuitNet 3.0 canonical subset + RF/XGB/GBR/MLP + intervals + SHAP) | **Blocked on Approval Gate** |
| **Phase 5** | Streamlit Dashboard (all 8 pages, graceful missing-model states, Plotly/Matplotlib) | Pending Phases 3–4 |
| **Phase 6** | Advanced Features (Quality Assessment, Design Comparison, Uncertainty/OOD, Dataset Quality page, Improvement Assistant, Risk Analysis, SQLite History + PDF/CSV Reports) | Pending Phase 5 |
| **Phase 7** | Full Integration, Pytest Suite, RAM/Perf Optimization, Final Demo & Docs | Pending Phase 6 |
