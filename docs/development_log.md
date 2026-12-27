# RTL Insight AI — Development Log

## 2026-12-26 — Phase 0 (Inspection & Planning) & Phase 1 (Dataset Audit)

- Inspected workspace (`c:\Users\komal\Downloads\PPA Optimization`, initially empty), Python `3.13.14`, RAM (16 GB total / ~3.6 GB free), free disk (`8.59 GB` initial, `7.66 GB` post-audit), installed packages, and CLI tools (only `git` present; no `iverilog`/`verilator`/`yosys`/`docker`).
- Researched and probed all 6 candidate datasets via official GitHub/Hugging Face APIs and documentation:
  - **Defect Detection:** VeriBugBench v1.0 (shallow-cloned ~51 MB + audited authoritative `metadata/instances.csv`), HWE-bench v1.1 (downloaded 14.73 MB JSONL metadata), VeriMM (remote README/API inspection only; 735 MB repo not cloned).
  - **Synthesis Prediction:** CircuitNet 3.0 (HTTP Range ZIP Central Directory probe of all 47,661 files + selective 40-design extraction, 9.26 MB), DeepCircuitX (remote GitBook/`cure-lab/LCM-Dataset` probe), TRACE (web verification).
- Built initial safe pure-Python Verilog/SystemVerilog parser & 62-feature extractor (`src/rtl_parser/parser.py`, schema `1.0.0`) and reproducible data-quality pipeline (`src/data_pipeline/pipeline.py`).
- Fixed 2 regex bugs in `src/rtl_parser/parser.py` caught by unit tests (`has_counter_pattern` sized literal `8'd1`, whitespace-normalized hash).
- Caught and resolved 2 real dataset issues during auditing:
  1. CircuitNet 3.0 filename convention (`<id>.<mod>.<clk>.v` ↔ `<id>_<mod>`), yielding `2,004 / 2,004` exact canonical pairs while excluding `8,301` `.eN` mutated dirs lacking mutated RTL files. Confirmed `total_power`, `cell_count`, `max_at`, `wns`, `tns`, `max_cell_delay`, `mean_cell_delay` exist, while `area` and explicit unit strings are absent.
  2. VeriBugBench naive `buggy_versions/` scan caught 265 exact duplicates and 13 conflicting labels; switched to authoritative `metadata/instances.csv` (`2,608` rows → `2,518` validated, `2` unverified conflicting hash pair, `15` exact duplicates, `165` missing mutant paths with `len <= 242`).
- Received Sections 9–18 of the master prompt (originally truncated at Section 9). Created Phase 0 directory skeleton (`app/`, `backend/`, `models/`, `experiments/`), `docs/architecture_and_plan.md`, `docs/development_log.md`, `requirements.txt`, and `README.md` without overwriting working `src/` code, without training models, and without building the dashboard.
- Verified `12 / 12` unit tests pass (`python -m unittest discover -s tests -v`).
- **Status:** Stopped at Phase 0 / Phase 1 Approval Gate awaiting user approval to proceed.

## 2026-12-26 — Phase 2 (Upload Validation, Parser Hardening & Backend Migration)

- Built `backend/rtl_parser/upload_validator.py` (strict `.v`/`.sv` allowlist, 5 MB cap, empty/whitespace/NUL-byte checks, UTF-8/Latin-1 decoding, filename path-traversal sanitization).
- Migrated and enhanced parser into `backend/rtl_parser/parser.py` (added per-module `module_summaries`, source-line `snippet` & `source="rule_based_heuristic"` on suspicious findings, fixed ANSI port qualifier double-counting like `(input wire` / `output reg`).
- Created single-source-of-truth `backend/feature_extraction/` (`schema.py` with 62 feature descriptions + `extractor.py` with `validate_feature_vector()` and `extract_features_batch()`). Fixed circular import between `rtl_parser` and `feature_extraction`.
- Migrated data cleaning/validation pipeline into `backend/data_validation/pipeline.py` and added thin compatibility shims in `src/`.
- Added leakage-safe train-only `backend/preprocessing/preprocessor.py` (`TabularPreprocessor`).
- Expanded unit tests to **28 tests** across 4 test modules (`test_upload_validator.py`, `test_rtl_parser.py`, `test_data_pipeline.py`, `test_preprocessing.py`).
- Benchmarked on real RTL files: CircuitNet 3.0 sample (40 files: `0.46s`, `11.51 ms/file`, `0.37 MB` peak RAM) and VeriBugBench (200 files: `0.77s`, `3.86 ms/file`, `0.06 MB` peak RAM), `0` invalid feature vectors.
- **Status:** Stopped at end of Phase 2 awaiting user approval for Phase 3 (Defect Detection Engine) & Phase 4 (Synthesis Prediction Engine).

## 2026-12-26 — Phase 3 (Engine 1: RTL Defect Detection)

- Installed `shap 0.54.1` and `xgboost 3.5.0` (binary wheels; free disk now `7.48 GB`). Note: initial standalone `xgboost` import hit Windows Application Control `WinError 4551`, then loaded successfully during `train.py` and unit tests — documented as environment quirk with `HistGradientBoosting`/`RandomForest` fallback.
- Built reusable `backend/explainability/` (SHAP `TreeExplainer` + fallback) and `backend/uncertainty/` (`FeatureOODDetector` + tree-ensemble quantiles).
- Built independent Engine 1 (`backend/defect_detection/`: `config.py`, `train.py`, `predictor.py`).
- Rebuilt VeriBugBench v1.0 with Phase 2 parser (`2,518` validated, `45` projects) and trained both tasks with 5-fold `StratifiedGroupKFold` CV (`random_seed=42`):
  - Binary (`clean` vs `synthetic_mutant`, 26.7:1 imbalance): Best = `HistGradientBoosting` (`bal_acc=0.5539`, `macro-F1=0.5286`, `ROC-AUC=0.5858`; Dummy baseline `acc=0.9639`, `macro-F1=0.4908`, `clean F1=0.0000`).
  - Multi-class (6 fault families, 2,427 mutants): Best = `XGBoost` (`acc=0.4211`, `bal_acc=0.2727`, `macro-F1=0.2420`).
- Generated evaluation charts, comparison CSVs, saved models/preprocessors/OOD detectors, and [engine1_evaluation_report.md](engine1_evaluation_report.md).
- Tests: **33 / 33 passed** (`python -m unittest discover -s tests -v`).
- **Status:** Stopped at end of Phase 3 awaiting approval for **Phase 4 (Engine 2: Synthesis Performance Prediction)**.

## 2026-12-26 — Phase 4 (Engine 2: Synthesis Performance Prediction)

- Built disk-safe HTTP Range selective fetcher (`backend/synthesis_prediction/fetch_dataset.py`) pulling `600/600` canonical unmutated CircuitNet 3.0 pairs in `95.9s` (`err=0`, only `2.23 MB` on disk; `final_netlist.v` & `.eN` mutated dirs skipped; `feature.json` parsed in memory & discarded).
- Built independent Engine 2 (`config.py`, `train.py`, `predictor.py`) supporting ONLY verified targets (`total_power`, `cell_count`, `max_at`, `wns`, `tns`, `max_cell_delay`, `mean_cell_delay`; `area` explicitly excluded).
- Audited `600` designs: `542` Validated, `46` Unverified, `12` Excluded (`7` exact dupes, `5` syntax errors), `0` missing target values, `100%` RTL-to-report match.
- Trained per-target regressors with 5-fold `GroupKFold` CV (`random_seed=42`, train-only preprocessing):
  - `mean_cell_delay` (`XGBoost`): `R²=+0.4088`, `MAPE=10.6%`
  - `total_power` (`XGBoost_log1p`): `R²=+0.3595`, `MAPE=72.2%`
  - `cell_count` (`HistGradientBoosting`): `R²=+0.3231`, `MAPE=153.8%`
  - `max_cell_delay` (`XGBoost`): `R²=+0.2911`, `MAPE=19.2%`
  - `max_at` (`XGBoost_log1p`): `R²=+0.2250`, `MAPE=52.5%`
  - `wns` (`XGBoost`): `R²=+0.1796` (MAPE N/A)
  - `tns` (`GradientBoosting`): `R²=+0.0871` (MAPE N/A)
- Saved [engine2_evaluation_report.md](engine2_evaluation_report.md), models, residual intervals, OOD detector, CSV tables, and 15 plots.
- Tests: **37 / 37 passed** (`python -m unittest discover -s tests -v`).
- **Status:** Stopped at end of Phase 4 awaiting approval for **Phase 5 (Streamlit Dashboard)** & **Phase 6 (Advanced Features & Reports)**.

## 2026-12-26 — Phase 5 (8-Page Streamlit Dashboard) & Phase 6 (Advanced Intelligence Features)

- Installed `streamlit 1.69.0`, `plotly 7.3.0`, and `reportlab 5.2.0` (binary wheels; free disk `7.17 GB`).
- Built Phase 6 backend modules:
  - `backend/quality_assessment/` — transparent 100-pt rubric (90 rule-based + 10 ML OOD), rule-based Improvement Assistant (never overwrites RTL), interpretable Review-Priority Risk Analysis.
  - `backend/design_comparison/` — multi-design comparator with explicit model/dataset/parse compatibility warnings.
  - `backend/report_generation/` — SQLite `AnalysisHistoryStore` (zero raw RTL source stored; supports delete/clear), ReportLab PDF (individual & comparison), CSV, and JSON exporters.
- Built 8-page Streamlit dashboard (`app/main.py`, `app/components/{state,ui}.py`, `app/pages/1–7_*.py`) with graceful missing-model states, interactive Plotly charts, SHAP/fallback bars, OOD banners, and downloadable reports.
- Fixed Windows SQLite `ResourceWarning`/lock in `AnalysisHistoryStore` using `contextlib.closing()`.
- Migrated all pages from deprecated `use_container_width=True` to `width="stretch"`.
- **Status:** Stopped after Phase 5/6 verification awaiting final approval for Phase 7 polish/demo sign-off.

## 2026-12-26 — Phase 7 (Final Integration, Full Canonical Scale-Up & Verification)

- Replaced deprecated `SVC(probability=True)` with `CalibratedClassifierCV(SVC(...), ensemble=False)` in `backend/defect_detection/train.py`.
- Added 4 realistic demo RTL examples in `examples/` (`counter8.v`, `style_review.v`, `broken_syntax.v`, `alu_slice.sv`) and `docs/demo_guide.md`.
- Scaled CircuitNet 3.0 canonical unmutated extraction to **`1,999 / 2,004` (`99.75%`)** (`err=5`, `7.13 MB` RTL disk usage; skipped `final_netlist.v` & `.eN` mutated dirs).
- Retrained Engine 2 on **`1,780` validated canonical designs** (`141` unverified, `78` excluded): RMSE & MAE improved across all 7/7 targets; `total_power` R²=`+0.5787`, `max_cell_delay` R²=`+0.5780`, `cell_count` R²=`+0.5444`, `mean_cell_delay` R²=`+0.5382` (MAPE `8.9%`).
- Updated `docs/engine2_evaluation_report.md` and `README.md`.
- Switched Engine 2 selection criterion on strictly positive heavy-tail targets (`total_power`, `cell_count`, `max_at`) to prefer `log1p`-transformed models + scale-aware relative `p10–p90` intervals (`predictor.py`), cutting `total_power` MAPE `101.4% → 56.9%` (`R²=+0.5425`) and `cell_count` MAPE `95.6% → 49.9%` (`R²=+0.5117`) while preventing negative extrapolation to `0.0`.

## 2026-12-27 — Engine 2 Pre-Synthesis Upgrade (MetRex / Skywater 130nm)

- **Root Cause Fixed:** CircuitNet 3.0's public `cell_count` and `total_power` come from post-P&R netlists, inflating small-RTL predictions (`counter8.v` predicted `~165` cells instead of pre-synthesis complexity).
- **New Pre-Synthesis Dataset Audit (`scale-lab/MetRex`, BSD-3-Clause):** Stream-audited all `25,868` rows (`backend/data_validation/audit_metrex.py`, `189.1s`) → **`24,029` Validated** (`train=16,801`, `val=3,648`, `test=3,580`, `0` overlap), `1,075` Unverified, `764` Excluded (`748` near-dupes + `16` syntax errors), `0` missing/non-positive targets, `99.93%` parse success rate. Saved `datasets/reports/metrex_audit_report.json` and `docs/data_quality_reports/metrex.md`.
- **Engine 2 Retraining (`2.0.0-metrex-presynth`):** Retrained on Yosys + Sky130 pre-synthesis metrics (`cell_count`, `area_um2`, `delay_ns`, `static_power_nw`; `dynamic_power` explicitly marked unsupported). Removed stale CircuitNet 3.0 `.joblib` artifacts. Test results (`XGBoost_log1p`):
  - `cell_count`: `Test R²(log1p)=+0.8146`, `RMSLE=0.9718`, `MdAE=11.21` cells
  - `area_um2`: `Test R²(log1p)=+0.8335`, `RMSLE=0.9901`, `MdAE=90.02` µm²
  - `delay_ns`: `Test R²(log1p)=+0.5878`, `RMSLE=0.5486`, `MdAE=0.2766` ns
  - `static_power_nw`: `Test R²(log1p)=+0.8302`, `RMSLE=0.9963`, `MdAE=34.29` nW
- **Runtime & UI Alignment:** Updated `cli.py`, `backend/design_comparison/comparator.py`, `backend/quality_assessment/assessor.py`, `app/main.py`, `app/pages/3_Synthesis_Prediction.py`, `tests/test_synthesis_prediction.py`, `docs/engine2_evaluation_report.md`, and `README.md`.
- Verified `examples/counter8.v` (`25.06` Sky130 cells / `238.66 µm²` / `0.835 ns` / `105.99 nW`), `42 / 42` unit tests, and 8/8 Streamlit `AppTest` pages (empty + populated).

## 2026-12-27 — In-App Data-Quality-Gated Incremental Model Training

- Built `backend/online_training/` (`ContributedDatasetStore` + `incremental_trainer.py`) enabling users to train Engine 1 and Engine 2 incrementally from verified uploaded `.v`/`.sv` designs (single-file or bulk `.v`/`.sv` + CSV batch) without fabricating pseudo-labels on unlabelled files.
- Enforced strict quality gates on every contributed record: syntax-broken files (`syntax_error` / `empty_or_unreadable`), duplicates (`normalized_sha256`), non-positive Engine 2 metrics, and held-out split collisions are automatically quarantined (`Excluded`); zero raw RTL source is persisted in SQLite (`datasets/contributed/contributed_samples.sqlite`).
- Generated compact train-split-only replay anchors (`models/*/replay_anchor.joblib`, `27 KB` Engine 2 / `23.5 KB` Engine 1) and automatic `backup_base/` snapshots so fast XGBoost warm-start and balanced gradient-boosted adaptation run smoothly in `< 3s` both locally and on Streamlit Cloud, alongside 1-click Reset to Base Pretrained Models.
- Added upload-page training feedback (`app/pages/1_RTL_Upload_and_Validation.py`), dedicated page `app/pages/8_Train_and_Improve_Models.py`, and automatic Streamlit engine cache reload (`reload_engines_and_refresh_active()`).
- Added unit tests in `tests/test_online_training.py`; verified `45 / 45` tests and `9 / 9` Streamlit `AppTest` pages cleanly.

## 2026-12-27 — Multi-Dataset Expansion (Both Engines, Strictly Pre-Synthesis for Engine 2)

- **Engine 1 Multi-Dataset Pool (`6,687` validated rows across 10 sources, `2,342` unique design groups):**
  - Combined `VeriBugBench v1.0` (`2,518`) + `HWE-bench v1.1` real-world GitHub bug/fix RTL commits fetched & patched cleanly via GitHub Raw (`1,376`: `706` bugs + `670` fixes) + `CatIIIIIIII/VeriDebug` (`719`: `369` bugs + `350` fixes) + `CirFix_Repair` (`101`, deduped) + verified clean RTL baselines (`Pluto_Train_Clean` `1,000`, `PyraNet_Clean` sample `500`, `Pluto_Clean` `232`, `VerilogEval_v2` `155`, `RTLLM` `45`, `a015kh/rtl-ppa` `41`).
  - Audited and **excluded** `matthewdelorenzo/dpo_verilog_buggy` (`2,774` rows) due to `53.1%` syntax failures and `81.2%` explicit `// Bug:` comment leakage.
  - 5-fold design-grouped CV (`XGBoost`): **`ROC-AUC = 0.8719`**, **`Macro F1 = 0.7564`**, **`Clean F1 = 0.7700`**.
- **Engine 2 Multi-Dataset Pre-Synthesis Pool (`25,603` validated Yosys + Skywater 130nm rows; 0 post-P&R data):**
  - Installed pure-Python `yowasp-yosys` (`0.72.0`) and official Skywater 130nm Liberty (`sky130_fd_sc_hd__tt_025C_1v80.lib`), calibrated against `MetRex` & `Pluto` (`area_um2` matched to 4 decimals).
  - Synthesized `1,574` additional validated pre-layout designs (`Pluto_train` `704`, `Pluto yosys-sky130` `359`, `PyraNet-Clean` `251`, `VerilogEval-v2` `127`, `VeriBugBench` clean origins `53`, `RTLLM` `42`, `a015kh/rtl-ppa` `38`) strictly excluding `209` MetRex `val`/`test` hash collisions (`0` split overlap).
  - `XGBoost_log1p` held-out test results: `area_um2` `R²(log1p)=+0.8345` (`MdAE=89.04 µm²`), `cell_count` `R²(log1p)=+0.8055` (`MdAE=10.59` cells), `delay_ns` `R²(log1p)=+0.5849` (`MdAE=0.2833 ns`), `static_power_nw` `R²(log1p)=+0.8302` (`MdAE=34.29 nW`).
  - Rebuilt train-only replay anchors (`replay_anchor.joblib`) from expanded datasets and documented per-source audits under `docs/data_quality_reports/`.

## 2026-12-27 (Evening) — Sidebar Redesign & Second Dataset Scale-Up (`16,322` Engine 1 / `26,968` Engine 2)

- **Engaging Sidebar Redesign:** Configured `showSidebarNavigation = false` in `.streamlit/config.toml` and replaced the default menu in `app/components/state.py` & `ui.py` with a custom gradient sidebar strictly focused on **AI Models** & **Results** windows plus a live Active Design KPI card (`Quality Index` & `Sky130 Cells`).
- **Engine 1 Scaled to `16,322` Designs across 12 Audited Sources (`6,278` design groups):** Streamed `WANGNingroci/BuggyVerilog` (`5,813` validated clean/bug pairs) and fetched `architect-ubc-capstone/rtl-augmented-v3` (`506` clean golden + 15-category bug patches), alongside `PyraNet-Clean` (`2,500`) and `Pluto-train` (`2,316`). 5-fold group CV (`HistGradientBoosting`): `ROC-AUC=0.8188`, `Bug Recall=0.8523`, `Macro F1=0.7360`; Multi-class fault-family `Macro F1=0.2636` (`XGBoost`).
- **Engine 2 Scaled to `26,968` Strictly Pre-Synthesis Sky130 Designs (`0` Post-P&R Data) + `XGBoost_Deep_log1p`:** Added RAM-array/loop filters, persistent synthesis cache (`engine2_synth_cache.jsonl`), and Windows `taskkill /F /T` guards to synthesize `2,939` additional pre-layout Yosys+Sky130 modules (`Pluto-train` `1,672`, `PyraNet` `587`, `Pluto` `259`, `BuggyVerilog` `187`, `VerilogEval` `114`, `a015kh` `33`, `RTLLM` `31`, `VeriBugBench` `29`, `RTL_Augmented_v3` `27`). Every target improved on held-out test (`XGBoost_Deep_log1p`): `cell_count` `R²(log1p)=+0.8250` (`MdAE=9.06`), `area_um2` `R²(log1p)=+0.8425` (`MdAE=73.49 µm²`), `delay_ns` `R²(log1p)=+0.6118` (`MdAE=0.2528 ns`), `static_power_nw` `R²(log1p)=+0.8371` (`MdAE=32.32 nW`).
