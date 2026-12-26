# Data Validation Summary & Training Approval Gate

> **Status: STOP AT TRAINING APPROVAL GATE (Section 5, Step 9).**
> No ML models have been trained yet. All figures below are **actually measured** from local audits or explicitly marked `Not Evaluated` / documented from official metadata.

## 1. Candidate Dataset Comparison Matrix

| Engine | Dataset | License | Local Audit Scope | Original Count | Validated | Unverified | Excluded | Parse Rate | RTL-to-Report Match | Suitability |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Defect Detection** | [VeriBugBench v1.0](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_quality_reports/veribugbench.md) | MIT (+ upstream) | Authoritative `instances.csv` + unique `*_origin.v` | 2,535 | **2,518** | 2 | 15 | 100.00% | N/A | **Conditionally Suitable** (synthetic mutations only; 26.7:1 imbalance) |
| **Defect Detection** | [HWE-bench v1.1](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_quality_reports/hwe_bench.md) | Apache-2.0 | Full JSONL metadata | 417 | 0 (no standalone RTL) | 417 | 0 | Not Evaluated | N/A | Not Directly Suitable (requires 6 huge repos + Docker) |
| **Defect Detection** | [VeriMM](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_quality_reports/verimm.md) | Apache-2.0 / CC-BY 4.0 | Remote README/API | Not downloaded (57,304 doc.) | 0 | 0 | 0 | Not Evaluated | N/A | Not Suitable (code-gen only; no defect labels) |
| **Synthesis Pred.** | [CircuitNet 3.0](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_quality_reports/circuitnet3.md) | Apache-2.0 | Full ZIP CD + 1,999 canonical fetched | **1,780** (of 1,999) | 141 | 78 | 99.17% | **100.00%** | **Post-P&R Only** (Power, Post-P&R Cell Count, AT, WNS, TNS, Cell Delay; no Area) |
| **Synthesis Pred. (Pre-Synth)** | [MetRex](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_quality_reports/metrex.md) | BSD-3-Clause | Full 25,868-row JSONL audit | **24,029** | 1,075 | 764 | **99.93%** | **100.00%** | **Highly Suitable (Pre-Synthesis)** — Yosys + Sky130 `cell_count`, `area_um2`, `delay_ns`, `static_power_nw` |
| **Synthesis Pred.** | [DeepCircuitX](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_quality_reports/deepcircuitx.md) | Unverified archive | Remote GitBook/GitHub | 0 | 0 | 0 | 0 | Not Evaluated | Not Evaluated | Blocked (no direct public PPA download URL found) |
| **Synthesis Pred.** | [TRACE](file:///C:/Users/komal/Downloads/PPA%20Optimization/docs/data_quality_reports/trace.md) | Not Evaluated | Web verification | 0 | 0 | 0 | 0 | Not Evaluated | Not Evaluated | Unverified / Not Suitable (ambiguous name) |

## 2. Verified Usable Training Targets

### Engine 1: RTL Defect Detection (VeriBugBench v1.0)
- **Available now:** `2,427` validated synthetic fault mutants (`origin="generated_mutation"`) + `91` validated clean baselines (`origin="clean_reference"`) across **45 projects**.
- **Supported targets (with honest disclosure):**
  1. **Multi-class mutation-operator classification** (grouping rare operators like `AssignB2N`=7 and `PartselectInsert`=8 into higher-level fault families, e.g., `Expression`, `Statement/Branch`, `Pointer/Index`, `Edge/Sensitivity`, `Partselect`, `Assign/IO`).
  2. **Binary mutant-vs-clean classification** — *must* use class weighting, project-grouped splits, and PR-AUC/F1/Recall metrics (NOT accuracy), and clearly label predictions as *"similarity to synthetic mutation patterns — not confirmed functional bugs"*.
- **Not supported yet:** Real-world commit bug detection (0 real-world bugs) and line-level defect localization (requires AST-diff verification against `*_origin.v` first).

### Engine 2: RTL Synthesis Performance Prediction (CircuitNet 3.0)
- **Verified available targets in `circuitNetv3.zip` (`2,004` canonical unmutated RTL-to-Final pairs available via selective HTTP Range extraction without unzipping 13.55 GiB!):**
  - `total_power` (from `power_summary.txt`) — **Supported** (0 missing in sample; heavy-tail; dataset-native units).
  - `cell_count` (from `len(feature.json)`) — **Supported** (22/40 parsed under 1 MB cap in tiny sample; full extraction should stream/parse larger `feature.json`).
  - `max_at` (endpoint Arrival Time from `feature.json`) — **Supported** (critical path arrival proxy).
  - `wns` & `tns` (from endpoint `slack` in `feature.json`) — **Supported** (negative values are valid violating slack).
  - `max_cell_delay` & `mean_cell_delay` — **Supported** (single-cell arc delays).
- **NOT supported:** Physical silicon **`area` (µm²)** — no area field or `.lib` cell library is present in CircuitNet 3.0.

## 3. Recommended Next Development Step (Upon Approval)

1. **Selectively extract more CircuitNet 3.0 canonical pairs** (e.g., 500–2,004 designs: `.v` + `power_summary.txt` + `feature.json`, **skipping `final_netlist.v`** so disk usage stays tiny under our 7.66 GB free disk space!).
2. **Train Engine 1 & Engine 2 independently** (separate datasets, pipelines, models, evaluation reports, SHAP explainability, uncertainty estimation) using traditional ML baselines first (`RandomForest`, `HistGradientBoosting` / `XGBoost`, `SVM`, `MLP`), compared on consistent leakage-free group splits.
3. **Confirm exact target framing** for Engine 1 (binary mutant-vs-clean + grouped fault-family multi-class?) and share the **rest of Section 9+** of your master prompt (which cut off at *"Create a transparent RTL quality assessment"*).
4. **Build the modular software product & interactive dashboard** (e.g., lightweight Streamlit/Flask web app + downloadable Markdown/JSON/CSV reports + analysis history + test suite).
