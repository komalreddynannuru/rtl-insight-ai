# Data Quality Report: VeriBugBench (v1.0)

- **Role / Candidate Engine:** Engine 1 — RTL Defect Detection
- **Official Source:** `https://github.com/wndif/VeriBugBench` (shallow clone of `main` branch)
- **License:** MIT (`LICENSE`, plus `THIRD_PARTY_NOTICES.md` for upstream CirFix / Native / RTLLM projects)
- **Audit Mode:** Full audit of authoritative `metadata/instances.csv` mutant artifacts + deduplicated paired `*_origin.v` clean baseline files
- **Suitability Verdict:** **CONDITIONALLY SUITABLE** (primary defect-detection candidate for *synthetic mutation* classification & multi-class mutation-operator analysis; NOT a source of real-world commit bugs)

## 1. Actual Measured Counts

| Metric | Measured Value |
| --- | ---: |
| Projects in `metadata/instances.csv` | 45 (`Native`: 905 instances, `RTLLM`: 893, `CirFix`: 810) |
| Rows in `metadata/instances.csv` | 2,608 |
| Mutant artifacts missing at listed path (`len <= 242` chars, not MAX_PATH) | 165 (`verilog_axi-interconnect`: 94, `sha3_f_permutation`: 71) |
| Mutant RTL files audited (`origin="generated_mutation"`, `label=1`) | 2,443 |
| Deduplicated clean baseline files audited (`origin="clean_reference"`, `label=0`) | 92 |
| **Original audited record count** | **2,535** |
| **Validated training-eligible count** | **2,518** (`2,427` synthetic mutants + `91` clean baselines) |
| **Unverified count** | **2** (conflicting label on identical normalized RTL) |
| **Excluded count** | **15** (exact SHA-256 duplicates) |
| Corrupted / unreadable RTL count | 0 |
| Near-duplicate count (beyond exact dupes) | 0 |
| Missing values (`label` / `project_id` / `line_number`) | 0 / 0 / 92 (clean baselines have no fault line) |
| RTL parse status | `ok`: 2,535 (100.00% structural parse success) |
| RTL-to-report matching rate | Not Applicable (defect dataset, no synthesis reports) |
| Real-world commit bugs | **0** (all 2,443 positive samples are generated mutations) |
| Outlier statistics (`code_lines`, Tukey `IQR*3.0`, informational) | 218 flagged; min=12, Q1=33, median=67, Q3=250, max=2,164, upper fence=901 |

## 2. Classification Breakdown

- **Validated (2,518):** `validated_synthetic_mutation`: 2,427; `ok` (clean baseline): 91.
- **Unverified (2):** `conflicting_label_same_normalized_rtl` — specifically `sram_controller_AssignN2B_673_181::origin` (`label=0`) vs `sram_controller_EdgeDelete_1166_0::mutant` (`label=1`, `EdgeDelete`) in `verilog_axi-interconnect`, which normalize to identical RTL after stripping comments and whitespace.
- **Excluded (15):** `exact_duplicate` (SHA-256 match with same label).

## 3. Label & Operator Distribution (`metadata/instances.csv`, 2,608 rows)

19 inverse mutation operators derived from real bug-fix patterns:
`ExprDelete` (285), `NSubInsert` (280), `NSubDelete` (261), `PointerInsert` (239), `ExprInsert` (219), `NSubUpdate` (216), `ExprUpdate` (212), `NSubMove` (212), `PointerUpdate` (136), `EdgeFlip` (126), `PointerDelete` (89), `PartselectDelete` (61), `PartselectUpdate` (60), `AssignN2B` (58), `IOFlip` (52), `EdgeDelete` (45), `EdgeInsert` (42), `PartselectInsert` (8), `AssignB2N` (7).

Line numbers encoded in `instance_id` were parsed as metadata; independent AST-diff verification of every line number against its `*_origin.v` baseline is **Not Evaluated** yet (required before claiming validated line-level localization).

## 4. Leakage-Free Project Split Preview

Using connected components of `(project_id, normalized_sha256)` across the 2,518 validated records:
- **Train:** 2,049 | **Val:** 283 | **Test:** 186
- Unique projects: 45
- Project overlap across splits: **0**
- Normalized-hash overlap across splits: **0**

## 5. Key Limitations & Uncertainties

1. **Severe class imbalance (26.7 : 1):** 2,427 mutated RTL files vs. only 91 clean baseline files. Raw accuracy is misleading; models must prioritize Precision, Recall, F1-score, and PR-AUC, and clearly document synthetic mutation origin.
2. **Synthetic mutations ≠ real-world bugs:** All positive labels come from automated inverse mutation operators (`mantra/`), even though operators were motivated by real bug-fix patterns.
3. **165 missing artifacts:** Present in `metadata/instances.csv` (`verilog_axi-interconnect`, `sha3_f_permutation`) but absent from the checked-out `main` tree.
4. **No simulator verification run locally:** `iverilog`/`verilator` are not installed on this machine; we rely on VeriBugBench's published observability filtering (`previously_validated=true`).
5. **No multi-class grouping decision yet:** Rare operators (`AssignB2N`=7, `PartselectInsert`=8) are too small for standalone test folds unless grouped into higher-level families.
6. **External clean files caution:** Supplementing clean negatives from another corpus (e.g., VeriMM or CircuitNet 3.0) risks source-domain shift and must not be done silently.

*Generated artifact paths:*
- [veribugbench_v1_audit_report.json](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/reports/veribugbench_v1_audit_report.json)
- [veribugbench_v1_validated_training_eligible.csv](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/processed/veribugbench_v1_validated_training_eligible.csv)
- [veribugbench_v1_rejected_or_unverified.csv](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/rejected/veribugbench_v1_rejected_or_unverified.csv)
