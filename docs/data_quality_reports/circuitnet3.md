# Data Quality Report: CircuitNet 3.0

- **Role / Candidate Engine:** Engine 2 — RTL Synthesis Performance Prediction
- **Official Sources:**
  - Dataset: `https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0` (`circuitNetv3.zip`, 1,032,704,519 bytes / 0.96 GiB compressed)
  - Companion code: `https://github.com/sklp-eda-lab/iclr-circuitnet_3.0` (4.8 MB)
- **License:** Apache-2.0 (Hugging Face dataset card)
- **Audit Mode:** Full ZIP Central Directory inspection (47,661 files via HTTP Range, 8.29 MB fetched) **plus** selective extraction and full pipeline audit of a **40-design canonical unmutated sample** (9.26 MB extracted). *Full zip was NOT downloaded/unzipped because uncompressed size is **14,548,026,458 bytes (13.55 GiB)**, exceeding the laptop's 7.66 GB free disk space.*
- **Suitability Verdict:** **SUITABLE (PRIMARY CANDIDATE)** for **Power (`total_power`), Cell Count (`cell_count`), Timing/Arrival/Slack (`max_at`, `wns`, `tns`), and Gate-Level Delay (`max_cell_delay`, `mean_cell_delay`)**. **NOT suitable for physical `area` (µm²)** because no area field or standard-cell `.lib` is released.

## 1. Full Archive Structure Audit (47,661 files, HTTP Range)

| Folder | File Count | Uncompressed Size | Format & Naming Pattern |
| --- | ---: | ---: | --- |
| `circuitNetv3/dataset/RTL/` | 902 | 2.99 MB | `<id>.<module>.<clk>.v` |
| `circuitNetv3/dataset/Netlist/` | 475 | 40.05 MB | `<id>.<module>.<clk>.v.<suffix>` |
| `circuitNetv3/dataset/Final/` | 6,012 (2,004 dirs) | 3.15 GB | `<id>_<module>/{feature.json, final_netlist.v, power_summary.txt}` |
| `circuitNetv3/dataset_augment/RTL/` | 5,097 | 16.33 MB | `<id>.<module>.<clk>.v` (superset of all 902 `dataset/RTL/` files!) |
| `circuitNetv3/dataset_augment/Netlist/` | 10,271 | 735.35 MB | `<id>.<module>[.eN].<clk>.v.<suffix>` |
| `circuitNetv3/dataset_augment/Final/` | 24,903 (8,301 dirs) | 10.60 GB | `<id>_<module>.eN/{feature.json, final_netlist.v, power_summary.txt}` |
| `circuitNetv3/dataset_augment/ast_mutator.py` | 1 | 51 KB | Python mutation utility |
| **TOTAL** | **47,661** | **13.55 GiB** | **57,975 zip entries incl. directories** |

### Exact Canonical RTL-to-Report Pairing Verification

Using canonical key `<id>_<module>` (normalizing `.` in RTL filenames to `_` in `Final/` dir names, while **refusing** to pair `.eN` mutated variants to unmutated RTL):
- `dataset/RTL/` ∩ `dataset/Final/`: **355** designs
- `(dataset/RTL ∪ dataset_augment/RTL)` ∩ `dataset/Final/`: **2,004 / 2,004 (100.00% exact canonical match!)**
- `dataset_augment/Final/` contains **8,301 `.eN` mutated variants**, whose mutated RTL `.eN.v` sources are **NOT** stored separately in `dataset_augment/RTL/`. **Excluded from direct RTL-to-PPA pairing** to prevent silent wrong-label mismatches.
- **Discrepancy vs README:** README states *"8,659 validated open-source RTL designs, 15,863 total design instances"*; the current public `circuitNetv3.zip` contains **5,097** unique canonical RTL files and **2,004** canonical unmutated `Final/` design packages (plus **8,301** `.eN` `Final/` packages).

## 2. Measured Quality Audit (40-Design Representative Sample)

| Metric | Measured Value |
| --- | ---: |
| Original sampled design count | 40 |
| **Validated training-eligible count** | **38** |
| **Unverified count** | **2** (`partial_unsupported` constructs detected by RTL parser) |
| **Excluded count** | **0** |
| Corrupted / unreadable RTL count | 0 |
| Exact duplicate RTL count | 0 |
| RTL-to-report matching rate | **100.00%** (40 / 40) |
| RTL parse status | `ok`: 38, `partial_unsupported`: 2 (100.00% parseable) |
| `feature.json` parsed (≤ 1 MB safety cap in sampler) | 22 parsed / 18 skipped (> 1 MB) |
| `power_summary.txt` parsed | 40 / 40 (0 missing, 0 non-positive) |
| `area` field found in `feature.json` | **False** (not available in release) |
| `AT` / `slack` endpoint fields found in `feature.json` | **True** (on sequential endpoint cells) |

### Verified Target Summary Statistics (Sample)

| Target | Valid N | Missing | Non-Positive | Min | Q1 | Median | Q3 | Max | IQR*3.0 Outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_power` | 40 | 0 | 0 | 1.444 | 3.169 | 5.708 | 14.890 | 129.113 | 6 |
| `cell_count` | 22 | 18 (skipped >1 MB) | 0 | 156 | 260 | 340 | 470 | 675 | 0 |
| `max_at` (endpoint Arrival Time) | 22 | 18 (skipped >1 MB) | 0 | 0.522 | 0.707 | 1.026 | 1.369 | 3.549 | 1 |
| `wns` (`min(slack)`) | 22 | 18 (skipped >1 MB) | 22 (valid negative slack) | -3.138 | -0.963 | -0.617 | -0.406 | -0.167 | 1 |
| `tns` (`sum(slack < 0)`) | 22 | 18 (skipped >1 MB) | 22 (valid negative slack) | -49.551 | -15.659 | -10.594 | -5.117 | -0.568 | 2 |
| `max_cell_delay` | 22 | 18 (skipped >1 MB) | 0 | 0.1208 | 0.1635 | 0.1725 | 0.1830 | 0.2041 | 0 |
| `mean_cell_delay` | 22 | 18 (skipped >1 MB) | 0 | 0.0346 | 0.0489 | 0.0513 | 0.0546 | 0.0602 | 0 |

### Leakage-Free Split Preview (38 Validated Sample Designs)
- **Train:** 27 | **Val:** 7 | **Test:** 4 | Group overlap: **0** | Normalized-hash overlap: **0**

## 3. Critical Limitations & Storage Strategy

1. **Units & PDK omitted:** `power_summary.txt` literally prints `Total Power: 4.07281382` with **no unit string**, and `feature.json` omits units, clock period, and PDK technology node (commercial PDK / `.lib` files are intentionally excluded). Predictions MUST be labeled *CircuitNet 3.0 dataset-native units — not equivalent to post-synthesis signoff for arbitrary PDKs*.
2. **No `area` label:** Cannot train an area predictor on CircuitNet 3.0 without external data.
3. **Heavy-tail `total_power`:** Ranges from `1.44` to `129.11` in just 40 samples; `log1p` target transformation should be evaluated during modeling.
4. **Disk-safe scaling strategy:** We do NOT need the 10.6 GB `dataset_augment/Final/` or `final_netlist.v` files. Using our HTTP Range extractor, we can selectively extract **all 2,004 canonical RTL + `power_summary.txt` + `feature.json` (skipping `final_netlist.v`)** in a fraction of the space and memory! (Recommend extracting a 300–2,004 subset *after* approval.)

*Generated artifacts:*
- [circuitnet3_canonical_match.json](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/inspected/circuitnet3_canonical_match.json)
- [circuitnet3_sample_audit_report.json](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/reports/circuitnet3_sample_audit_report.json)
- [circuitnet3_sample_validated_training_eligible.csv](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/processed/circuitnet3_sample_validated_training_eligible.csv)
