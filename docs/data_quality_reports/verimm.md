# Data Quality Report: VeriMM

- **Role / Candidate Engine:** Engine 1 — RTL Defect Detection
- **Official Source:** `https://github.com/WAVE-AT-IDEA/VeriMM-Dataset` (repo size ~735.4 MB via GitHub API)
- **License (from README):** Apache-2.0 (source code); CC-BY 4.0 (dataset content: Verilog designs, testbenches, visual diagrams). *Note: GitHub API reports `license: None` because no standalone `LICENSE` file metadata was detected.*
- **Audit Mode:** Remote README + GitHub API directory metadata inspection only (NOT cloned, to conserve the laptop's 7.66 GB free disk space)
- **Suitability Verdict:** **NOT SUITABLE as a primary defect-detection training dataset** (it is a *code-generation & verification* corpus containing verified passing Verilog designs, with **no defect/bug labels**)

## 1. Documented vs. Locally Evaluated Metrics

| Metric | Value | Source |
| --- | ---: | --- |
| Documented total annotated samples | 57,304 (33,846 sequential, 23,458 combinational) | Official README |
| Annotation JSONL chunks | 200 files (`chunk_1.jsonl` – `chunk_200.jsonl`) | Verified via GitHub API |
| Single-module hierarchy depth | 57,145 / 57,304 (99.72%) | Official README |
| Original downloaded sample count | 0 (not downloaded) | Local audit |
| Valid / Invalid / Duplicate / Corrupted RTL count | Not Evaluated | Local audit |
| RTL parsing success rate | Not Evaluated | Local audit |
| Defect label distribution | **None** — verified designs for code generation | Official README |
| RTL-to-report matching rate | Not Applicable | — |
| Outlier statistics | Not Evaluated | Local audit |
| Final training-eligible defect count | **0** | — |

## 2. Format & Contents

Per-sample directory layout documented in README: `code.v`, `testbench.v`, `spec.txt`, `schematic.png` (45,351), `waveform.png` (18,224), `fsm.png` (2,140), plus `pipeline_scripts/data_preprocessing/` (`deduplicate.py`, `syntax_check.py`, `tag_circuit_type.py`).

## 3. Limitations & Possible Future Role

1. **No bug/defect labels:** Every sample is filtered for generation quality; cannot supply positive (`defective`) labels.
2. **Do NOT blindly use as clean negatives with VeriBugBench:** Combining single-module VeriMM designs with VeriBugBench mutated OpenCores/RTLLM/CirFix designs introduces strong **source-domain shift** where a classifier may detect coding style rather than functional defects.
3. **Storage footprint:** 735 MB repo clone would consume ~10% of remaining free disk space (7.66 GB).
4. **Possible future use:** Optional clean-reference sanity benchmark or unseen generalization test set (only after explicit small-chunk download and audit).

*Generated artifact:* [verimm_deepcircuitx_probe.json](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/inspected/verimm_deepcircuitx_probe.json)
