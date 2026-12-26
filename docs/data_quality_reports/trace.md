# Data Quality Report: TRACE

- **Role / Candidate Engine:** Engine 2 — RTL Synthesis Performance Prediction
- **Official Source Status:** **AMBIGUOUS / NO VERIFIED STANDALONE RTL-TO-PPA DATASET LOCATED**
- **License:** Not Evaluated (no verified standalone dataset repo located)
- **Audit Mode:** Web search verification
- **Suitability Verdict:** **NOT SUITABLE / UNVERIFIED**

## 1. What Was Found

Web searches for `"TRACE"` combined with RTL synthesis / PPA / Verilog / GitHub / Hugging Face returned **different, non-matching artifacts** rather than a single standalone public RTL-to-PPA CSV/archive dataset:
1. ***TRACE: Learning to Compute on Circuit Graphs*** (OpenReview / arXiv) — a GNN architecture (Functional Selection Layer) for circuit graph computation, not a downloadable standalone Verilog-to-PPA dataset.
2. **`nazeeh111/Trace-RTL-1B`** (Hugging Face) — a sparse Transformer model experiment targeting combinational RTL/Boolean logic synthesis, not a validated synthesis-report dataset.

Other similarly-scoped *non-TRACE* benchmarks appeared in search results (e.g., `hkust-zhiyao/RTL-Timer`, `hkust-zhiyao/MasterRTL`, `hkust-zhiyao/SynCircuitData`), which are documented separately as optional future references rather than conflating them with TRACE.

## 2. Measured Local Audit Metrics

| Metric | Value |
| --- | --- |
| Original downloaded sample count | 0 |
| Valid / Invalid / Duplicate / Corrupted RTL count | Not Evaluated |
| RTL parsing success rate | Not Evaluated |
| Label distribution / RTL-to-report matching rate | Not Evaluated |
| Outlier statistics | Not Evaluated |
| Final training-eligible sample count | **0** |

## 3. Recommendation

Do **not** fabricate a TRACE download URL or assume compatibility. If you meant a specific TRACE paper/repository URL, please share it so it can be audited directly. Otherwise, **CircuitNet 3.0** already provides verified RTL-to-report pairings for `total_power`, `cell_count`, `max_at`, `wns`, `tns`, and cell delays.
