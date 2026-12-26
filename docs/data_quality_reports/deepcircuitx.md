# Data Quality Report: DeepCircuitX

- **Role / Candidate Engine:** Engine 2 — RTL Synthesis Performance Prediction
- **Official Sources Investigated:**
  - Paper: `https://arxiv.org/abs/2502.18297` (*DeepCircuitX: A Comprehensive Repository-Level Dataset for RTL Code Understanding, Generation, and PPA Analysis*, ICLAD 2025)
  - Documentation: `https://zeju.gitbook.io/lcm-team/deepcircuitx/introduction-of-our-dataset`
  - Umbrella GitHub repo: `https://github.com/cure-lab/LCM-Dataset`
- **License:** Documented in academic literature as open-access research release; exact dataset archive `LICENSE` file **Not Verified** because no direct public archive link was found on GitHub or GitBook during probe.
- **Audit Mode:** Remote GitBook + GitHub repository inspection
- **Suitability Verdict:** **BLOCKED / NOT CURRENTLY USABLE** (no directly downloadable RTL+PPA archive URL verified on `cure-lab/LCM-Dataset`)

## 1. Documented Scale (From Official GitBook)

| Level | Functional Categories | Repositories | RTL Files |
| --- | ---: | ---: | ---: |
| Chip | 17 | 109 | 5,508 |
| IP | 3 | 225 | 12,961 |
| Module | 57 | 2,383 | 38,692 |
| RISC-V | — | 2,078 | 98,450 |

The GitBook documentation describes multi-level GPT-4o annotations, synthesized netlists, and PPA metrics. However:
- `cure-lab/LCM-Dataset` contains **only `README.md`** (no data files or download scripts).
- Its `README.md` links to `https://huggingface.co/datasets/zshi0616/ForgeEDA_AIG/tree/main` (module-level AIGs for the companion *ForgeEDA* dataset) and explicitly notes: **"PM netlists and reports are coming soon."**
- No direct Hugging Face / Zenodo / Google Drive download link for DeepCircuitX PPA tables was exposed in the probed GitBook page HTML (`external_links_found: []`).

## 2. Measured Local Audit Metrics

| Metric | Value |
| --- | --- |
| Original downloaded sample count | 0 (no verified direct download URL) |
| Valid / Invalid / Duplicate / Corrupted RTL count | Not Evaluated |
| RTL parsing success rate | Not Evaluated |
| Label distribution / RTL-to-report matching rate | Not Evaluated |
| Outlier statistics | Not Evaluated |
| Final training-eligible sample count | **0** |

## 3. Recommendation

Do **not** invent a download URL or wait on unavailable archives. Use **CircuitNet 3.0** as the primary verified synthesis-prediction dataset. DeepCircuitX can be revisited later if the authors publish a direct public PPA archive.

*Generated artifact:* [verimm_deepcircuitx_probe.json](file:///C:/Users/komal/Downloads/PPA%20Optimization/datasets/inspected/verimm_deepcircuitx_probe.json)
