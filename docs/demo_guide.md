# RTL Insight AI — Final Demonstration Guide

## 1. Launch the Platform

```powershell
python -m streamlit run app/main.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

## 2. Recommended Live Demo Flow (4 Included Sample Files in `examples/`)

1. **Home Dashboard:** Show both independently trained AI engines (`Engine 1: Defect Detection`, `Engine 2: Synthesis Prediction`), audited dataset tables, and scientific disclosures.
2. **Valid Sequential RTL (`examples/counter8.v`):**
   - Upload on **RTL Upload and Validation** → inspect `parse_status="ok"`, module summary, and 62 static features.
   - Check **Defect Detection** → show disclaimer, uncalibrated synthetic-mutation similarity, fault-family bars, SHAP contributions, and OOD check.
   - Check **Synthesis Prediction** → show all 7 verified targets (`mean_cell_delay`, `total_power`, `cell_count`, `max_cell_delay`, `max_at`, `wns`, `tns`), `p10–p90` residual bands, explicit note that **`area` is unavailable**, and SHAP feature explanations.
   - Check **RTL Quality Assessment** → show transparent 100-pt rubric (`90` rule-based + `10` ML OOD), scoring methodology table, and `Low Review Priority`.
3. **Suspicious Coding Style (`examples/style_review.v`):**
   - Re-run upload → verify **Improvement Assistant** flags blocking-in-sequential, non-blocking-in-combinational, missing `default` in `case`, and literal width overflow (`4'd20`) with exact line numbers, original snippets, and non-destructive suggestions.
4. **Syntax Error Separation (`examples/broken_syntax.v`):**
   - Re-run upload → verify parser reports `syntax_error` (mismatched `endmodule` & `begin/end`) and **both engines refuse to classify syntax errors as functional bugs or valid synthesis predictions**.
5. **SystemVerilog Subset (`examples/alu_slice.sv`):**
   - Upload alongside `counter8.v` and `style_review.v` on **RTL Design Comparison** → view compatibility warnings, structural complexity chart, checklist index chart, synthesis estimates, and download the **Comparison PDF & CSV**.
6. **Dataset Quality Dashboard:** Inspect real measured audit reports, record validation breakdowns, outlier diagnostics, leakage-free split checks, and markdown quality reports.
7. **Reports and History:** Download individual **PDF / CSV / JSON** reports, verify raw RTL source is **NOT** stored in SQLite, inspect metadata records, and delete a record.

## 3. Run Automated Tests

```powershell
python -m unittest discover -s tests -v
```
