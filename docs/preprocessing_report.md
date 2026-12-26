# Preprocessing & Feature Extraction Report

- **RTL Parser Version:** `src/rtl_parser/parser.py` (Schema `1.0.0`, pure Python, zero EDA binary dependency)
- **Safety Guarantee:** Never executes uploaded RTL as shell commands or arbitrary code. Rejects binary/NUL-byte files and files exceeding safety size limit (`10 MB`).
- **Environment Constraints Observed:** Windows, Python `3.13.14`, **16 GB RAM** (~3.6 GB free during initial audit), **7.66 GB free disk space**, no `iverilog` / `verilator` / `yosys` / `docker` installed.

## 1. Feature Schema (62 Deterministic Features)

- **Structural (28):** `num_modules`, `num_inputs`, `num_outputs`, `num_inouts`, `num_ports`, `num_registers`, `num_wires`, `num_logic_vars`, `num_integers`, `num_parameters`, `num_localparams`, `num_instances`, `num_always_blocks`, `num_always_ff`, `num_always_comb`, `num_always_latch`, `num_initial_blocks`, `num_assign_stmts`, `num_blocking_assigns`, `num_nonblocking_assigns`, `num_case_stmts`, `num_casex_casez_stmts`, `num_if_stmts`, `num_else_stmts`, `num_for_loops`, `num_generate_blocks`, `num_functions`, `num_tasks`.
- **Logical & Bit-Width (19):** `op_arithmetic`, `op_logical`, `op_comparison`, `op_bitwise`, `op_shift`, `op_ternary_mux`, `op_concat`, `has_sequential`, `has_combinational`, `has_clock_edge`, `has_async_reset`, `has_fsm_pattern`, `has_counter_pattern`, `max_declared_width`, `avg_declared_width`, `total_declared_reg_bits`, `total_declared_wire_bits`, `total_declared_port_bits`, `symbolic_width_count`.
- **Complexity (11):** `total_lines`, `code_lines`, `comment_lines`, `blank_lines`, `max_nesting_depth`, `cyclomatic_complexity_approx`, `structural_complexity_score`, `operator_density`, `reg_to_port_ratio`, `assign_to_always_ratio`, `nonblocking_ratio`.
- **Heuristic Suspicious-Pattern Counts (4, NOT confirmed functional bugs):** `pattern_blocking_in_seq`, `pattern_nonblocking_in_comb`, `pattern_case_no_default`, `pattern_width_mismatch_hint`.

*(Exact count is enforced via `FEATURE_COLUMNS` in `src/rtl_parser/parser.py`; note unit tests assert exact schema key match.)*

## 2. Supported vs. Unsupported Constructs

**Supported:** IEEE 1364-2001/2005 Verilog modules (ANSI & non-ANSI ports), basic SystemVerilog keywords (`logic`, `always_ff`, `always_comb`, `always_latch`, `enum`, `typedef`), vector bit-widths (exact for numeric ranges, counted for symbolic), procedural blocks, `if`/`else`/`case`/`casex`/`casez`/`for`/`generate`, continuous/blocking/non-blocking assignments, operators, multi-module files, single-line and multi-line comments.

**Explicitly Flagged as Unsupported (`parse_status="partial_unsupported"`):** Full preprocessor macro expansion (`include/`define/`ifdef), full semantic elaboration/hierarchy parameter evaluation, SV classes/interfaces/modports/assertions/covergroups/packages, DPI-C, UDP primitives, `specify` blocks, simulation, and post-synthesis STA.

## 3. Leakage-Prevention Strategy

- **No preprocessing fitted yet** (waiting for Training Approval Gate). Once approved, scalers/imputers/encoders will be fit **strictly on the `train` split** and persisted alongside trained models for `val`, `test`, and inference.
- **Connected-component group splitting (`assign_group_splits`)** groups rows sharing either `project_id`/`design_family` **or** `normalized_sha256` into the same split (`70% train / 15% val / 15% test` deterministic SHA-256 hash bucketing).
- Measured leakage across splits:
  - VeriBugBench v1.0 (`2,518` validated): **0** project overlap, **0** normalized-hash overlap.
  - CircuitNet 3.0 sample (`38` validated): **0** design overlap, **0** normalized-hash overlap.

## 4. Storage Layout

```text
datasets/
  raw/         # Unmodified original fetched artifacts (never overwritten)
  inspected/   # Remote metadata probes & ZIP central directory inventories
  cleaned/     # Full audited tables with audit_status & audit_reason
  processed/   # Validated, training-eligible subsets with leakage-free split column
  rejected/    # Excluded and Unverified records with explicit reasons
  reports/     # Machine-readable JSON audit reports
```

## 5. Automated Unit Tests

`python -m unittest discover -s tests -v` — **12 / 12 passed** (`test_rtl_parser.py`: 8 tests, `test_data_pipeline.py`: 4 tests).
