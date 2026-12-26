# Data Quality Audit Report — `matthewdelorenzo/dpo_verilog_buggy`

- **Source URL:** `https://huggingface.co/datasets/matthewdelorenzo/dpo_verilog_buggy`
- **License:** MIT
- **Audit Scope:** Full inspection of `modified_verilog_codes.json` (`2,774` records)

## Audit Findings

| Metric | Measured Value |
| --- | ---: |
| Original records | `2,774` |
| Parse `ok` | `931` (`33.56%`) |
| Parse `partial_unsupported` | `370` (`13.34%`) |
| Parse `syntax_error` | `1,472` (`53.06%`) |
| Parse `empty_or_unreadable` | `1` (`0.04%`) |
| Records embedding explicit `// Bug:` / `// Introduced bug:` comments | **`2,253` (`81.22%`)** |

## Audit Decision: **Excluded from Training**

1. **53.1% syntax failure rate:** Over half of the dataset consists of intentionally broken syntax (e.g., omitted `endmodule`), which cannot be mixed into functional-defect classification (`Do not classify every syntax error as a functional bug`).
2. **Comment-line artifact leakage:** `2,253 / 2,774` (`81.2%`) rows contain explanatory comments such as `// Introduced bug: ...` or `// Bug: ...`. Because `comment_lines` is part of the 62-feature schema, training on these records causes models to exploit comment counts rather than RTL circuit logic.
