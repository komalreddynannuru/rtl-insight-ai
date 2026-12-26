"""Safe, pure-Python Verilog/SystemVerilog structural parser and feature extractor.

Design principles:
- NEVER executes uploaded RTL as shell commands or arbitrary code.
- Works offline without commercial EDA tools or external simulator binaries.
- Explicitly distinguishes syntax errors, unsupported constructs, and heuristic
  suspicious coding patterns (which are NOT confirmed functional bugs).
- Handles multi-module files, malformed/truncated files, and non-UTF-8 encodings.
- Produces a deterministic, versioned feature vector shared by training & inference.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE_SCHEMA_VERSION = "1.0.0"

SUPPORTED_SUBSET = [
    "IEEE 1364-2001/2005 Verilog module/endmodule declarations (ANSI & non-ANSI ports)",
    "Basic SystemVerilog keywords: logic, always_ff, always_comb, always_latch, enum, typedef (structural counts)",
    "Port and net/variable declarations: input, output, inout, wire, reg, logic, integer, parameter, localparam",
    "Vector bit-width ranges such as [7:0], [WIDTH-1:0] (numeric ranges computed exactly; symbolic noted)",
    "Procedural blocks: always @(...), always_ff, always_comb, always_latch, initial",
    "Control flow: if / else / else if, case / casex / casez / endcase, for, generate / endgenerate, begin / end",
    "Continuous assignments (assign) and blocking (=) / non-blocking (<=) procedural assignments",
    "Arithmetic, logical, comparison, bitwise, shift, ternary mux (?:), and concatenation operators",
    "Module instantiations (heuristic structural detection excluding Verilog keywords)",
    "Single-line (//) and multi-line (/* ... */) comments with accurate line accounting",
]

UNSUPPORTED_CONSTRUCTS = [
    "Full preprocessor macro expansion (`define with arguments, `include resolution, `ifdef branch pruning)",
    "Full semantic/type elaboration, parameter expression evaluation across module hierarchies",
    "SystemVerilog classes, interfaces, modports, assertions (SVA/property/sequence), constraints, covergroups",
    "DPI-C imports, UDP primitives, specify/endspecify timing blocks, AMS (Verilog-AMS) extensions",
    "Cycle-accurate simulation, equivalence checking, or formal functional verification",
    "Post-synthesis gate-level timing/slack/power measurement (requires PDK + synthesis/STA)",
]

# Keywords that cannot be module instantiation names
_VERILOG_KEYWORDS = {
    "module", "endmodule", "input", "output", "inout", "wire", "reg", "logic",
    "integer", "real", "time", "genvar", "parameter", "localparam", "assign",
    "always", "always_ff", "always_comb", "always_latch", "initial", "begin",
    "end", "if", "else", "case", "casex", "casez", "endcase", "default",
    "for", "while", "repeat", "forever", "function", "endfunction", "task",
    "endtask", "generate", "endgenerate", "posedge", "negedge", "or", "and",
    "nand", "nor", "xor", "xnor", "not", "buf", "bufif0", "bufif1", "notif0",
    "notif1", "return", "typedef", "enum", "struct", "union", "package",
    "endpackage", "interface", "endinterface", "class", "endclass", "property",
    "sequence", "assert", "assume", "cover", "disable", "fork", "join",
    "signed", "unsigned", "local", "static", "automatic", "const", "var",
    "deassign", "force", "release", "supply0", "supply1", "tri", "tri0", "tri1",
    "defparam", "primitive", "endprimitive", "table", "endtable", "specify",
    "endspecify", "celldefine", "endcelldefine", "timescale", "include",
    "define", "ifdef", "ifndef", "elsif", "endif", "else", "undef",
}

_UNSUPPORTED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("sv_class", re.compile(r"\bclass\s+[A-Za-z_]\w*")),
    ("sv_interface", re.compile(r"\binterface\s+[A-Za-z_]\w*")),
    ("sv_modport", re.compile(r"\bmodport\b")),
    ("sv_assertion", re.compile(r"\b(?:property|sequence|assert\s+property|covergroup)\b")),
    ("sv_dpi", re.compile(r'\bimport\s+"DPI')),
    ("specify_block", re.compile(r"\bspecify\b")),
    ("udp_primitive", re.compile(r"\bprimitive\b")),
    ("preprocessor_include", re.compile(r"^\s*`include\b", re.MULTILINE)),
    ("preprocessor_define", re.compile(r"^\s*`define\b", re.MULTILINE)),
    ("preprocessor_ifdef", re.compile(r"^\s*`(?:ifdef|ifndef)\b", re.MULTILINE)),
    ("sv_package", re.compile(r"\bpackage\s+[A-Za-z_]\w*")),
]

FEATURE_COLUMNS: list[str] = [
    # Structural
    "num_modules",
    "num_inputs",
    "num_outputs",
    "num_inouts",
    "num_ports",
    "num_registers",
    "num_wires",
    "num_logic_vars",
    "num_integers",
    "num_parameters",
    "num_localparams",
    "num_instances",
    "num_always_blocks",
    "num_always_ff",
    "num_always_comb",
    "num_always_latch",
    "num_initial_blocks",
    "num_assign_stmts",
    "num_blocking_assigns",
    "num_nonblocking_assigns",
    "num_case_stmts",
    "num_casex_casez_stmts",
    "num_if_stmts",
    "num_else_stmts",
    "num_for_loops",
    "num_generate_blocks",
    "num_functions",
    "num_tasks",
    # Logical & width
    "op_arithmetic",
    "op_logical",
    "op_comparison",
    "op_bitwise",
    "op_shift",
    "op_ternary_mux",
    "op_concat",
    "has_sequential",
    "has_combinational",
    "has_clock_edge",
    "has_async_reset",
    "has_fsm_pattern",
    "has_counter_pattern",
    "max_declared_width",
    "avg_declared_width",
    "total_declared_reg_bits",
    "total_declared_wire_bits",
    "total_declared_port_bits",
    "symbolic_width_count",
    # Complexity
    "total_lines",
    "code_lines",
    "comment_lines",
    "blank_lines",
    "max_nesting_depth",
    "cyclomatic_complexity_approx",
    "structural_complexity_score",
    "operator_density",
    "reg_to_port_ratio",
    "assign_to_always_ratio",
    "nonblocking_ratio",
    # Heuristic suspicious patterns (NOT confirmed functional bugs)
    "pattern_blocking_in_seq",
    "pattern_nonblocking_in_comb",
    "pattern_case_no_default",
    "pattern_width_mismatch_hint",
]


@dataclass
class ParseResult:
    """Structured result from parsing one RTL source file or snippet."""

    source_name: str
    parse_status: str  # "ok" | "partial_unsupported" | "syntax_error" | "empty_or_unreadable"
    syntax_errors: list[str] = field(default_factory=list)
    unsupported_constructs: list[str] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    features: dict[str, float | int] = field(default_factory=dict)
    suspicious_patterns: list[dict[str, Any]] = field(default_factory=list)
    sha256: str = ""
    normalized_sha256: str = ""
    encoding_used: str = "utf-8"
    file_size_bytes: int = 0
    schema_version: str = FEATURE_SCHEMA_VERSION

    @property
    def parsed_ok(self) -> bool:
        return self.parse_status in ("ok", "partial_unsupported")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "parse_status": self.parse_status,
            "parsed_ok": self.parsed_ok,
            "syntax_errors": self.syntax_errors,
            "unsupported_constructs": self.unsupported_constructs,
            "modules": self.modules,
            "features": self.features,
            "suspicious_patterns": self.suspicious_patterns,
            "sha256": self.sha256,
            "normalized_sha256": self.normalized_sha256,
            "encoding_used": self.encoding_used,
            "file_size_bytes": self.file_size_bytes,
            "schema_version": self.schema_version,
        }


def _strip_comments_and_strings(source: str) -> tuple[str, int, int, int, int]:
    """Strip Verilog comments & string literals while preserving line numbers.

    Returns: (cleaned_code, total_lines, code_lines, comment_lines, blank_lines)
    """
    lines = source.splitlines()
    total_lines = len(lines)
    blank_lines = sum(1 for ln in lines if not ln.strip())

    # Replace block comments, line comments, and string literals preserving newlines
    token_re = re.compile(r'(/\*[\s\S]*?\*/)|(//[^\n]*)|("(?:\\.|[^"\\])*")')
    comment_line_indices: set[int] = set()
    cleaned_chars: list[str] = []
    pos = 0
    line_no = 0
    for m in token_re.finditer(source):
        between = source[pos : m.start()]
        cleaned_chars.append(between)
        line_no += between.count("\n")
        tok = m.group(0)
        if m.group(1) is not None or m.group(2) is not None:
            span_lines = tok.count("\n")
            for k in range(span_lines + 1):
                comment_line_indices.add(line_no + k)
            cleaned_chars.append("\n" * span_lines + " ")
            line_no += span_lines
        else:
            # String literal replaced with placeholder preserving newlines
            span_lines = tok.count("\n")
            cleaned_chars.append('""' + "\n" * span_lines)
            line_no += span_lines
        pos = m.end()
    cleaned_chars.append(source[pos:])
    cleaned = "".join(cleaned_chars)

    # Count comment-only or comment-containing lines and code lines
    code_lines = 0
    for ln in cleaned.splitlines():
        if ln.strip():
            code_lines += 1
    comment_lines = len(comment_line_indices)
    return cleaned, total_lines, code_lines, comment_lines, blank_lines


def _check_unclosed_block_comment(source: str) -> bool:
    """Detect unclosed /* block comment outside strings and // comments."""
    i = 0
    n = len(source)
    while i < n:
        c = source[i]
        if c == '"':
            i += 1
            while i < n and source[i] != '"':
                if source[i] == "\\":
                    i += 1
                i += 1
            i += 1
        elif c == "/" and i + 1 < n and source[i + 1] == "/":
            nl = source.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
        elif c == "/" and i + 1 < n and source[i + 1] == "*":
            end = source.find("*/", i + 2)
            if end == -1:
                return True
            i = end + 2
        else:
            i += 1
    return False


def _extract_bit_widths(decl_text: str) -> tuple[list[int], int]:
    """Compute numeric widths from [msb:lsb] slices; count symbolic widths."""
    widths: list[int] = []
    symbolic = 0
    for m in re.finditer(r"\[\s*([^:\]]+)\s*:\s*([^\]]+)\s*\]", decl_text):
        hi_s, lo_s = m.group(1).strip(), m.group(2).strip()
        if re.fullmatch(r"-?\d+", hi_s) and re.fullmatch(r"-?\d+", lo_s):
            hi, lo = int(hi_s), int(lo_s)
            widths.append(abs(hi - lo) + 1)
        else:
            symbolic += 1
    return widths, symbolic


def _count_declared_signals(cleaned: str, keyword: str) -> tuple[int, int, int, list[int]]:
    """Count signal identifiers, total bits, symbolic width count, and widths list."""
    pattern = re.compile(
        rf"\b{keyword}\b"
        r"(?:\s+(?:wire|reg|logic|signed|unsigned|integer))*"
        r"(?:\s*(\[\s*[^:\]]+\s*:\s*[^\]]+\s*\]))?"
        r"\s+([^;)\n]+)",
    )
    count = 0
    total_bits = 0
    symbolic_cnt = 0
    all_widths: list[int] = []
    for m in pattern.finditer(cleaned):
        range_part = m.group(1) or ""
        tail = m.group(2)
        # Strip trailing comments / inline assignments
        if range_part:
            w_list, sym = _extract_bit_widths(range_part)
            width = w_list[0] if w_list else 1
            if sym:
                symbolic_cnt += sym
        else:
            width = 1

        # Split comma-separated names, stop at module-header next direction keyword
        raw_items = tail.split(",")
        valid_names = 0
        for item in raw_items:
            item_clean = item.split("=")[0].strip()
            # Stop if this is an ANSI port list and the next token starts a new direction
            first_tok = item_clean.split()[0] if item_clean else ""
            if first_tok in ("input", "output", "inout", "parameter", "localparam"):
                break
            # Ignore array dimensions when counting identifier name
            ident_match = re.match(r"^(?:[A-Za-z_]\w*)$", first_tok)
            if ident_match and first_tok not in _VERILOG_KEYWORDS:
                valid_names += 1
        if valid_names == 0:
            continue
        count += valid_names
        total_bits += valid_names * width
        all_widths.extend([width] * valid_names)
    return count, total_bits, symbolic_cnt, all_widths


def _extract_always_blocks(cleaned: str) -> list[dict[str, Any]]:
    """Extract procedural always/always_ff/always_comb/always_latch blocks and headers."""
    blocks: list[dict[str, Any]] = []
    kw_re = re.compile(r"\b(always_ff|always_comb|always_latch|always)\b")
    for m in kw_re.finditer(cleaned):
        kind = m.group(1)
        start = m.start()
        line_no = cleaned.count("\n", 0, start) + 1
        # Grab header up to begin or semicolon or newline+statement
        after = cleaned[m.end() :]
        sens = ""
        body_start = m.end()
        sens_m = re.match(r"\s*@\s*\(([^)]*)\)", after)
        if sens_m:
            sens = sens_m.group(1).strip()
            body_start = m.end() + sens_m.end()
        elif re.match(r"\s*@\s*\*", after):
            sens = "*"
            body_start = m.end() + re.match(r"\s*@\s*\*", after).end()

        # Find body slice (either begin...end balanced or up to next ';')
        rest = cleaned[body_start:]
        ws_m = re.match(r"\s*", rest)
        off = ws_m.end() if ws_m else 0
        if rest[off : off + 5] == "begin" and (
            off + 5 >= len(rest) or not rest[off + 5].isalnum() and rest[off + 5] != "_"
        ):
            depth = 0
            body_end = len(rest)
            for btok in re.finditer(r"\b(begin|end)\b", rest[off:]):
                if btok.group(1) == "begin":
                    depth += 1
                else:
                    depth -= 1
                    if depth == 0:
                        body_end = off + btok.end()
                        break
            body = rest[off:body_end]
        else:
            semi = rest.find(";", off)
            body = rest[off : semi + 1] if semi != -1 else rest[off : off + 200]

        is_seq = kind == "always_ff" or bool(re.search(r"\b(?:posedge|negedge)\b", sens))
        is_comb = kind in ("always_comb", "always_latch") or (
            kind == "always" and not is_seq and bool(sens)
        )
        blocks.append(
            {
                "kind": kind,
                "line": line_no,
                "sensitivity": sens,
                "is_sequential": is_seq,
                "is_combinational": is_comb,
                "body": body,
            }
        )
    return blocks


def _compute_nesting_depth(cleaned: str) -> int:
    """Approximate maximum control-flow / begin-end nesting depth."""
    depth = 0
    max_depth = 0
    for tok in re.finditer(r"\b(begin|end|case|casex|casez|endcase|generate|endgenerate)\b", cleaned):
        w = tok.group(1)
        if w in ("begin", "case", "casex", "casez", "generate"):
            depth += 1
            if depth > max_depth:
                max_depth = depth
        else:
            depth = max(0, depth - 1)
    return max_depth


def _check_syntax(cleaned: str, source_raw: str) -> tuple[list[str], list[str]]:
    """Perform structural syntax sanity checks. Returns (syntax_errors, modules)."""
    errors: list[str] = []

    if _check_unclosed_block_comment(source_raw):
        errors.append("Unclosed block comment '/*'")

    # Check balanced parentheses
    paren_balance = 0
    for ch in cleaned:
        if ch == "(":
            paren_balance += 1
        elif ch == ")":
            paren_balance -= 1
            if paren_balance < 0:
                errors.append("Unmatched closing parenthesis ')'")
                break
    if paren_balance > 0:
        errors.append(f"Unclosed parenthesis '(' (balance={paren_balance})")

    # Module / endmodule balance
    modules = re.findall(r"\bmodule\s+([A-Za-z_]\w*)", cleaned)
    # Exclude 'module' inside preprocessor-like lines not relevant here
    endmodules = re.findall(r"\bendmodule\b", cleaned)
    if len(modules) == 0:
        errors.append("No 'module' declaration found")
    if len(modules) != len(endmodules):
        errors.append(
            f"Mismatched module/endmodule count (module={len(modules)}, endmodule={len(endmodules)})"
        )

    # begin / end balance
    n_begin = len(re.findall(r"\bbegin\b", cleaned))
    n_end = len(re.findall(r"\bend\b", cleaned))
    if n_begin != n_end:
        errors.append(f"Mismatched begin/end count (begin={n_begin}, end={n_end})")

    # case / endcase balance
    n_case = len(re.findall(r"\b(?:case|casex|casez)\b", cleaned))
    n_endcase = len(re.findall(r"\bendcase\b", cleaned))
    if n_case != n_endcase:
        errors.append(f"Mismatched case/endcase count (case={n_case}, endcase={n_endcase})")

    # generate / endgenerate balance
    n_gen = len(re.findall(r"\bgenerate\b", cleaned))
    n_endgen = len(re.findall(r"\bendgenerate\b", cleaned))
    if n_gen != n_endgen:
        errors.append(
            f"Mismatched generate/endgenerate count (generate={n_gen}, endgenerate={n_endgen})"
        )

    # function / endfunction balance
    n_func = len(re.findall(r"\bfunction\b", cleaned))
    n_endfunc = len(re.findall(r"\bendfunction\b", cleaned))
    if n_func != n_endfunc:
        errors.append(
            f"Mismatched function/endfunction count (function={n_func}, endfunction={n_endfunc})"
        )

    # task / endtask balance
    n_task = len(re.findall(r"\btask\b", cleaned))
    n_endtask = len(re.findall(r"\bendtask\b", cleaned))
    if n_task != n_endtask:
        errors.append(f"Mismatched task/endtask count (task={n_task}, endtask={n_endtask})")

    return errors, modules


def _detect_instantiations(cleaned: str, declared_modules: set[str]) -> int:
    """Heuristically count module instantiations (type [#(...)] inst_name (...);)."""
    # Exclude declarations/headers by matching statements starting after ; begin end )
    inst_re = re.compile(
        r"(?:^|[;\n])\s*([A-Za-z_]\w*)\s*(?:#\s*\([^;]*?\)\s*)?([A-Za-z_]\w*)\s*\(",
        re.MULTILINE,
    )
    count = 0
    for m in inst_re.finditer(cleaned):
        mod_type, inst_name = m.group(1), m.group(2)
        if mod_type in _VERILOG_KEYWORDS or inst_name in _VERILOG_KEYWORDS:
            continue
        if mod_type in ("end", "else"):
            continue
        count += 1
    return count


def _count_procedural_assigns(body: str) -> tuple[int, int]:
    """Count (blocking, nonblocking) assignments in a procedural body."""
    # Remove comparison operators so <= isn't confused in if(a <= b)
    # Remove conditions inside if(...) / while(...) / for(...) / case(...) approximately
    # First count non-blocking assignments at statement LHS: ident [...] <=
    nb_re = re.compile(r"(?m)(?:^|[;\n]|\bbegin\b|\bthen\b|\belse\b|:\s*)\s*[A-Za-z_]\w*(?:\s*\[[^\]]*\])?(?:\s*\.\w+)*\s*<=")
    nb_count = len(nb_re.findall(body))
    # Count blocking assignments at statement LHS: ident [...] = (not ==, !=, <=, >=)
    blk_re = re.compile(r"(?m)(?:^|[;\n]|\bbegin\b|\bthen\b|\belse\b|:\s*)\s*[A-Za-z_]\w*(?:\s*\[[^\]]*\])?(?:\s*\.\w+)*\s*=(?!=)")
    blk_count = len(blk_re.findall(body))
    return blk_count, nb_count


def _detect_suspicious_patterns(
    cleaned: str, always_blocks: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Detect heuristic suspicious RTL coding patterns.

    NOTE: These are static pattern hints ONLY — never confirmed functional bugs.
    """
    findings: list[dict[str, Any]] = []
    counts = {
        "pattern_blocking_in_seq": 0,
        "pattern_nonblocking_in_comb": 0,
        "pattern_case_no_default": 0,
        "pattern_width_mismatch_hint": 0,
    }

    for blk in always_blocks:
        b_cnt, nb_cnt = _count_procedural_assigns(blk["body"])
        if blk["is_sequential"] and b_cnt > 0:
            counts["pattern_blocking_in_seq"] += b_cnt
            findings.append(
                {
                    "pattern": "blocking_assign_in_sequential_block",
                    "line": blk["line"],
                    "severity": "review",
                    "count": b_cnt,
                    "message": (
                        f"Sequential block ({blk['kind']} at line {blk['line']}) contains "
                        f"{b_cnt} heuristic blocking assignment(s) '='. Review for intended race/ordering semantics."
                    ),
                }
            )
        if blk["is_combinational"] and nb_cnt > 0:
            counts["pattern_nonblocking_in_comb"] += nb_cnt
            findings.append(
                {
                    "pattern": "nonblocking_assign_in_combinational_block",
                    "line": blk["line"],
                    "severity": "review",
                    "count": nb_cnt,
                    "message": (
                        f"Combinational block ({blk['kind']} at line {blk['line']}) contains "
                        f"{nb_cnt} heuristic non-blocking assignment(s) '<='. Review for simulation/synthesis mismatch risk."
                    ),
                }
            )

    # Check case blocks missing default
    for cm in re.finditer(r"\b(case|casex|casez)\b", cleaned):
        line_no = cleaned.count("\n", 0, cm.start()) + 1
        end_m = re.search(r"\bendcase\b", cleaned[cm.end() :])
        if end_m:
            case_body = cleaned[cm.end() : cm.end() + end_m.start()]
            if not re.search(r"\bdefault\b", case_body):
                counts["pattern_case_no_default"] += 1
                findings.append(
                    {
                        "pattern": "case_without_default",
                        "line": line_no,
                        "severity": "info",
                        "count": 1,
                        "message": (
                            f"'{cm.group(1)}' statement near line {line_no} has no 'default' branch. "
                            "May be intentional for full-case logic; otherwise can infer latches in combinational blocks."
                        ),
                    }
                )

    # Simple literal width-mismatch hint: e.g. 4'd16 (value exceeds 4-bit unsigned max)
    for lm in re.finditer(r"\b(\d+)'([bdhBDH])([0-9a-fA-F_]+)\b", cleaned):
        try:
            bit_w = int(lm.group(1))
            base = {"b": 2, "d": 10, "h": 16}[lm.group(2).lower()]
            val_str = lm.group(3).replace("_", "")
            val = int(val_str, base)
            if 0 < bit_w <= 64 and val >= (1 << bit_w):
                counts["pattern_width_mismatch_hint"] += 1
                line_no = cleaned.count("\n", 0, lm.start()) + 1
                findings.append(
                    {
                        "pattern": "literal_width_overflow_hint",
                        "line": line_no,
                        "severity": "review",
                        "count": 1,
                        "message": (
                            f"Literal {lm.group(0)} near line {line_no} exceeds {bit_w}-bit unsigned range "
                            "and may be silently truncated."
                        ),
                    }
                )
        except ValueError:
            pass

    return findings, counts


def _normalized_code_hash(cleaned: str) -> str:
    """Compute whitespace/comment-normalized hash for near-duplicate RTL detection."""
    norm = re.sub(r"\s+", "", cleaned).lower()
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()


def parse_rtl_source(source: str, source_name: str = "<string>", file_size_bytes: int | None = None) -> ParseResult:
    """Parse Verilog/SystemVerilog source text and extract structured features."""
    raw_bytes = source.encode("utf-8", errors="replace")
    fsize = file_size_bytes if file_size_bytes is not None else len(raw_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    if not source or not source.strip():
        return ParseResult(
            source_name=source_name,
            parse_status="empty_or_unreadable",
            syntax_errors=["File is empty or contains only whitespace"],
            features={col: 0 for col in FEATURE_COLUMNS},
            sha256=sha256,
            file_size_bytes=fsize,
        )

    # Detect binary garbage / null bytes
    if "\x00" in source:
        return ParseResult(
            source_name=source_name,
            parse_status="empty_or_unreadable",
            syntax_errors=["Source contains NUL bytes (likely binary or corrupted file)"],
            features={col: 0 for col in FEATURE_COLUMNS},
            sha256=sha256,
            file_size_bytes=fsize,
        )

    cleaned, total_lines, code_lines, comment_lines, blank_lines = _strip_comments_and_strings(source)
    norm_hash = _normalized_code_hash(cleaned)

    # Unsupported construct scan
    unsupported = [name for name, pat in _UNSUPPORTED_PATTERNS if pat.search(source)]

    # Syntax sanity checks
    syntax_errors, modules = _check_syntax(cleaned, source)

    # Signal & port declarations
    n_in, bits_in, sym_in, w_in = _count_declared_signals(cleaned, "input")
    n_out, bits_out, sym_out, w_out = _count_declared_signals(cleaned, "output")
    n_inout, bits_inout, sym_inout, w_inout = _count_declared_signals(cleaned, "inout")
    n_reg, bits_reg, sym_reg, w_reg = _count_declared_signals(cleaned, "reg")
    n_wire, bits_wire, sym_wire, w_wire = _count_declared_signals(cleaned, "wire")
    n_logic, bits_logic, sym_logic, w_logic = _count_declared_signals(cleaned, "logic")
    n_int = len(re.findall(r"\binteger\b", cleaned))
    n_param = len(re.findall(r"\bparameter\b", cleaned))
    n_localparam = len(re.findall(r"\blocalparam\b", cleaned))
    all_widths = w_in + w_out + w_inout + w_reg + w_wire + w_logic
    symbolic_width_count = sym_in + sym_out + sym_inout + sym_reg + sym_wire + sym_logic

    # Procedural blocks & statements
    always_blocks = _extract_always_blocks(cleaned)
    n_always = len(always_blocks)
    n_always_ff = sum(1 for b in always_blocks if b["kind"] == "always_ff")
    n_always_comb = sum(1 for b in always_blocks if b["kind"] == "always_comb")
    n_always_latch = sum(1 for b in always_blocks if b["kind"] == "always_latch")
    n_initial = len(re.findall(r"\binitial\b", cleaned))
    n_assign = len(re.findall(r"\bassign\b", cleaned))
    n_case = len(re.findall(r"\bcase\b", cleaned))
    n_casexz = len(re.findall(r"\b(?:casex|casez)\b", cleaned))
    n_if = len(re.findall(r"\bif\b", cleaned))
    n_else = len(re.findall(r"\belse\b", cleaned))
    n_for = len(re.findall(r"\bfor\b", cleaned))
    n_gen = len(re.findall(r"\bgenerate\b", cleaned))
    n_func = len(re.findall(r"\bfunction\b", cleaned))
    n_task = len(re.findall(r"\btask\b", cleaned))
    n_inst = _detect_instantiations(cleaned, set(modules))

    total_blk = 0
    total_nb = 0
    for b in always_blocks:
        bc, nbc = _count_procedural_assigns(b["body"])
        total_blk += bc
        total_nb += nbc

    # Operators (computed on cleaned code with comments/strings stripped)
    op_arith = len(re.findall(r"(?<![+\-])\+(?![+])|(?<![+\-])-(?![->])|\*|/|%", cleaned))
    op_logical = len(re.findall(r"&&|\|\||!(?!=)", cleaned))
    op_comparison = len(re.findall(r"===|!==|==|!=|>=|(?<!<)<=(?!\s*[\w{])|(?<![<>])>(?![>=])|(?<![<>])<(?![<=])", cleaned))
    op_bitwise = len(re.findall(r"(?<!&)&(?!&)|(?<!\|)\|(?!\|)|\^~|~\^|\^|~", cleaned))
    op_shift = len(re.findall(r">>>|<<<|>>|<<", cleaned))
    op_ternary = len(re.findall(r"\?", cleaned))
    op_concat = len(re.findall(r"\{[^}]*,[^}]*\}", cleaned))

    has_seq = int(any(b["is_sequential"] for b in always_blocks))
    has_comb = int(n_assign > 0 or any(b["is_combinational"] for b in always_blocks))
    has_clk = int(bool(re.search(r"\b(?:posedge|negedge)\s+[A-Za-z_]\w*", cleaned)))
    has_async_rst = int(
        bool(re.search(r"\b(?:posedge|negedge)\s+(?:\w*(?:rst|reset)\w*)", cleaned, re.IGNORECASE))
    )
    has_fsm = int(
        (n_case + n_casexz) > 0
        and has_seq == 1
        and bool(re.search(r"\b(?:state|next_state|cur_state|fsm)\b", cleaned, re.IGNORECASE))
    )
    has_counter = int(
        has_seq == 1
        and bool(
            re.search(
                r"\b[A-Za-z_]*(?:cnt|count|counter|ptr)\w*\s*<=\s*[^;]*[+-]\s*(?:\d+'[bdhBDH])?1\b",
                cleaned,
                re.IGNORECASE,
            )
        )
    )

    max_nest = _compute_nesting_depth(cleaned)
    cyc_approx = 1 + n_if + n_case + n_casexz + n_for + op_ternary
    total_ops = op_arith + op_logical + op_comparison + op_bitwise + op_shift + op_ternary
    struct_complexity = (
        1.5 * (n_always + n_assign)
        + 2.0 * (n_case + n_casexz)
        + 1.0 * n_if
        + 1.2 * n_inst
        + 0.3 * total_ops
        + 1.5 * max_nest
    )

    n_ports = n_in + n_out + n_inout
    total_proc_assigns = total_blk + total_nb
    findings, pat_counts = _detect_suspicious_patterns(cleaned, always_blocks)

    features: dict[str, float | int] = {
        "num_modules": len(modules),
        "num_inputs": n_in,
        "num_outputs": n_out,
        "num_inouts": n_inout,
        "num_ports": n_ports,
        "num_registers": n_reg,
        "num_wires": n_wire,
        "num_logic_vars": n_logic,
        "num_integers": n_int,
        "num_parameters": n_param,
        "num_localparams": n_localparam,
        "num_instances": n_inst,
        "num_always_blocks": n_always,
        "num_always_ff": n_always_ff,
        "num_always_comb": n_always_comb,
        "num_always_latch": n_always_latch,
        "num_initial_blocks": n_initial,
        "num_assign_stmts": n_assign,
        "num_blocking_assigns": total_blk,
        "num_nonblocking_assigns": total_nb,
        "num_case_stmts": n_case,
        "num_casex_casez_stmts": n_casexz,
        "num_if_stmts": n_if,
        "num_else_stmts": n_else,
        "num_for_loops": n_for,
        "num_generate_blocks": n_gen,
        "num_functions": n_func,
        "num_tasks": n_task,
        "op_arithmetic": op_arith,
        "op_logical": op_logical,
        "op_comparison": op_comparison,
        "op_bitwise": op_bitwise,
        "op_shift": op_shift,
        "op_ternary_mux": op_ternary,
        "op_concat": op_concat,
        "has_sequential": has_seq,
        "has_combinational": has_comb,
        "has_clock_edge": has_clk,
        "has_async_reset": has_async_rst,
        "has_fsm_pattern": has_fsm,
        "has_counter_pattern": has_counter,
        "max_declared_width": max(all_widths) if all_widths else 0,
        "avg_declared_width": round(sum(all_widths) / len(all_widths), 4) if all_widths else 0.0,
        "total_declared_reg_bits": bits_reg + bits_logic,
        "total_declared_wire_bits": bits_wire,
        "total_declared_port_bits": bits_in + bits_out + bits_inout,
        "symbolic_width_count": symbolic_width_count,
        "total_lines": total_lines,
        "code_lines": code_lines,
        "comment_lines": comment_lines,
        "blank_lines": blank_lines,
        "max_nesting_depth": max_nest,
        "cyclomatic_complexity_approx": cyc_approx,
        "structural_complexity_score": round(struct_complexity, 4),
        "operator_density": round(total_ops / max(1, code_lines), 4),
        "reg_to_port_ratio": round((n_reg + n_logic) / max(1, n_ports), 4),
        "assign_to_always_ratio": round(n_assign / max(1, n_always), 4),
        "nonblocking_ratio": round(total_nb / max(1, total_proc_assigns), 4),
        **pat_counts,
    }

    if syntax_errors:
        status = "syntax_error"
    elif unsupported:
        status = "partial_unsupported"
    else:
        status = "ok"

    return ParseResult(
        source_name=source_name,
        parse_status=status,
        syntax_errors=syntax_errors,
        unsupported_constructs=unsupported,
        modules=modules,
        features=features,
        suspicious_patterns=findings,
        sha256=sha256,
        normalized_sha256=norm_hash,
        encoding_used="utf-8",
        file_size_bytes=fsize,
    )


def parse_rtl_file(path: str | Path, max_bytes: int = 10_000_000) -> ParseResult:
    """Safely read and parse an RTL file from disk."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ParseResult(
            source_name=str(p),
            parse_status="empty_or_unreadable",
            syntax_errors=[f"File not found: {p}"],
            features={col: 0 for col in FEATURE_COLUMNS},
        )
    fsize = p.stat().st_size
    if fsize == 0:
        return ParseResult(
            source_name=str(p),
            parse_status="empty_or_unreadable",
            syntax_errors=["File is 0 bytes"],
            features={col: 0 for col in FEATURE_COLUMNS},
            file_size_bytes=0,
        )
    if fsize > max_bytes:
        return ParseResult(
            source_name=str(p),
            parse_status="empty_or_unreadable",
            syntax_errors=[f"File exceeds size safety limit ({fsize} > {max_bytes} bytes)"],
            features={col: 0 for col in FEATURE_COLUMNS},
            file_size_bytes=fsize,
        )
    raw = p.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    encoding_used = "utf-8"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw.decode("latin-1")
            encoding_used = "latin-1"
        except Exception as exc:
            return ParseResult(
                source_name=str(p),
                parse_status="empty_or_unreadable",
                syntax_errors=[f"Failed to decode file: {exc}"],
                features={col: 0 for col in FEATURE_COLUMNS},
                sha256=sha256,
                file_size_bytes=fsize,
            )
    result = parse_rtl_source(text, source_name=str(p), file_size_bytes=fsize)
    result.sha256 = sha256
    result.encoding_used = encoding_used
    return result


def extract_features_from_source(source: str, source_name: str = "<string>") -> dict[str, float | int]:
    """Convenience helper returning only the versioned feature dictionary."""
    return parse_rtl_source(source, source_name=source_name).features


def extract_features_from_file(path: str | Path) -> dict[str, float | int]:
    """Convenience helper returning only the versioned feature dictionary."""
    return parse_rtl_file(path).features
