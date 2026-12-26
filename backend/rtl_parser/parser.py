"""Safe, pure-Python Verilog/SystemVerilog structural parser.

Design principles:
- NEVER executes uploaded RTL as shell commands or arbitrary code.
- Works offline without commercial EDA tools or external simulator binaries.
- Explicitly distinguishes syntax errors, unsupported constructs, and heuristic
  suspicious coding patterns (which are NOT confirmed functional bugs).
- Handles multi-module files, malformed/truncated files, and non-UTF-8 encodings.
- Provides per-module structural summaries and exact line snippets for review.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.feature_extraction.schema import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from backend.rtl_parser.upload_validator import (
    DEFAULT_MAX_UPLOAD_BYTES,
    validate_uploaded_rtl,
)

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
    "define", "ifdef", "ifndef", "elsif", "endif", "undef",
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


@dataclass
class ParseResult:
    """Structured result from parsing one RTL source file or snippet."""

    source_name: str
    parse_status: str  # "ok" | "partial_unsupported" | "syntax_error" | "empty_or_unreadable"
    syntax_errors: list[str] = field(default_factory=list)
    unsupported_constructs: list[str] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    module_summaries: list[dict[str, Any]] = field(default_factory=list)
    features: dict[str, float | int] = field(default_factory=dict)
    suspicious_patterns: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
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
            "module_summaries": self.module_summaries,
            "features": self.features,
            "suspicious_patterns": self.suspicious_patterns,
            "warnings": self.warnings,
            "sha256": self.sha256,
            "normalized_sha256": self.normalized_sha256,
            "encoding_used": self.encoding_used,
            "file_size_bytes": self.file_size_bytes,
            "schema_version": self.schema_version,
        }


def _strip_comments_and_strings(source: str) -> tuple[str, int, int, int, int]:
    """Strip Verilog comments & string literals while preserving line numbers."""
    lines = source.splitlines()
    total_lines = len(lines)
    blank_lines = sum(1 for ln in lines if not ln.strip())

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
            span_lines = tok.count("\n")
            cleaned_chars.append('""' + "\n" * span_lines)
            line_no += span_lines
        pos = m.end()
    cleaned_chars.append(source[pos:])
    cleaned = "".join(cleaned_chars)

    code_lines = sum(1 for ln in cleaned.splitlines() if ln.strip())
    comment_lines = len(comment_line_indices)
    return cleaned, total_lines, code_lines, comment_lines, blank_lines


def _check_unclosed_block_comment(source: str) -> bool:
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
    widths: list[int] = []
    symbolic = 0
    for m in re.finditer(r"\[\s*([^:\]]+)\s*:\s*([^\]]+)\s*\]", decl_text):
        hi_s, lo_s = m.group(1).strip(), m.group(2).strip()
        if re.fullmatch(r"-?\d+", hi_s) and re.fullmatch(r"-?\d+", lo_s):
            widths.append(abs(int(hi_s) - int(lo_s)) + 1)
        else:
            symbolic += 1
    return widths, symbolic


def _count_declared_signals(cleaned: str, keyword: str) -> tuple[int, int, int, list[int]]:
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
        # Do not double-count ANSI port qualifiers like 'input wire' or 'output reg'
        if keyword in ("wire", "reg", "logic"):
            prefix_tokens = re.findall(r"[A-Za-z_]\w*", cleaned[max(0, m.start() - 24) : m.start()])
            if prefix_tokens and prefix_tokens[-1] in ("input", "output", "inout", "signed", "unsigned"):
                # Check one further back if preceded by signed/unsigned
                if prefix_tokens[-1] in ("signed", "unsigned") and len(prefix_tokens) >= 2 and prefix_tokens[-2] in ("input", "output", "inout"):
                    continue
                if prefix_tokens[-1] in ("input", "output", "inout"):
                    continue
        range_part = m.group(1) or ""
        tail = m.group(2)
        if range_part:
            w_list, sym = _extract_bit_widths(range_part)
            width = w_list[0] if w_list else 1
            if sym:
                symbolic_cnt += sym
        else:
            width = 1

        raw_items = tail.split(",")
        valid_names = 0
        for item in raw_items:
            item_clean = item.split("=")[0].strip()
            first_tok = item_clean.split()[0] if item_clean else ""
            if first_tok in ("input", "output", "inout", "parameter", "localparam"):
                break
            if re.match(r"^(?:[A-Za-z_]\w*)$", first_tok) and first_tok not in _VERILOG_KEYWORDS:
                valid_names += 1
        if valid_names == 0:
            continue
        count += valid_names
        total_bits += valid_names * width
        all_widths.extend([width] * valid_names)
    return count, total_bits, symbolic_cnt, all_widths


def _extract_always_blocks(cleaned: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    kw_re = re.compile(r"\b(always_ff|always_comb|always_latch|always)\b")
    for m in kw_re.finditer(cleaned):
        kind = m.group(1)
        line_no = cleaned.count("\n", 0, m.start()) + 1
        after = cleaned[m.end() :]
        sens = ""
        body_start = m.end()
        sens_m = re.match(r"\s*@\s*\(([^)]*)\)", after)
        star_m = re.match(r"\s*@\s*\*", after)
        if sens_m:
            sens = sens_m.group(1).strip()
            body_start = m.end() + sens_m.end()
        elif star_m:
            sens = "*"
            body_start = m.end() + star_m.end()

        rest = cleaned[body_start:]
        ws_m = re.match(r"\s*", rest)
        off = ws_m.end() if ws_m else 0
        if rest[off : off + 5] == "begin" and (
            off + 5 >= len(rest) or (not rest[off + 5].isalnum() and rest[off + 5] != "_")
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
    errors: list[str] = []

    if _check_unclosed_block_comment(source_raw):
        errors.append("Unclosed block comment '/*'")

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

    modules = re.findall(r"\bmodule\s+([A-Za-z_]\w*)", cleaned)
    endmodules = re.findall(r"\bendmodule\b", cleaned)
    if len(modules) == 0:
        errors.append("No 'module' declaration found")
    if len(modules) != len(endmodules):
        errors.append(
            f"Mismatched module/endmodule count (module={len(modules)}, endmodule={len(endmodules)})"
        )

    for open_kw, close_kw, pat_open, pat_close in [
        ("begin", "end", r"\bbegin\b", r"\bend\b"),
        ("case", "endcase", r"\b(?:case|casex|casez)\b", r"\bendcase\b"),
        ("generate", "endgenerate", r"\bgenerate\b", r"\bendgenerate\b"),
        ("function", "endfunction", r"\bfunction\b", r"\bendfunction\b"),
        ("task", "endtask", r"\btask\b", r"\bendtask\b"),
    ]:
        no = len(re.findall(pat_open, cleaned))
        nc = len(re.findall(pat_close, cleaned))
        if no != nc:
            errors.append(f"Mismatched {open_kw}/{close_kw} count ({open_kw}={no}, {close_kw}={nc})")

    return errors, modules


def _extract_module_summaries(cleaned: str) -> list[dict[str, Any]]:
    """Produce per-module structural summaries for multi-module RTL inspection."""
    summaries: list[dict[str, Any]] = []
    mod_re = re.compile(r"\bmodule\s+([A-Za-z_]\w*)([\s\S]*?)\bendmodule\b")
    for m in mod_re.finditer(cleaned):
        name = m.group(1)
        body = m.group(2)
        start_line = cleaned.count("\n", 0, m.start()) + 1
        end_line = cleaned.count("\n", 0, m.end()) + 1
        n_in, _, _, _ = _count_declared_signals(body, "input")
        n_out, _, _, _ = _count_declared_signals(body, "output")
        n_inout, _, _, _ = _count_declared_signals(body, "inout")
        n_reg, _, _, _ = _count_declared_signals(body, "reg")
        n_wire, _, _, _ = _count_declared_signals(body, "wire")
        n_logic, _, _, _ = _count_declared_signals(body, "logic")
        n_always = len(re.findall(r"\b(?:always_ff|always_comb|always_latch|always)\b", body))
        n_assign = len(re.findall(r"\bassign\b", body))
        summaries.append(
            {
                "module_name": name,
                "start_line": start_line,
                "end_line": end_line,
                "span_lines": end_line - start_line + 1,
                "inputs": n_in,
                "outputs": n_out,
                "inouts": n_inout,
                "regs_and_logic": n_reg + n_logic,
                "wires": n_wire,
                "always_blocks": n_always,
                "assign_stmts": n_assign,
            }
        )
    return summaries


def _detect_instantiations(cleaned: str) -> int:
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
    nb_re = re.compile(
        r"(?m)(?:^|[;\n]|\bbegin\b|\bthen\b|\belse\b|:\s*)\s*[A-Za-z_]\w*(?:\s*\[[^\]]*\])?(?:\s*\.\w+)*\s*<="
    )
    blk_re = re.compile(
        r"(?m)(?:^|[;\n]|\bbegin\b|\bthen\b|\belse\b|:\s*)\s*[A-Za-z_]\w*(?:\s*\[[^\]]*\])?(?:\s*\.\w+)*\s*=(?!=)"
    )
    return len(blk_re.findall(body)), len(nb_re.findall(body))


def _line_snippet(raw_lines: list[str], line_no: int) -> str:
    if 1 <= line_no <= len(raw_lines):
        return raw_lines[line_no - 1].strip()[:160]
    return ""


def _detect_suspicious_patterns(
    cleaned: str,
    raw_lines: list[str],
    always_blocks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Detect heuristic suspicious RTL coding patterns (NOT confirmed functional bugs)."""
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
                    "source": "rule_based_heuristic",
                    "line": blk["line"],
                    "snippet": _line_snippet(raw_lines, blk["line"]),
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
                    "source": "rule_based_heuristic",
                    "line": blk["line"],
                    "snippet": _line_snippet(raw_lines, blk["line"]),
                    "severity": "review",
                    "count": nb_cnt,
                    "message": (
                        f"Combinational block ({blk['kind']} at line {blk['line']}) contains "
                        f"{nb_cnt} heuristic non-blocking assignment(s) '<='. Review for simulation/synthesis mismatch risk."
                    ),
                }
            )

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
                        "source": "rule_based_heuristic",
                        "line": line_no,
                        "snippet": _line_snippet(raw_lines, line_no),
                        "severity": "info",
                        "count": 1,
                        "message": (
                            f"'{cm.group(1)}' statement near line {line_no} has no 'default' branch. "
                            "May be intentional for full-case logic; otherwise can infer latches in combinational blocks."
                        ),
                    }
                )

    for lm in re.finditer(r"\b(\d+)'([bdhBDH])([0-9a-fA-F_]+)\b", cleaned):
        try:
            bit_w = int(lm.group(1))
            base = {"b": 2, "d": 10, "h": 16}[lm.group(2).lower()]
            val = int(lm.group(3).replace("_", ""), base)
            if 0 < bit_w <= 64 and val >= (1 << bit_w):
                counts["pattern_width_mismatch_hint"] += 1
                line_no = cleaned.count("\n", 0, lm.start()) + 1
                findings.append(
                    {
                        "pattern": "literal_width_overflow_hint",
                        "source": "rule_based_heuristic",
                        "line": line_no,
                        "snippet": _line_snippet(raw_lines, line_no),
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
    norm = re.sub(r"\s+", "", cleaned).lower()
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()


def parse_rtl_source(
    source: str,
    source_name: str = "<string>",
    file_size_bytes: int | None = None,
) -> ParseResult:
    """Parse Verilog/SystemVerilog source text and extract deterministic features."""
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

    if "\x00" in source:
        return ParseResult(
            source_name=source_name,
            parse_status="empty_or_unreadable",
            syntax_errors=["Source contains NUL bytes (likely binary or corrupted file)"],
            features={col: 0 for col in FEATURE_COLUMNS},
            sha256=sha256,
            file_size_bytes=fsize,
        )

    raw_lines = source.splitlines()
    cleaned, total_lines, code_lines, comment_lines, blank_lines = _strip_comments_and_strings(source)
    norm_hash = _normalized_code_hash(cleaned)
    unsupported = [name for name, pat in _UNSUPPORTED_PATTERNS if pat.search(source)]
    syntax_errors, modules = _check_syntax(cleaned, source)
    module_summaries = _extract_module_summaries(cleaned)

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
    n_inst = _detect_instantiations(cleaned)

    total_blk = 0
    total_nb = 0
    for b in always_blocks:
        bc, nbc = _count_procedural_assigns(b["body"])
        total_blk += bc
        total_nb += nbc

    op_arith = len(re.findall(r"(?<![+\-])\+(?![+])|(?<![+\-])-(?![->])|\*|/|%", cleaned))
    op_logical = len(re.findall(r"&&|\|\||!(?!=)", cleaned))
    op_comparison = len(
        re.findall(r"===|!==|==|!=|>=|(?<!<)<=(?!\s*[\w{])|(?<![<>])>(?![>=])|(?<![<>])<(?![<=])", cleaned)
    )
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
    findings, pat_counts = _detect_suspicious_patterns(cleaned, raw_lines, always_blocks)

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
        module_summaries=module_summaries,
        features=features,
        suspicious_patterns=findings,
        sha256=sha256,
        normalized_sha256=norm_hash,
        encoding_used="utf-8",
        file_size_bytes=fsize,
    )


def parse_rtl_file(
    path: str | Path,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> ParseResult:
    """Validate and safely parse an RTL file from disk."""
    val = validate_uploaded_rtl(path, max_bytes=max_bytes)
    if not val.is_valid:
        return ParseResult(
            source_name=str(path),
            parse_status="empty_or_unreadable",
            syntax_errors=val.errors,
            warnings=val.warnings,
            features={col: 0 for col in FEATURE_COLUMNS},
            sha256=val.sha256,
            file_size_bytes=val.size_bytes,
        )
    res = parse_rtl_source(val.text, source_name=str(path), file_size_bytes=val.size_bytes)
    res.sha256 = val.sha256
    res.encoding_used = val.encoding_used
    res.warnings = val.warnings
    return res
