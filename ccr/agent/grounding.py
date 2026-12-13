"""Grounding: every number in an answer must come from a tool output (or the user's question).

`fmt_*` are the only number formatters the composer uses. `verify` parses every number in the answer
(with its unit and displayed precision) and checks that some tool-output number rounds to it.
Identifiers (run ids, trade ids, netting-set ids, dates) are masked before parsing.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

ID_PATTERNS = [
    r"run-[0-9a-f]{6,}", r"\b(?:T\d+|HYP)-\d{3,5}\b", r"\bNS_[A-Z]\d?\b", r"\bCPTY_[A-Z]\b",
    r"\b\d{4}-\d{2}-\d{2}\b", r"\b(?:PFE|EE|VaR|ES)\d{2}\b", r"\bCover-\d\b", r"\bDGS\w+\b",
    r"(?<![\w.])\d+-\d+y\b", r"(?<![\w.])\d+y\+",                       # limit tenor-bucket labels
]
UNITS = {"bn": 1e9, "mm": 1e6, "k": 1e3, "%": 1.0, "bp": 1.0, "x": 1.0, "y": 1.0, "ms": 1.0, "": 1.0}
NUM_RE = re.compile(r"(?<![\w.])(-?)\$?(-?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s?(bn|mm|k|%|bp|x|y|ms)?(?![\w])")


def fmt_money(v: float) -> str:
    s = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e9:
        return f"{s}${a / 1e9:.2f}bn"
    if a >= 1e6:
        return f"{s}${a / 1e6:.2f}mm"
    if a >= 1e3:
        return f"{s}${a / 1e3:.1f}k"
    return f"{s}${a:.0f}"


def fmt_pct(v: float, d: int = 1) -> str:
    return f"{v:.{d}f}%"


def fmt_ratio(v: float) -> str:
    return f"{v:.2f}x"


def fmt_years(v: float) -> str:
    return f"{v:.2f}y"


def fmt_num(v: float, d: int = 0) -> str:
    return f"{v:,.{d}f}"


@dataclass
class GroundingReport:
    ok: bool
    numbers: list = field(default_factory=list)
    ungrounded: list = field(default_factory=list)


def numeric_leaves(obj, out=None) -> list[float]:
    out = [] if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            numeric_leaves(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            numeric_leaves(v, out)
    return out


def _mask_ids(text: str) -> str:
    for p in ID_PATTERNS:
        text = re.sub(p, " ID ", text)
    return text


def extract_numbers(text: str) -> list[tuple[float, float, str, str]]:
    """Returns (value_in_base_units, half_ulp_in_base_units, unit, raw_token)."""
    out = []
    for m in NUM_RE.finditer(_mask_ids(text)):
        sign = -1.0 if (m.group(1) or m.group(2)) else 1.0
        ip, fp, unit = m.group(3).replace(",", ""), m.group(4) or "", m.group(5) or ""
        mult = UNITS[unit]
        val = sign * float(f"{ip}.{fp}" if fp else ip) * mult
        half = 0.5 * 10 ** (-len(fp)) * mult
        out.append((val, half, unit, m.group(0).strip()))
    return out


def _candidates(v: float, unit: str) -> list[float]:
    c = [v, abs(v), -v]
    if unit == "%":
        c += [v * 100, abs(v) * 100]            # ratios/probabilities shown as percentages
    if unit in ("y",):
        c += [v]
    return c


def verify(answer: str, tool_outputs: list[dict], question: str = "", extra: list[float] = ()) -> GroundingReport:
    pool = []
    for o in tool_outputs:
        numeric_leaves(o, pool)
    pool += list(extra)
    q_vals = [v for v, _, _, _ in extract_numbers(question)] if question else []
    nums = extract_numbers(answer)
    bad = []
    for val, half, unit, raw in nums:
        tol = half * (1 + 1e-9) + 1e-9
        ok = any(abs(c - val) <= tol for p in pool for c in _candidates(p, unit))
        ok = ok or any(abs(q - val) <= tol or abs(q - abs(val)) <= tol for q in q_vals)
        if not ok:
            bad.append(raw)
    return GroundingReport(ok=not bad, numbers=[n[3] for n in nums], ungrounded=bad)
