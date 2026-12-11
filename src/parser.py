"""Fixed answer parser for NYU DL F26 Project 2 (nyu-dl-f26-project-2).

Contract (from competition rules):
- Model response ends with a separate line containing `FINAL:` followed by the integer answer.
- Invalid or missing final answers are treated as incorrect (parse returns None).
- Submission placeholder on parse failure is -999999 (matches sample_submission.csv).
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Optional

MISSING_ANSWER_SENTINEL = -999999
_FINAL_LINE_RE = re.compile(r"^FINAL:\s*(-?\d+)$")
_ARITHMETIC_RE = re.compile(r"[0-9()+*\s-]+")
_ARITHMETIC_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_integer_expression(text: str) -> int:
    """Evaluate +, -, * and parentheses over integer literals; reject anything else."""
    if not _ARITHMETIC_RE.fullmatch(text):
        raise ValueError(f"not a plain integer expression: {text!r}")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC_OPS:
            return _ARITHMETIC_OPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ARITHMETIC_OPS:
            return _ARITHMETIC_OPS[type(node.op)](visit(node.operand))
        raise ValueError(f"not a plain integer expression: {text!r}")

    return visit(ast.parse(text, mode="eval").body)


def trace_is_consistent(text: str, answer: Optional[int]) -> bool:
    """True iff every written equation is arithmetically true and the last equals `answer`.

    This checks the written arithmetic only; it does not claim the trace caused the answer.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2 or answer is None:
        return False
    expected = None
    try:
        for line in lines[:-1]:
            parts = [part.strip() for part in line.split("=")]
            if len(parts) < 2:
                return False
            expected = _eval_integer_expression(parts[0])
            if any(_eval_integer_expression(part) != expected for part in parts[1:]):
                return False
    except (SyntaxError, ValueError):
        return False
    return expected == answer


def parse_final_answer(text: str) -> Optional[int]:
    """Extract the integer answer from the final non-empty line `FINAL: <int>`.

    Returns None if the final non-empty line does not strictly match `FINAL: <int>`.
    """
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    match = _FINAL_LINE_RE.fullmatch(lines[-1])
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def has_canonical_format(text: str) -> bool:
    """True iff the final non-empty line strictly matches `FINAL: <int>` and FINAL: appears once."""
    if parse_final_answer(text) is None:
        return False
    return text.count("FINAL:") == 1


def template_of(expression: str) -> str:
    """Map an arithmetic expression to its structural template (for analysis/logging only)."""
    return re.sub(r"\d+", "N", expression.strip())
