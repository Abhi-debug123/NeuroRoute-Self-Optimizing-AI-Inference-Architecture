"""A safe calculator tool: finds arithmetic expressions in the question and evaluates them."""
from __future__ import annotations

import ast
import operator
import re

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_CANDIDATE_RE = re.compile(r"[\d(][\d\s.+\-*/×÷^()]*[\d)]")
_HAS_OPERATOR_RE = re.compile(r"[\d)]\s*[-+*/×÷^]\s*[\d(]")


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def evaluate(expression: str) -> float:
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    return _eval(ast.parse(expr, mode="eval").body)


def _fmt(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def calculate_in_text(text: str) -> str | None:
    """Return 'expr = result' lines for every arithmetic expression found, or None."""
    results = []
    for match in _CANDIDATE_RE.finditer(text):
        expr = match.group(0).strip()
        if not _HAS_OPERATOR_RE.search(expr):
            continue
        try:
            results.append(f"{expr} = {_fmt(evaluate(expr))}")
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            continue
    return "\n".join(results) or None
