"""Deterministic external tools dynamically invoked by NeuroRoute."""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

_SAFE_BINARY_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
}


@dataclass
class ToolResult:
    """Structured output returned by an external tool execution."""

    tool_name: str
    success: bool
    input_extracted: str
    output_text: str
    latency_ms: float


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINARY_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_SAFE_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast(arg) for arg in node.args]
        return float(fn(*args))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def extract_math_expression(prompt: str) -> Optional[str]:
    """Extract a clean arithmetic expression from natural language prompt."""
    # Look for parenthesized or operator-joined numeric expressions
    candidates = re.findall(
        r"(?:sqrt|log10|log|abs|round|min|max)?\s*[\(\d][\d\s\.\+\-\*\/\%\(\),]*[\d\)]",
        prompt,
    )
    valid = [c.strip() for c in candidates if any(op in c for op in "+-*/")]
    if not valid:
        return None
    # Prefer the longest expression
    return max(valid, key=len)


def run_safe_calculator(prompt: str) -> ToolResult:
    """Safely evaluate arithmetic expressions without eval()."""
    import time

    start = time.perf_counter()
    expr = extract_math_expression(prompt)
    if not expr:
        return ToolResult(
            tool_name="safe_calculator",
            success=False,
            input_extracted="",
            output_text="No arithmetic expression detected.",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_ast(tree)
        formatted = f"{value:.6f}".rstrip("0").rstrip(".") if "." in f"{value:.6f}" else str(value)
        return ToolResult(
            tool_name="safe_calculator",
            success=True,
            input_extracted=expr,
            output_text=f"Deterministic calculation: {expr} = {formatted}",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
    except Exception as exc:  # noqa: BLE001
        return ToolResult(
            tool_name="safe_calculator",
            success=False,
            input_extracted=expr,
            output_text=f"Calculation failed for '{expr}': {exc}",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )


def run_code_ast_analyzer(prompt: str) -> ToolResult:
    """Analyze Python code snippets inside a prompt using Python's AST module."""
    import time

    start = time.perf_counter()
    code_match = re.search(r"```(?:python)?\s*(.*?)```", prompt, re.DOTALL | re.IGNORECASE)
    snippet = code_match.group(1).strip() if code_match else ""
    if not snippet:
        return ToolResult(
            tool_name="code_ast_analyzer",
            success=False,
            input_extracted="",
            output_text="No fenced Python code block found.",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
    try:
        tree = ast.parse(snippet)
        functions = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))
        classes = sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))
        loops = sum(isinstance(n, (ast.For, ast.AsyncFor, ast.While)) for n in ast.walk(tree))
        branches = sum(isinstance(n, ast.If) for n in ast.walk(tree))
        summary = (
            f"AST structural scan: {functions} function(s), {classes} class(es), "
            f"{loops} loop(s), {branches} branch(es), approx cyclomatic complexity {1 + loops + branches}."
        )
        return ToolResult(
            tool_name="code_ast_analyzer",
            success=True,
            input_extracted=f"{len(snippet.splitlines())} lines of Python",
            output_text=summary,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
    except SyntaxError as exc:
        return ToolResult(
            tool_name="code_ast_analyzer",
            success=False,
            input_extracted=f"{len(snippet.splitlines())} lines",
            output_text=f"Python syntax error at line {exc.lineno}: {exc.msg}",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )


def execute_tool(tool_name: str, prompt: str) -> ToolResult:
    """Dispatch a dynamically selected external tool by name."""
    if tool_name == "safe_calculator":
        return run_safe_calculator(prompt)
    if tool_name == "code_ast_analyzer":
        return run_code_ast_analyzer(prompt)
    return ToolResult(
        tool_name=tool_name,
        success=False,
        input_extracted="",
        output_text=f"Unknown tool '{tool_name}'.",
        latency_ms=0.0,
    )
