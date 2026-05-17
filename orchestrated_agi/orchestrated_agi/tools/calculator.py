"""Safe arithmetic calculator using AST validation."""

from __future__ import annotations

import ast
import operator

from .base import Tool, ToolResult, ToolSpec

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    elif isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    else:
        raise ValueError(f"Unsafe expression node: {type(node).__name__}")


class CalculatorTool(Tool):
    spec = ToolSpec(
        name="calculator",
        description="Evaluate a safe arithmetic expression. Supports +, -, *, /, **, %, //.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression, e.g. '(2 + 3) * 4 / 2'",
                }
            },
            "required": ["expression"],
        },
        returns="The numeric result as a string.",
    )

    async def execute(self, params: dict) -> ToolResult:
        expr = params["expression"].strip()
        try:
            tree = ast.parse(expr, mode="eval")
            result = _safe_eval(tree.body)
            # Format nicely: integer if possible
            if result == int(result):
                formatted = str(int(result))
            else:
                formatted = f"{result:.10g}"
            return ToolResult(success=True, output=f"{expr} = {formatted}")
        except ZeroDivisionError:
            return ToolResult(success=False, output="", error="Division by zero")
        except ValueError as e:
            return ToolResult(success=False, output="", error=str(e))
        except SyntaxError:
            return ToolResult(success=False, output="", error="Invalid expression syntax")
