"""Turn plain Python functions into tools an LLM can call.

The @tool decorator reads the type hints and docstring and builds the JSON
schema that OpenAI compatible APIs expect.
"""

from __future__ import annotations

import ast
import inspect
import json
import operator
import typing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

_TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _json_type(annotation) -> dict:
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        values = list(typing.get_args(annotation))
        return {"type": _TYPE_MAP.get(type(values[0]), "string"), "enum": values}
    if origin in (list, tuple):
        args = typing.get_args(annotation)
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin is typing.Union:
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(args[0]) if args else {"type": "string"}
    return {"type": _TYPE_MAP.get(annotation, "string")}


def _parse_docstring(doc: str) -> tuple[str, dict]:
    """Supports Google style 'Args:' sections."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary, params, in_args = [], {}, False
    for line in lines:
        stripped = line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args and ":" in stripped:
            name, desc = stripped.split(":", 1)
            params[name.split("(")[0].strip()] = desc.strip()
        elif not in_args and stripped:
            summary.append(stripped)
    return " ".join(summary), params


@dataclass
class Tool:
    name: str
    description: str
    func: Callable
    parameters: dict
    requires_confirmation: bool = False
    tags: list = field(default_factory=list)

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def run(self, arguments: dict | str) -> str:
        if isinstance(arguments, str):
            arguments = json.loads(arguments or "{}")
        result = self.func(**arguments)
        if isinstance(result, str):
            return result
        return json.dumps(result, default=str)


def tool(func: Callable | None = None, *, name: str | None = None, requires_confirmation: bool = False):
    """Decorator. Use as @tool or @tool(requires_confirmation=True)."""

    def wrap(f):
        hints = typing.get_type_hints(f)
        summary, param_docs = _parse_docstring(f.__doc__ or "")
        props, required = {}, []
        for pname, param in inspect.signature(f).parameters.items():
            spec = _json_type(hints.get(pname, str))
            if pname in param_docs:
                spec["description"] = param_docs[pname]
            props[pname] = spec
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        params = {"type": "object", "properties": props, "required": required}
        return Tool(name or f.__name__, summary or f.__name__, f, params, requires_confirmation)

    return wrap(func) if func else wrap


# ---------------------------------------------------------------- built in tools
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression safely.

    Args:
        expression: for example (1200 * 3) / 4 + 2 ** 3
    """
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval")))
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc}"


@tool
def current_datetime() -> str:
    """Return the current date and time in UTC (ISO 8601)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


