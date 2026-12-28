"""主/子 harness 共用的本地工具。子代理看不到派发类工具。"""
from __future__ import annotations

import ast
import json
import operator
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NOTES_PATH = ROOT / "data" / "notes.jsonl"

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
}


def _ok(content: str, **extra: Any) -> dict[str, Any]:
    out = {"ok": True, "content": content}
    out.update(extra)
    return out


def _err(msg: str) -> dict[str, Any]:
    return {"ok": False, "content": msg, "error": msg}


def tool_calculator(expression: str) -> dict[str, Any]:
    expr = (expression or "").strip()
    if not expr:
        return _err("表达式为空")
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_ast(tree.body)
    except Exception as e:
        return _err(f"无法计算：{e}")
    return _ok(str(value), value=value, expression=expr)


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    raise ValueError("只支持四则运算和乘方")


def tool_get_time() -> dict[str, Any]:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return _ok(now, now=now)


def _load_notes() -> list[dict[str, Any]]:
    rows = []
    if not NOTES_PATH.exists():
        return rows
    for line in NOTES_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def tool_search_kb(query: str, limit: int = 3) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        return _err("查询为空")
    scored = []
    for row in _load_notes():
        blob = " ".join(
            [
                str(row.get("title", "")),
                str(row.get("company", "")),
                str(row.get("text", "")),
                " ".join(row.get("tags") or []),
            ]
        )
        score = sum(1 for tok in _tokens(q) if tok and tok in blob)
        if q in blob:
            score += 3
        if score:
            scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = [r for _, r in scored[: max(1, min(int(limit or 3), 5))]]
    if not hits:
        return _ok("资料库没有命中，请如实说明查不到。", hits=[])
    lines = [f"{h['title']}：{h['text']}" for h in hits]
    return _ok("\n".join(lines), hits=hits)


def _tokens(q: str) -> list[str]:
    seps = " ，,。；;、"
    buf = q
    for s in seps:
        buf = buf.replace(s, " ")
    parts = [p for p in buf.split() if p]
    grams = []
    for p in parts:
        grams.append(p)
        if len(p) >= 2:
            grams.extend(p[i : i + 2] for i in range(len(p) - 1))
    return grams


BASE_IMPL = {
    "calculator": lambda args: tool_calculator(str(args.get("expression", ""))),
    "get_time": lambda args: tool_get_time(),
    "search_kb": lambda args: tool_search_kb(str(args.get("query", "")), int(args.get("limit") or 3)),
}

BASE_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算四则运算表达式，例如 128*7+36。",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "查询当前本地日期和时间。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "在本地资料库检索公司公开信息。query 用公司简称或关键词。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]

MAIN_ONLY_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "dispatch_subagent",
            "description": "后台派发一个子代理去完成独立子任务。立刻返回 job_id，不会等它做完。子代理不能再派发。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "交给子代理的完整任务说明"},
                    "title": {"type": "string", "description": "简短标题，便于汇总"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_subagents",
            "description": "查看已派发子代理的状态，不等待完成。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "collect_subagents",
            "description": "等待子代理结束，把最终结果取回。可传 job_ids，缺省收取全部。",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    }
                },
            },
        },
    },
]


def schemas_for(role: str) -> list[dict[str, Any]]:
    if role == "main":
        return BASE_SCHEMAS + MAIN_ONLY_SCHEMAS
    return list(BASE_SCHEMAS)


def call_base(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    fn = BASE_IMPL.get(name)
    if not fn:
        return _err(f"未知工具：{name}")
    try:
        return fn(args or {})
    except Exception as e:
        return _err(str(e))
