"""作业工具集：课包联网搜索 search_news + 自选能力。"""
from __future__ import annotations

import ast
import operator
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

COURSE_CODE = Path(
    r"d:\BaiduNetdiskDownload\Agent开发学习资料\第十周 RAG\week10-RAG与图谱\week10-RAG与图谱\code"
)
if str(COURSE_CODE) not in sys.path:
    sys.path.insert(0, str(COURSE_CODE))

from tools.news import search_news as course_search_news  # noqa: E402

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


def tool_search_news(keyword: str, limit: int = 5) -> dict[str, Any]:
    """课包 tools/news.py：东方财富新闻搜索（真实联网）。"""
    raw = course_search_news(keyword=keyword, limit=limit)
    return {
        "ok": bool(raw.get("ok")),
        "source": "eastmoney.search_news",
        "latency_ms": raw.get("latency_ms"),
        "error_type": raw.get("error_type"),
        "content": raw.get("content"),
        "data": raw.get("data"),
    }


# Windows 上 FAISS 读中文路径会失败，索引拷到纯 ASCII 目录再用。
ASCII_INDEX = Path(r"D:\dev\week10_index_qwen3")


def tool_search_report(
    query: str,
    company: str | None = None,
    year: str | None = None,
    top_k: int = 5,
    mode: str = "bm25",
) -> dict[str, Any]:
    """课包自选能力：年报检索。默认 bm25（本机缺 Qwen3-Embedding 时 hybrid/vector 不可用）。"""
    try:
        import knowledge.pipeline as pipeline
        from knowledge.pipeline import get_retriever
    except Exception as e:
        return {"ok": False, "error": f"无法导入检索模块: {e}"}

    index_dir = ASCII_INDEX if ASCII_INDEX.exists() else (COURSE_CODE / "data" / "cetc" / "index_qwen3")
    # 强制换索引目录：清掉课包单例，避免中文路径残留
    pipeline._RETRIEVER = None
    t0 = __import__("time").perf_counter()
    try:
        retriever = get_retriever(index_dir)
        hits = retriever.search(
            query,
            top_k=max(1, min(int(top_k or 5), 10)),
            company=company or None,
            year=str(year) if year else None,
            mode=mode if mode in ("vector", "bm25", "hybrid") else "bm25",
        )
    except Exception as e:
        return {
            "ok": False,
            "source": "course.search_report",
            "error_type": "exec_error",
            "error": f"{type(e).__name__}: {e}",
            "content": f"检索失败：{type(e).__name__}: {e}",
        }
    ms = int((__import__("time").perf_counter() - t0) * 1000)
    if not hits:
        return {
            "ok": True,
            "source": "course.search_report",
            "error_type": "empty",
            "latency_ms": ms,
            "content": "年报中未检索到相关段落。",
            "data": [],
        }
    lines = []
    for h in hits:
        text = (h.get("text") or "").replace("\n", " ")
        lines.append(
            f"- [{h.get('company')} {h.get('year')} p.{h.get('page')}] {text[:220]}"
        )
    return {
        "ok": True,
        "source": "course.search_report",
        "mode": mode,
        "latency_ms": ms,
        "content": "检索到以下年报片段：\n" + "\n".join(lines),
        "data": hits,
    }


def _eval_ast(node):
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("只允许四则运算与幂运算")


def tool_calculator(expression: str) -> dict[str, Any]:
    expr = expression.strip().replace("^", "**")
    if not re.fullmatch(r"[0-9+\-*/().%^\s]+", expr):
        return {"ok": False, "error": "含有非法字符", "expression": expression}
    try:
        value = _eval_ast(ast.parse(expr, mode="eval"))
        return {"ok": True, "expression": expression, "value": value}
    except Exception as e:
        return {"ok": False, "error": str(e), "expression": expression}


def tool_get_time() -> dict[str, Any]:
    now = datetime.now()
    return {
        "iso": now.isoformat(timespec="seconds"),
        "human": now.strftime("%Y年%m月%d日 %H:%M:%S"),
        "weekday": "一二三四五六日"[now.weekday()],
    }


TOOL_IMPL: dict[str, Callable[..., dict[str, Any]]] = {
    "search_news": tool_search_news,
    "search_report": tool_search_report,
    "calculator": tool_calculator,
    "get_time": tool_get_time,
}


def openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_news",
                "description": (
                    "联网搜索东方财富新闻。用于查公司/行业最新公开报道。"
                    "关键词用公司简称或事件词（如「海康威视」「减持」），不要塞整句长问题。"
                    "不要用于查年报里的某个具体数字 → 用 search_report。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {"type": "string", "description": "搜索关键词"},
                        "limit": {"type": "integer", "description": "条数，默认 5"},
                    },
                    "required": ["keyword"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_report",
                "description": (
                    "在本课中电科系年报语料里检索段落（本地索引）。"
                    "用于单点事实：营业收入、某指标、某句表述。"
                    "不要用于查最新新闻 → 用 search_news。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "company": {"type": "string", "description": "如 萤石网络 / 海康威视"},
                        "year": {"type": "string", "description": "如 2024"},
                        "top_k": {"type": "integer"},
                        "mode": {"type": "string", "enum": ["hybrid", "vector", "bm25"]},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "计算加减乘除与幂运算。",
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
                "description": "获取本机当前时间。问几点/今天日期必须调用本工具。",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


def dispatch(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    arguments = arguments or {}
    if name not in TOOL_IMPL:
        return {"ok": False, "error": f"未知工具: {name}"}
    try:
        return {"ok": True, "tool": name, "result": TOOL_IMPL[name](**arguments)}
    except TypeError as e:
        return {"ok": False, "tool": name, "error": f"参数错误: {e}"}
    except Exception as e:
        return {"ok": False, "tool": name, "error": str(e)}
