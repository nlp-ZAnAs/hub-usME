"""自研工具：投研助手可调用的函数（含第八周 BiEncoder 语义匹配）。"""
from __future__ import annotations

import ast
import json
import operator
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

HW_ROOT = Path(__file__).resolve().parents[1]
WEEK8_CODE = Path(
    r"d:\BaiduNetdiskDownload\Agent开发学习资料\第八周 匹配任务\week8-文本匹配\week8-文本匹配\code"
)
WEEK8_CKPT = WEEK8_CODE / "outputs" / "checkpoints" / "biencoder_cosine_lcqmc_bert_best.pt"
BERT_PATH = Path(r"d:\BaiduNetdiskDownload\Agent开发学习资料\pretrain_models\bert-base-chinese")
FAQ_PATH = HW_ROOT / "data" / "faq.jsonl"

_bi_model = None
_bi_tok = None
_bi_thr = 0.85
_bi_device = None


def _load_faq() -> list[dict]:
    rows = []
    with open(FAQ_PATH, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _ensure_biencoder(device: str = "xpu"):
    global _bi_model, _bi_tok, _bi_thr, _bi_device
    if _bi_model is not None:
        return
    if not WEEK8_CKPT.exists():
        raise FileNotFoundError(f"缺少第八周 BiEncoder 权重: {WEEK8_CKPT}")

    sys.path.insert(0, str(WEEK8_CODE))
    import torch
    from transformers import BertTokenizer
    from common.device import resolve_device
    from common.model import build_biencoder

    _bi_device = resolve_device(device)
    ckpt = torch.load(WEEK8_CKPT, map_location=_bi_device, weights_only=False)
    saved = ckpt.get("args", {})
    _bi_thr = float(ckpt.get("threshold", 0.85))
    _bi_tok = BertTokenizer.from_pretrained(str(BERT_PATH))
    _bi_model = build_biencoder(
        bert_path=str(BERT_PATH),
        pool=saved.get("pool", "mean"),
        num_hidden_layers=saved.get("num_hidden_layers", 4),
    ).to(_bi_device)
    _bi_model.load_state_dict(ckpt["state_dict"])
    _bi_model.eval()


def tool_semantic_match(sentence1: str, sentence2: str) -> dict[str, Any]:
    """用第八周自训 BiEncoder 判断两句是否语义相似。"""
    import torch

    _ensure_biencoder()
    assert _bi_model is not None and _bi_tok is not None and _bi_device is not None

    def enc(text: str):
        x = _bi_tok(
            text,
            max_length=64,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {k: v.to(_bi_device) for k, v in x.items() if k in ("input_ids", "attention_mask", "token_type_ids")}

    with torch.no_grad():
        u = _bi_model.encode(**enc(sentence1))
        v = _bi_model.encode(**enc(sentence2))
        score = float((u * v).sum(dim=-1).item())
    label = int(score >= _bi_thr)
    return {
        "score": round(score, 4),
        "threshold": _bi_thr,
        "label": label,
        "label_text": "相似" if label else "不相似",
        "backend": "week08_biencoder_cosine_lcqmc_bert",
    }


def tool_faq_search(query: str, top_k: int = 2) -> dict[str, Any]:
    """在本地 FAQ 库检索最相关条目；优先语义匹配，失败则字面重叠。"""
    rows = _load_faq()
    top_k = max(1, min(int(top_k), 5))
    scored: list[tuple[float, dict]] = []
    try:
        _ensure_biencoder()
        for r in rows:
            m = tool_semantic_match(query, r["q"])
            scored.append((m["score"], r))
    except Exception:
        q_set = set(query)
        for r in rows:
            overlap = len(q_set & set(r["q"])) / max(1, len(q_set))
            scored.append((overlap, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = [
        {"score": round(s, 4), "id": r["id"], "question": r["q"], "answer": r["a"]}
        for s, r in scored[:top_k]
    ]
    return {"query": query, "hits": hits}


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
    """安全计算器：仅支持 + - * / ** % 与括号。"""
    expr = expression.strip().replace("^", "**")
    if not re.fullmatch(r"[0-9+\-*/().%^\s]+", expr):
        return {"ok": False, "error": "含有非法字符", "expression": expression}
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_ast(tree)
        return {"ok": True, "expression": expression, "value": value}
    except Exception as e:
        return {"ok": False, "error": str(e), "expression": expression}


def tool_get_time() -> dict[str, Any]:
    """返回本机当前时间。"""
    now = datetime.now()
    return {
        "iso": now.isoformat(timespec="seconds"),
        "human": now.strftime("%Y年%m月%d日 %H:%M:%S"),
        "weekday": "一二三四五六日"[now.weekday()],
    }


TOOL_IMPL: dict[str, Callable[..., dict[str, Any]]] = {
    "semantic_match": tool_semantic_match,
    "faq_search": tool_faq_search,
    "calculator": tool_calculator,
    "get_time": tool_get_time,
}


def openai_tools() -> list[dict[str, Any]]:
    """供 Qwen chat_template / OpenAI 兼容接口使用的工具 schema。"""
    return [
        {
            "type": "function",
            "function": {
                "name": "semantic_match",
                "description": "判断两句中文是否语义相似/重复。适合去重、相似问句、公告合并前的相似度判定。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sentence1": {"type": "string", "description": "第一句文本"},
                        "sentence2": {"type": "string", "description": "第二句文本"},
                    },
                    "required": ["sentence1", "sentence2"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "faq_search",
                "description": "在本地投研/金融 FAQ 库中检索最相关问答。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "用户问题"},
                        "top_k": {"type": "integer", "description": "返回条数，默认 2"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "计算数学表达式，支持加减乘除与幂运算。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "例如 (3+5)*2"},
                    },
                    "required": ["expression"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "获取本机当前日期时间。",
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
