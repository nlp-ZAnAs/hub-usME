# -*- coding: utf-8 -*-
"""工具注册表：一处写 schema，一处做分发，**永不抛异常**。

这一周的重点从「工具怎么写」变成了「两个工具怎么分工」，所以 schema 的
description 里刻意写了两句「什么时候别用我」：
  · 本地工具：词库里没有的（新闻、价格、版本、政策）别用它；
  · 联网工具：问定义/区别别用它，本地词库更准、还免费。
模型完全靠 description 选工具——这句边界声明比能力描述更值钱。

模式（mode）决定**模型能看到哪几个工具**，这是「问答分成两种」的落地方式：
不是让模型在一个工具里传 mode 参数，而是干脆不给它另一个选项。
"""

from __future__ import annotations

from tools import base, local_kb, web_search

# ── schema ────────────────────────────────────────────────────────
_LOCAL = {
    "type": "function",
    "function": {
        "name": "search_local_knowledge",
        "description": (
            "在本地 AI 概念词库里检索（本人整理的 82 条笔记：模型训练、Transformer、embedding、"
            "匹配检索、RAG、Agent 等术语的定义与易混点）。"
            "适合：问某个术语是什么、两组概念有什么区别、某个指标怎么算。"
            "不适合：新闻、行情、软件版本、政策、任何词库外的实时或外部事实——"
            "这类问题请用 search_web，本工具只会返回「暂无结果」。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索用的自然语言问题或术语，例如「CrossEncoder 和 BiEncoder 的区别」"},
                "top_k": {"type": "integer", "description": "取回几条，默认 4，范围 1~8"},
            },
            "required": ["query"],
        },
    },
}

_WEB = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": (
            "用 DeepSeek 网页搜索查互联网上的最新信息，返回标题、站点、日期、URL 与摘要。"
            "适合：新闻、版本发布、价格、政策、人物/公司近况，以及本地词库里没有的知识。"
            "不适合：问自己笔记里已有的概念定义（用 search_local_knowledge 更准更快），"
            "也不适合需要读某个具体网页全文的场景。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索词，1~128 字符；支持 site: 等语法"},
                "count": {"type": "integer", "description": "返回条数，默认 5，范围 1~8"},
            },
            "required": ["query"],
        },
    },
}

_TOOLS = {"search_local_knowledge": _LOCAL, "search_web": _WEB}

_MODE_MAP = {
    "local": ["search_local_knowledge"],
    "web": ["search_web"],
    "auto": ["search_local_knowledge", "search_web"],
}


def names(mode: str = "auto") -> list[str]:
    return list(_MODE_MAP.get(mode, _MODE_MAP["auto"]))


def specs(mode: str = "auto") -> list[dict]:
    return [_TOOLS[n] for n in names(mode)]


def dispatch(name: str, args: dict) -> base.Result:
    """永不抛异常：任何失败都变成一条模型能看懂的话。"""
    args = args if isinstance(args, dict) else {}
    try:
        if name == "search_local_knowledge":
            return local_kb.search_local_knowledge(**args)
        if name == "search_web":
            return web_search.search_web(**args)
    except TypeError as e:
        return base.Result(False, f"【参数错误】{name} 的参数不匹配：{e}。"
                                  "请按 schema 重新调用一次。", {}, "exec_error", 0)
    except Exception as e:                                     # noqa: BLE001
        return base.Result(False, f"【{name}·调用失败】{type(e).__name__}: {e}。"
                                  "这是工具内部错误，不代表没有数据；不要编造结果。",
                           {}, "exec_error", 0)
    return base.Result(False, f"【未知工具】没有名为 {name} 的工具，可用：{', '.join(_TOOLS)}。",
                       {}, "exec_error", 0)
