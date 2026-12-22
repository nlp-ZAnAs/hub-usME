# -*- coding: utf-8 -*-
"""
工具注册表（集中定义 OpenAI Function Calling Schema 与安全分发器）。

共注册 4 个工具，构成完整的轻量联网调研 Agent：
  1. web_search    — 通用联网网页搜索（多源自动降级）
  2. search_news   — 实时新闻资讯搜索（Bing News RSS）
  3. fetch_webpage — 抓取搜索结果中的网页正文（带 SSRF 安全防护与长度裁剪）
  4. calculate     — AST 安全数学计算器（对检索得到的数值做精确运算）
"""

from typing import Any

from . import calculator, web_fetch, web_search

TOOL_IMPLS = {
    "web_search": web_search.web_search,
    "search_news": web_search.search_news,
    "fetch_webpage": web_fetch.fetch_webpage,
    "calculate": calculator.calculate,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "通用联网网页搜索工具，返回相关网页的标题、真实 URL 与摘要。"
                "适合查询事实核验、官方文档、技术特性、百科数据、最新参数等信息。"
                "搜索词宜精炼为 2~6 个核心词，不要把一整段提问原文直接塞进去。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "精炼的搜索关键词，如 'Python 3.13 新特性 官方文档' 或 '珠穆朗玛峰 最新高程'。",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "返回结果条数，默认 5（范围 1~10）。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": (
                "实时新闻资讯搜索工具（RSS 新闻源），返回近期报道的标题、媒体来源、发布时间、摘要与原文链接。"
                "当用户询问「最近新闻」「最新动态」「近期进展」等强时效资讯时优先使用本工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "新闻主题关键词，如 'DeepSeek' 或 '人工智能 大模型'。",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "返回新闻条数，默认 5（范围 1~10）。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": (
                "抓取并提取指定公网 URL 的网页正文纯文本（自动清洗导航/脚本并按字数裁剪）。"
                "当搜索摘要信息不足、需要阅读官方文档或报道全文细节时调用。"
                "只能传入 web_search / search_news 返回的真实链接或用户显式给出的链接，禁止凭空猜 URL。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "待抓取的公网网页完整 URL（以 http:// 或 https:// 开头）。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "正文最大返回字符数，默认 2500（范围 300~5000）。",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "精确计算数学表达式（AST 安全求值）。凡涉及检索后数值的加减乘除、差值、比值、"
                "单位换算、百分比变化等需要精确结果的运算，都必须调用此工具，不要心算。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "标准 Python 数学表达式（乘方用 **），如 'round((8848.86 + 10909) / 1000, 3)'。",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict[str, Any]]:
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """分发执行工具调用，保证永不向外抛未捕获异常。"""
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {
            "ok": False,
            "content": (
                f"工具调用失败：不存在名为 '{name}' 的工具。"
                f"当前可用工具仅包括：{', '.join(TOOL_NAMES)}。"
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    if not isinstance(args, dict):
        return {
            "ok": False,
            "content": f"工具参数错误：参数必须是 JSON 对象，实际收到 {type(args).__name__}。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    try:
        return impl(**args)
    except TypeError as e:
        return {
            "ok": False,
            "content": f"工具 '{name}' 参数不匹配：{e}。请对照 schema 检查参数名与必填项。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "content": f"工具 '{name}' 执行异常（{type(e).__name__}: {e}）。请勿编造结果，尝试换工具或如实说明。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
