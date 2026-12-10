# -*- coding: utf-8 -*-
"""
工具注册表（集中定义 OpenAI Function Calling Schema 与分发器）。

设计原则（沿用第 9 周课堂约定）：
  1. 工具名、描述、参数 schema 集中维护在一处，避免定义漂移；
  2. description 是写给大模型看的，必须明确「什么时候该用」「不要拿它做什么」；
  3. dispatch() 永远不向外抛异常，错误转为结构化 observation 回填给模型，
     便于模型自主修正参数或如实说明失败原因。
"""

from typing import Any

from . import calculator, langid_tool, lm_tool

TOOL_IMPLS = {
    "calculate": calculator.calculate,
    "detect_language": langid_tool.detect_language,
    "evaluate_chinese_fluency": lm_tool.evaluate_chinese_fluency,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "精确计算数学表达式（安全 AST 求值）。凡是涉及多位数加减乘除、乘方、开方、"
                "对数、三角函数、比值、百分比变化等需要精确数值的计算，都必须调用此工具，"
                "不要靠心算。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "标准 Python 数学表达式。支持 + - * / // % ** 和括号，"
                            "以及函数 sqrt, abs, round, pow, sin, cos, tan, log, log10, "
                            "log2, exp, floor, ceil, factorial, min, max 和常数 pi, e。"
                            "注意乘方用 ** 而非 ^，例如 '(2026**2 - 1998*1735) / sqrt(144)'。"
                        ),
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_language",
            "description": (
                "调用本地第 3 周训练的 12 类语种识别 RNN 模型（week03/langid_rnn_v12.pt），"
                "识别输入文本属于哪种语言并给出置信度与 Top-K 概率分布。"
                "支持 12 种语言：ar(阿拉伯)、en(英)、es(西)、hi(印地)、ja(日)、ko(韩)、"
                "pt(葡)、ru(俄)、th(泰)、tr(土耳其)、vi(越南)、zh(中)。"
                "当用户要求识别语种或使用本地语种分类模型分析文本时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "待识别语种的原始句子文本。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回概率最高的前 K 个候选语种，默认 3（范围 1~12）。",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_chinese_fluency",
            "description": (
                "调用本地第 4 周训练的中文字符级 Transformer 语言模型（week04/best_model_transformer.pt），"
                "计算中文句子的平均交叉熵与困惑度 PPL（越低代表越通顺/越贴近语料），"
                "并预测句尾下一个字最可能的 Top-K 候选及概率。"
                "仅适用于中文文本；当用户要求评估中文通顺度、计算困惑度 PPL 或预测下一个汉字时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "待分析的中文文本（至少包含 2 个常见汉字）。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回末尾下一个字的前 K 个预测候选，默认 5（范围 1~10）。",
                    },
                },
                "required": ["text"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict[str, Any]]:
    """按工具名筛选 schema；传入 None 时返回全部工具。"""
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
                f"当前可用工具仅包括：{', '.join(TOOL_NAMES)}。请从中选择正确的工具名。"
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
            "content": (
                f"工具 '{name}' 参数不匹配：{e}。"
                "请对照工具参数 schema 检查必填字段与参数名后重试。"
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "content": (
                f"工具 '{name}' 执行异常（{type(e).__name__}: {e}）。"
                "请勿编造结果，尝试修正参数或向用户如实说明错误。"
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
