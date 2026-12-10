# -*- coding: utf-8 -*-
"""工具注册表：一处定义，循环与界面都从这里取。

dispatch 永不抛异常——所有失败都变成结构化结果。
一次工具报错就把循环打断，学生就看不到「失败之后怎么恢复」，
这周的作业重点恰恰是那个恢复过程。
"""

import time

from agent import messages
from tools import classify, langid, match
from tools.base import Result, fail, param

# 名称 → (实现函数, schema)
TOOLS = {
    langid.SPEC["name"]: (langid.detect_language, langid.SPEC),
    classify.SPEC["name"]: (classify.classify_topic, classify.SPEC),
    match.SPEC["name"]: (match.match_questions, match.SPEC),
}


def specs() -> list[dict]:
    """OpenAI function-calling 格式的清单，随每次请求发给模型。"""
    return [{"type": "function", "function": spec} for _, spec in TOOLS.values()]


def names() -> list[str]:
    return list(TOOLS)


def dispatch(name: str, args: dict) -> Result:
    t0 = time.perf_counter()

    if name not in TOOLS:
        return param(messages.param_block(
            "dispatch", "name", "已注册的工具名", name,
            example="可选：" + "、".join(TOOLS)), t0)

    fn, _spec = TOOLS[name]
    if not isinstance(args, dict):
        return param(messages.param_block(
            name, "args", "JSON 对象", type(args).__name__), t0)

    try:
        return fn(**args)
    except TypeError as e:
        # 最典型的错：模型编了个工具没有的参数名
        return param(messages.param_block(
            name, "参数", "与 schema 一致的参数名", str(e),
            example=f"只允许：{', '.join((_spec.get('parameters') or {}).get('properties', {}))}"), t0)
    except Exception as e:
        return fail(messages.fail_block(
            name, f"{type(e).__name__}: {e}",
            ["检查参数类型", "如果是模型还没加载完，稍等再试一次"]), t0)