# -*- coding: utf-8 -*-
"""失败与成功消息的四个构造器。

为什么单独一个模块：工具返回的字符串就是模型下一步的提示词。
六个失败分支各写一套文案，模型学到的行为就会不一致。

三档措辞（MESSAGE_STYLE）：
  full  —— 默认，原因 + 下一步 + 禁令
  plain —— 只留一句人话，去掉「下一步」
  terse —— 「【tag】查询失败」四个字
只作用于失败消息：成功消息永远带完整来源与数值，否则模型没法抄。
"""

import os


def style() -> str:
    return (os.getenv("MESSAGE_STYLE", "full") or "full").strip().lower()


def _shrink(tag: str, headline: str) -> str | None:
    s = style()
    if s == "terse":
        return f"【{tag}】查询失败"
    if s == "plain":
        return f"【{tag}】{headline}"
    return None


def ok_block(tag: str, headline: str, lines: list[str] | None = None,
             source: str | None = None, note: str | None = None) -> str:
    parts = [f"【{tag}】{headline}"]
    for ln in (lines or []):
        parts.append(f"- {ln}")
    if source:
        parts.append(f"来源：{source}")
    if note:
        parts.append(f"注意：{note}")
    return "\n".join(parts)


def empty_block(tag: str, what: str, reasons: list[str], next_steps: list[str],
                note: str = "查不到就是查不到，不要用记忆或推测补一个结果。") -> str:
    short = _shrink(tag, f"没有查到 {what}")
    if short:
        return short
    return "\n".join([
        f"【{tag}·暂无结果】没有查到 {what}。",
        "可能原因：" + "；".join(reasons) + "。",
        "下一步：" + "；".join(next_steps) + "。",
        f"注意：{note}",
    ])


def fail_block(tag: str, reason: str, next_steps: list[str],
               note: str = "这是调用本身出了问题，不代表数据不存在；不要据此编造结果。") -> str:
    short = _shrink(tag, reason)
    if short:
        return short
    return "\n".join([
        f"【{tag}·调用失败】{reason}",
        "下一步：" + "；".join(next_steps) + "。",
        f"注意：{note}",
    ])


def param_block(tool: str, field: str, expected: str, got: object,
                example: str | None = None) -> str:
    parts = [
        f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。",
    ]
    if example:
        parts.append(f"正确写法示例：{example}")
    parts.append("下一步：按上面的格式重新调用一次。")
    return "\n".join(parts)


def num(v: float, nd: int = 2) -> str:
    """不用千分位：模型抄 1,455.00 时容易漏位，抄错会被当成编造。"""
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)