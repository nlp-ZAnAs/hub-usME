# -*- coding: utf-8 -*-
"""工具返回文案的构造器。

改自 week09：这一周多了一个「本地没查到，但可以去联网」的分支，
所以 empty 文案里要明确写出「下一步可以用 search_web」——
模型不会自己想到换工具，除非你在返回里点它一句。
"""

from __future__ import annotations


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
    return "\n".join([
        f"【{tag}·暂无结果】没有查到 {what}。",
        "可能原因：" + "；".join(reasons) + "。",
        "下一步：" + "；".join(next_steps) + "。",
        f"注意：{note}",
    ])


def fail_block(tag: str, reason: str, next_steps: list[str],
               note: str = "这是调用本身出了问题，不代表数据不存在；不要据此编造结果。") -> str:
    return "\n".join([
        f"【{tag}·调用失败】{reason}",
        "下一步：" + "；".join(next_steps) + "。",
        f"注意：{note}",
    ])


def param_block(tool: str, field: str, expected: str, got: object,
                example: str | None = None) -> str:
    parts = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        parts.append(f"正确写法示例：{example}")
    parts.append("下一步：按上面的格式重新调用一次。")
    return "\n".join(parts)
