# -*- coding: utf-8 -*-
"""
轻量 ContextManager 与上下文五块账本（对齐第 11 周课堂 harness/context.py）。

职责：
  1. 逐轮统计 system / tools / skill_index / skill_body / history 五块各自占用的估算 token；
  2. 将「索引常驻、正文按需、引用/脚本延后」的渐进式披露开销可视化；
  3. 超过预算水位时按「合法消息原子块」压缩最早的旧工具轮次（assistant tool_calls 与其 tool 结果同进同退，永不丢弃用户原话）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

from skills.registry import estimate_tokens


@dataclass
class ContextLedger:
    """单次模型调用的上下文账本。"""

    round_no: int
    budget: int
    system_tokens: int = 0
    tools_tokens: int = 0
    skill_index_tokens: int = 0
    skill_body_tokens: int = 0
    history_tokens: int = 0
    total_tokens: int = 0
    utilization_pct: float = 0.0
    compacted: bool = False
    actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _msg_tokens(msg: dict[str, Any]) -> int:
    text = msg.get("content") or ""
    extra = json.dumps(msg["tool_calls"], ensure_ascii=False) if msg.get("tool_calls") else ""
    return estimate_tokens(text) + estimate_tokens(extra) + 6


def _group_atomic_blocks(history: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """将历史消息切分为不可拆分的原子块，保证压缩后消息序列对 OpenAI API 仍然合法。"""
    blocks: list[list[dict[str, Any]]] = []
    i = 0
    n = len(history)
    while i < n:
        msg = history[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            i += 1
            while i < n and history[i].get("role") == "tool":
                group.append(history[i])
                i += 1
            blocks.append(group)
        else:
            blocks.append([msg])
            i += 1
    return blocks


class ContextManager:
    """负责每轮组装 messages、核算五块 token，并在超预算时做合法压缩。"""

    def __init__(self, budget: int = 32_000, compact_ratio: float = 0.85):
        self.budget = budget
        self.compact_ratio = compact_ratio

    def build(
        self,
        *,
        round_no: int,
        system_base: str,
        tools: list[dict[str, Any]],
        skill_index: str,
        skill_body: str,
        history: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], ContextLedger]:
        sys_parts = [system_base]
        if skill_index:
            sys_parts.append(skill_index)
        if skill_body:
            sys_parts.append(skill_body)
        full_system = "\n\n".join(sys_parts)

        system_tok = estimate_tokens(system_base)
        tools_tok = estimate_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0
        skill_idx_tok = estimate_tokens(skill_index)
        skill_body_tok = estimate_tokens(skill_body)
        fixed_tok = system_tok + tools_tok + skill_idx_tok + skill_body_tok

        blocks = _group_atomic_blocks(history)
        actions: list[str] = []
        compacted = False
        limit = int(self.budget * self.compact_ratio)

        # 保留第 0 块（用户原话）和最后 1 块（最新工具观察），超预算时优先丢弃最早的中间工具块
        while len(blocks) > 2:
            hist_tok = sum(_msg_tokens(m) for blk in blocks for m in blk)
            if fixed_tok + hist_tok <= limit:
                break
            dropped = blocks.pop(1)
            dropped_tok = sum(_msg_tokens(m) for m in dropped)
            compacted = True
            actions.append(f"丢弃早期工具原子块（{len(dropped)} 条消息，释放约 {dropped_tok} tokens）")

        kept_history = [m for blk in blocks for m in blk]
        hist_tok = sum(_msg_tokens(m) for m in kept_history)
        total_tok = fixed_tok + hist_tok

        ledger = ContextLedger(
            round_no=round_no,
            budget=self.budget,
            system_tokens=system_tok,
            tools_tokens=tools_tok,
            skill_index_tokens=skill_idx_tok,
            skill_body_tokens=skill_body_tok,
            history_tokens=hist_tok,
            total_tokens=total_tok,
            utilization_pct=round(total_tok / self.budget * 100, 1) if self.budget else 0.0,
            compacted=compacted,
            actions=actions,
        )
        messages = [{"role": "system", "content": full_system}, *kept_history]
        return messages, ledger
