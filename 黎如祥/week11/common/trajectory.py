# -*- coding: utf-8 -*-
"""
统一的 Agent 执行轨迹与上下文账本数据结构（沿用第 11 周课堂设计）。
"""

from dataclasses import asdict, dataclass, field
from typing import Any

ERROR_TYPES = ("exec_error", "empty", "timeout")


@dataclass
class Step:
    """一次「模型决策 → 工具执行 → 拿到观察」的完整往返。"""

    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Trajectory:
    """一次完整问答的执行轨迹（含技能激活记录与每轮上下文账本）。"""

    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)
    skill_events: list[dict[str, Any]] = field(default_factory=list)
    context_rounds: list[dict[str, Any]] = field(default_factory=list)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": self.step_count,
            "error_count": self.error_count,
            "skill_events": self.skill_events,
            "context_rounds": self.context_rounds,
        }
