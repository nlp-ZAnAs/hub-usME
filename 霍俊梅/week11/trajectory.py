"""ReAct 循环的轨迹（trajectory）结构。

沿用 week9-Agent与工具/code/common/trajectory.py 的形状：
  Step      = 一次「模型决策 → 工具执行 → 拿到观察」的完整往返
  Trajectory = 一次完整问答的所有 Step

统一成 dataclass 而不是散落的 print/日志，to_dict() 后可以直接落 JSON，
方便以后接评测脚本或前端渲染。
"""

from dataclasses import asdict, dataclass, field
from typing import Any

# 工具失败的三种类型（和参考实现保持一致），便于后续按类型统计
ERROR_TYPES = ("exec_error", "empty", "timeout")


@dataclass
class Step:
    """一次工具调用的完整往返。"""

    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """一次完整问答的轨迹。"""

    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": self.step_count,
            "error_count": self.error_count,
        }
