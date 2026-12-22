# -*- coding: utf-8 -*-
"""工具返回值的统一结构（和 week09 同一套约定，换作业不换契约）。

  ok          True/False   —— 是否拿到可用结果
  content     str          —— 给模型看的那段文字（就是下一步的提示词）
  data        dict         —— 给前端/评测看的结构化结果，不进上下文
  error_type  str|None     —— empty / param / exec_error / timeout 四态
  latency_ms  int          —— 工具自己掐表
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Result:
    ok: bool
    content: str
    data: dict = field(default_factory=dict)
    error_type: str | None = None
    latency_ms: int = 0

    def to_dict(self) -> dict:
        return {"ok": self.ok, "content": self.content, "data": self.data,
                "error_type": self.error_type, "latency_ms": self.latency_ms}


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def ok(content: str, t0: float, data: dict | None = None) -> Result:
    return Result(True, content, data or {}, None, _ms(t0))


def empty(content: str, t0: float, data: dict | None = None) -> Result:
    return Result(False, content, data or {}, "empty", _ms(t0))


def fail(content: str, t0: float, data: dict | None = None) -> Result:
    return Result(False, content, data or {}, "exec_error", _ms(t0))
