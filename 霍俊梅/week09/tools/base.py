"""所有 tool 的统一返回结构。

成功和失败共用同一个结构，ReAct 主循环不需要为每个 tool 写分支；
转成 OpenAI `tool` 角色消息时由 to_tool_message() 一步完成。
"""

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    tool: str
    ok: bool = True
    result: Any = None
    error: str | None = None
    elapsed_ms: int = 0

    @classmethod
    def success(cls, tool: str, result: Any, elapsed_ms: int = 0) -> "ToolResult":
        return cls(tool=tool, ok=True, result=result, elapsed_ms=elapsed_ms)

    @classmethod
    def failure(cls, tool: str, error: str, elapsed_ms: int = 0) -> "ToolResult":
        return cls(tool=tool, ok=False, error=error, elapsed_ms=elapsed_ms)

    def to_tool_message(self, tool_call_id: str) -> dict:
        """转成 messages 里 role=tool 的消息，直接塞回对话历史。"""
        payload: dict[str, Any] = {"ok": self.ok}
        if self.ok:
            payload["result"] = self.result
        else:
            payload["error"] = self.error
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": json.dumps(payload, ensure_ascii=False, default=str),
        }


if __name__ == "__main__":
    r = ToolResult.success("compare_texts", {"score": 0.87}, elapsed_ms=12)
    print(r)
    print(r.to_tool_message("call_abc123"))
    print(ToolResult.failure("compare_texts", "ckpt not found").to_tool_message("call_def456"))
