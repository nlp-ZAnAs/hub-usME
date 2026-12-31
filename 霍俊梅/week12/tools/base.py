"""所有 tool 的统一返回结构。

成功和失败共用同一个结构，ReAct 主循环不需要为每个 tool 写分支；
转成 OpenAI `tool` 角色消息时由 to_tool_message() 一步完成。
"""

import json
from dataclasses import dataclass
from typing import Any

from openai.types.responses import ResponseInputItemParam


@dataclass
class ToolResult:
    tool: str
    ok: bool = True
    result: str = ""
    error: str | None = None
    elapsed_ms: int = 0

    @classmethod
    def success(cls, tool: str, result: Any, elapsed_ms: int = 0) -> "ToolResult":
        return cls(tool=tool, ok=True, result=result, elapsed_ms=elapsed_ms)

    @classmethod
    def failure(cls, tool: str, error: str, elapsed_ms: int = 0) -> "ToolResult":
        return cls(tool=tool, ok=False, error=error, elapsed_ms=elapsed_ms)

    def to_tool_message(self, tool_call_id: str) -> ResponseInputItemParam:
        """转成 Responses API 的 function_call_output item，直接塞回对话历史。"""
        if self.ok:
            payload = self.result
        else:
            payload = self.error or ""
        return {
            "type": "function_call_output",
            "call_id": tool_call_id,
            "output": payload,
        }


if __name__ == "__main__":
    r = ToolResult.success("compare_texts", {"score": 0.87}, elapsed_ms=12)
    print(r)
    print(r.to_tool_message("call_abc123"))
    print(ToolResult.failure("compare_texts", "ckpt not found").to_tool_message("call_def456"))
