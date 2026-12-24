"""写文件工具：把内容写到指定输出目录内，拒绝越界和静默覆盖。

路径只能落在 base_dir（默认 outputs/，可用 AGENT_OUTPUT_DIR 覆盖）之下；
覆盖已有文件必须显式传 overwrite=true。
"""

import json
import time
from pathlib import Path

from .base import ToolResult


def write_file(
    path: str,
    content: str,
    overwrite: bool = False,
    base_dir: str | Path = "outputs",
) -> ToolResult:
    start = time.perf_counter()

    def _fail(msg: str) -> ToolResult:
        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolResult.failure("write_file", msg, elapsed_ms=elapsed)

    if not path or not path.strip():
        return _fail("path 不能为空")

    base = Path(base_dir).resolve()
    target = (base / path).resolve()
    if not target.is_relative_to(base) or target == base:
        return _fail(f"只能写到输出目录内（{base}），不能越界: {path}")
    if target.is_dir():
        return _fail(f"目标是目录，不能写入: {path}")
    if target.exists() and not overwrite:
        return _fail(f"文件已存在: {target}（需要覆盖请传 overwrite=true）")

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as e:
        return _fail(f"写入失败: {type(e).__name__}: {e}")

    elapsed = int((time.perf_counter() - start) * 1000)
    payload = json.dumps(
        {"path": str(target), "bytes": target.stat().st_size}, ensure_ascii=False
    )
    return ToolResult.success("write_file", payload, elapsed_ms=elapsed)


TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": (
            "把文本内容写入输出目录下的文件（相对路径，自动创建父目录）。"
            "只能写到输出目录内；目标已存在时默认失败，需要覆盖时传 overwrite=true。"
            "返回写入的完整路径和字节数。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对输出目录的文件路径，如 summary.md 或 notes/2026-12-24.md",
                },
                "content": {
                    "type": "string",
                    "description": "要写入的完整文本内容（覆盖写，不是追加）",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "目标文件已存在时是否允许覆盖，默认 false",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
}
