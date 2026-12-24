"""工具定义与执行。

模型通过 function calling 调用这里的工具：读文件、写文件、执行命令、列目录。
所有工具统一返回字符串，便于直接作为 role=tool 的消息内容。
"""

import json
import subprocess
from pathlib import Path

from config import COMMAND_TIMEOUT, MAX_OUTPUT_CHARS, PROJECT_DIR
from skill_registry import Skill, describe, render_body

# 由 agent.py 在启动时注入
_SKILLS: dict[str, Skill] = {}


def set_skills(skills: dict[str, Skill]) -> None:
    """注入已加载的 skill 注册表"""
    global _SKILLS
    _SKILLS = skills


TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "加载指定 skill 的完整说明（SKILL.md 正文）与资源清单。当用户请求命中某个 skill 时必须先调用它，再按其流程执行。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "skill 名称"}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文件文本，用于查看参考文档、数据文件、源码等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件绝对路径，或相对项目根目录的路径"},
                    "offset": {"type": "integer", "description": "起始行号，从 1 开始，默认 1"},
                    "limit": {"type": "integer", "description": "最多读取多少行，默认全部"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "写入文件（父目录不存在时自动创建），用于产出 HTML、SVG、JSON 等文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件绝对路径，或相对项目根目录的路径"},
                    "content": {"type": "string", "description": "文件完整内容"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "执行 shell 命令（Windows 下为 cmd），返回退出码与标准输出/错误输出。命令中的路径一律用绝对路径并加双引号。",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "待执行的命令"},
                    "cwd": {"type": "string", "description": "工作目录，默认项目根目录"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "列出目录下的条目，用于查看目录结构。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目录绝对路径，或相对项目根目录的路径"},
                },
                "required": ["path"],
            },
        },
    },
]


def resolve_path(raw: str) -> Path:
    """相对路径按项目根目录解析"""
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_DIR / path


def clip(text: str) -> str:
    """截断过长输出，避免撑爆上下文"""
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS] + "\n...（输出已截断）"
    return text


def tool_load_skill(name: str) -> str:
    skill = _SKILLS.get(name)
    if skill is None:
        available = "、".join(_SKILLS) or "无"
        return f"未找到 skill：{name}。可用 skill：{available}"
    print("------"*10,"读取skill")
    print(skill.body[:100],"...")
    print("------"*10,"读取skill结束")
    return (
        f"{describe(skill)}\n\n"
        f"以下是 {skill.name} 的完整说明，严格按它执行：\n\n"
        f"{render_body(skill)}"
    )


def tool_read_file(path: str, offset: int = 1, limit: int | None = None) -> str:
    file_path = resolve_path(path)
    if not file_path.is_file():
        return f"文件不存在：{file_path.as_posix()}"
    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, offset) - 1
    end = None if limit is None else start + max(1, limit)
    print("------"*10,"读取文件")
    print(lines[start][:100],"...")
    print("------"*10,"读取文件结束")
    return clip("\n".join(lines[start:end]))


def tool_write_file(path: str, content: str) -> str:
    file_path = resolve_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    print("------"*10,"文件写入")
    print(content[:100],"...")
    print("------"*10,"文件写入结束")
    return f"已写入：{file_path.as_posix()}（{len(content)} 字符）"


def tool_run_command(command: str, cwd: str = "") -> str:
    work_dir = resolve_path(cwd) if cwd else PROJECT_DIR
    if not work_dir.is_dir():
        return f"工作目录不存在：{work_dir.as_posix()}"
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return f"命令超时（{COMMAND_TIMEOUT}s）：{command}"

    parts = [f"exit_code: {proc.returncode}"]
    if proc.stdout.strip():
        parts.append(f"stdout:\n{clip(proc.stdout.strip())}")
    if proc.stderr.strip():
        parts.append(f"stderr:\n{clip(proc.stderr.strip())}")
    output = "\n".join(parts)
    # 命令输出只在消息里回流给模型，终端上看不到，这里同步打印一份
    print("------"*10,"命令行输出")
    print(output)
    print("------"*10,"命令行输出结束")
    return output


def tool_list_dir(path: str) -> str:
    dir_path = resolve_path(path)
    if not dir_path.is_dir():
        return f"目录不存在：{dir_path.as_posix()}"
    items = [f"{e.name}/" if e.is_dir() else e.name for e in sorted(dir_path.iterdir())]
    print("------"*10,"读取子目录")
    print("\n".join(items),"...")
    print("------"*10,"读取子目录结束")
    return clip("\n".join(items) if items else "（空目录）")


TOOL_IMPL = {
    "load_skill": tool_load_skill,
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "run_command": tool_run_command,
    "list_dir": tool_list_dir,
}


def parse_arguments(raw: str) -> dict:
    """解析模型给出的 arguments 字符串。

    非法 JSON 返回空字典：让 dispatch 以"参数有误"的文本回复模型，由模型自行修正重试，
    这样 tool_calls 与 tool 消息始终成对，不会污染对话历史。
    """
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


def dispatch(name: str, arguments: dict) -> str:
    """按工具名执行，返回给模型的文本结果"""
    func = TOOL_IMPL.get(name)
    if func is None:
        return f"未知工具：{name}。可用工具：{'、'.join(TOOL_IMPL)}"
    try:
        return func(**arguments)
    except TypeError as exc:
        return f"工具 {name} 参数有误：{exc}"
    except Exception as exc:  # 工具异常不外抛，转成文本让模型自行修正
        return f"工具 {name} 执行失败：{exc}"
