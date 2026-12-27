# -*- coding: utf-8 -*-
"""
工具注册表（区分通用只读工具与技能渐进加载工具，便于做 with_skill vs no_skill 公平对照）。
"""

from typing import Any

from . import skill_tools

TOOL_IMPLS = {
    "load_skill": skill_tools.load_skill,
    "read_skill_reference": skill_tools.read_skill_reference,
    "run_skill_script": skill_tools.run_skill_script,
    "list_homework_weeks": skill_tools.list_homework_weeks,
    "read_homework_file": skill_tools.read_homework_file,
}

SKILL_TOOL_NAMES = ("load_skill", "read_skill_reference", "run_skill_script")
BASE_TOOL_NAMES = ("list_homework_weeks", "read_homework_file")

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": (
                "【渐进式披露 Level 2】按需加载指定技能的 SKILL.md 完整流程、红线与输出格式。"
                "当系统提示词中的技能索引显示某个技能适用于当前问题、且正文尚未展开时调用。"
                "不要对无关问题调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {
                        "type": "string",
                        "description": "技能名称（来自技能索引），例如 'homework_reviewer'。",
                    }
                },
                "required": ["skill_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill_reference",
            "description": (
                "【渐进式披露 Level 3】按需读取已加载技能 references/ 目录下的细则文档或检查表。"
                "只在 SKILL.md 正文指引需要查阅某份细则时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string", "description": "技能名称，如 'homework_reviewer'。"},
                    "filename": {"type": "string", "description": "references/ 下的文件名，如 'repo_rules.md' 或 'review_rubric.md'。"},
                },
                "required": ["skill_name", "filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_skill_script",
            "description": (
                "【渐进式披露 Level 3】执行技能自带 scripts/ 目录下的确定性自动化脚本（如红线体检与 AST 结构分析）。"
                "把机械检查交给脚本，不要靠肉眼猜测目录文件。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string", "description": "技能名称，如 'homework_reviewer'。"},
                    "script_name": {"type": "string", "description": "scripts/ 下的 .py 脚本名，如 'audit_homework.py'。"},
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "传给脚本的命令行参数列表，例如 ['week10']。",
                    },
                },
                "required": ["skill_name", "script_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_homework_weeks",
            "description": "只读列出个人目录下所有周次作业文件夹（week01~week11）及其顶层文件名。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_homework_file",
            "description": (
                "只读查看某周作业目录下的指定代码或 Markdown 文件片段（带行号）。"
                "用于核对核心实现细节，严禁读取 .env 或二进制权重文件。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "week": {"type": "string", "description": "周次文件夹名，例如 'week10'。"},
                    "rel_path": {"type": "string", "description": "相对周次目录的文件路径，例如 'main.py' 或 'tools/web_fetch.py'。"},
                    "start_line": {"type": "integer", "description": "起始行号（1-based，默认 1）。"},
                    "end_line": {"type": "integer", "description": "结束行号（默认 120，单次最多 180 行）。"},
                },
                "required": ["week", "rel_path"],
            },
        },
    },
]


def get_specs(names: tuple[str, ...] | list[str] | None = None) -> list[dict[str, Any]]:
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """安全分发工具调用，永不向外抛未捕获异常。"""
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {
            "ok": False,
            "content": f"工具调用失败：不存在名为 '{name}' 的工具。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    if not isinstance(args, dict):
        return {
            "ok": False,
            "content": f"工具参数错误：期望 JSON 对象，实际收到 {type(args).__name__}。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    try:
        return impl(**args)
    except TypeError as e:
        return {
            "ok": False,
            "content": f"工具 '{name}' 参数不匹配：{e}。请核对工具 schema 后重试。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "content": f"工具 '{name}' 执行异常（{type(e).__name__}: {e}）。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
