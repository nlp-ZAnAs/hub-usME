"""工具定义与执行。

模型通过 function calling 调用这里的工具：读文件、写文件、执行命令、列目录。
所有工具统一返回字符串，便于直接作为 role=tool 的消息内容。
"""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from config import (
    COMMAND_TIMEOUT,
    MAX_OUTPUT_CHARS,
    MAX_PARALLEL_TOOLS,
    PROJECT_DIR,
    WEB_EXTRACT_MAX_URLS,
    WEB_EXTRACT_RAW_CHARS,
    WEB_SEARCH_ANSWER_CHARS,
    WEB_SEARCH_MAX_RESULTS,
    WEB_SEARCH_RAW_CHARS,
    WEB_SEARCH_SEARCH_DEPTH,
    WEB_SEARCH_SNIPPET_CHARS,
    get_tavily_client,
)
from console import emit_detail
from skill_registry import Skill, describe, render_body
from subagent import ROLES, run_subagent

# 可并发执行的工具：多个子 agent 同时跑，耗时从相加变成取最长
PARALLEL_TOOLS = {"spawn_subagent"}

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
            "name": "web_search",
            "description": "调用 Tavily 在互联网上搜索网页，返回标题、链接、摘要与相关度。需要最新资料、查找文档/官网/新闻，或核实事实时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词或自然语言问题"},
                    "max_results": {"type": "integer", "description": "返回结果条数，默认 5"},
                    "search_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "description": "检索深度，默认 basic；结果不够准确时用 advanced",
                    },
                    "include_raw_content": {
                        "type": "boolean",
                        "description": "是否带回页面原始正文，默认 false；需要细读页面内容时置为 true",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_subagent",
            "description": "派发一个子 agent 独立完成一项任务，返回它的结论。子 agent 有独立上下文与工具白名单，不能再创建子 agent；一次任务最多派发 3 个。只在任务能拆成彼此独立的子任务时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "enum": list(ROLES),
                        "description": "子 agent 角色：researcher 调研、coder 实现、reviewer 审查",
                    },
                    "task": {
                        "type": "string",
                        "description": "任务描述：目标、背景上下文、期望的输出格式",
                    },
                    "name": {
                        "type": "string",
                        "description": "给这个子 agent 起的短名，如「上海调研」，用于终端日志区分；不填则用角色名",
                    },
                },
                "required": ["role", "task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_extract",
            "description": "抓取网页正文内容（Tavily extract）。搜索结果只有标题和链接、需要读网页原文时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "urls": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要抓取的网页 URL 列表",
                    },
                    "extract_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "description": "提取深度，默认 basic；需要完整正文时用 advanced",
                    },
                },
                "required": ["urls"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "查看运行机器的当前本地日期与时间（精确到秒，含星期与时区偏移）。需要判断现在几点、今天几号或信息是否过期时使用。",
            "parameters": {
                "type": "object",
                "properties": {},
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
    emit_detail("------"*10,"读取skill")
    emit_detail(skill.body[:100],"...")
    emit_detail("------"*10,"读取skill结束")
    return (
        f"{describe(skill)}\n\n"
        f"以下是 {skill.name} 的完整说明，严格按它执行：\n\n"
        f"{render_body(skill)}"
    )


def tool_read_file(path: str, offset: int = 1, limit: int | None = None) -> str:
    # 网页链接不是本地文件：直接拦截，避免拼出 https:/... 这类怪路径
    if path.lstrip().startswith(("http://", "https://")):
        return f"这是网页链接，请用 web_extract 抓取正文：{path}"
    file_path = resolve_path(path)
    if not file_path.is_file():
        return f"文件不存在：{file_path.as_posix()}"
    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, offset) - 1
    end = None if limit is None else start + max(1, limit)
    emit_detail("------"*10,"读取文件")
    emit_detail(lines[start][:100],"...")
    emit_detail("------"*10,"读取文件结束")
    return clip("\n".join(lines[start:end]))


def tool_write_file(path: str, content: str) -> str:
    file_path = resolve_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    emit_detail("------"*10,"文件写入")
    emit_detail(content[:100],"...")
    emit_detail("------"*10,"文件写入结束")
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
    emit_detail("------"*10,"命令行输出")
    emit_detail(output)
    emit_detail("------"*10,"命令行输出结束")
    return output


def tool_list_dir(path: str) -> str:
    dir_path = resolve_path(path)
    if not dir_path.is_dir():
        return f"目录不存在：{dir_path.as_posix()}"
    items = [f"{e.name}/" if e.is_dir() else e.name for e in sorted(dir_path.iterdir())]
    emit_detail("------"*10,"读取子目录")
    emit_detail("\n".join(items),"...")
    emit_detail("------"*10,"读取子目录结束")
    return clip("\n".join(items) if items else "（空目录）")


def tool_web_search(
    query: str,
    max_results: int = WEB_SEARCH_MAX_RESULTS,
    search_depth: str = WEB_SEARCH_SEARCH_DEPTH,
    include_raw_content: bool = False,
) -> str:
    """通过 Tavily 搜索网页，返回标题、链接、摘要与相关度"""
    client = get_tavily_client()
    response = client.search(
        query=query,
        search_depth=search_depth,
        max_results=min(max(1, int(max_results)), WEB_SEARCH_MAX_RESULTS),
        include_raw_content=include_raw_content,
    )

    lines = [f"搜索词：{query}"]
    answer = (response.get("answer") or "").strip()[:WEB_SEARCH_ANSWER_CHARS]
    if answer:
        lines += ["", f"Tavily 综合答案：{answer}"]

    # 返回给模型的内容要瘦身：条数、摘要、正文都有上限，避免上下文被噪音淹没
    results = (response.get("results") or [])[:WEB_SEARCH_MAX_RESULTS]
    if not results:
        lines += ["", "（无搜索结果）"]
    for index, item in enumerate(results, start=1):
        lines += [
            "",
            f"{index}. {item.get('title') or '(无标题)'}",
            f"   链接：{item.get('url', '')}",
            f"   相关度：{item.get('score', '')}",
            f"   摘要：{(item.get('content') or '')[:WEB_SEARCH_SNIPPET_CHARS]}",
        ]
        raw_content = (item.get("raw_content") or "")[:WEB_SEARCH_RAW_CHARS]
        if raw_content:
            lines.append(f"   正文：{raw_content}")

    output = "\n".join(lines)
    emit_detail("------" * 10, "网页搜索")
    emit_detail(output)
    emit_detail("------" * 10, "网页搜索结束")
    return clip(output)


def tool_web_extract(urls: list[str], extract_depth: str = "basic") -> str:
    """抓取网页正文（Tavily extract）"""
    client = get_tavily_client()
    if isinstance(urls, str):  # 模型偶尔会把单个 URL 传成字符串
        urls = [urls]
    targets = [url for url in urls if url][:WEB_EXTRACT_MAX_URLS]

    response = client.extract(urls=targets, extract_depth=extract_depth, format="text")

    lines = [f"抓取网页：{len(targets)} 个"]
    for item in response.get("results") or []:
        raw = (item.get("raw_content") or "")[:WEB_EXTRACT_RAW_CHARS]
        lines += ["", item.get("url", ""), f"   正文：{raw}"]
    for item in response.get("failed_results") or []:
        lines += ["", f"抓取失败：{item.get('url', '')} - {item.get('error', '未知错误')}"]
    if not (response.get("results") or response.get("failed_results")):
        lines += ["", "（无抓取结果）"]

    output = "\n".join(lines)
    emit_detail("------" * 10, "网页抓取")
    emit_detail(output)
    emit_detail("------" * 10, "网页抓取结束")
    return clip(output)


def tool_current_time() -> str:
    """返回运行机器的当前本地时间"""
    now = datetime.now().astimezone()
    weekday = "星期" + "一二三四五六日"[now.weekday()]
    output = "\n".join(
        [
            f"当前时间：{now.strftime('%Y-%m-%d %H:%M:%S %z')}",
            f"星期：{weekday}",
            f"ISO 8601：{now.isoformat()}",
        ]
    )
    emit_detail("------" * 10, "当前时间")
    emit_detail(output)
    emit_detail("------" * 10, "当前时间结束")
    return output


def tool_spawn_subagent(role: str, task: str, name: str = "") -> str:
    """派发子 agent 独立完成任务，返回它的结论"""
    return run_subagent(role, task, name)


TOOL_IMPL = {
    "load_skill": tool_load_skill,
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "run_command": tool_run_command,
    "list_dir": tool_list_dir,
    "web_search": tool_web_search,
    "web_extract": tool_web_extract,
    "current_time": tool_current_time,
    "spawn_subagent": tool_spawn_subagent,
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


def call_tool(name: str, raw_arguments: str) -> str:
    """执行一次工具调用：参数是模型给出的 JSON 字符串"""
    return dispatch(name, parse_arguments(raw_arguments))


def call_tools(calls: list[dict]) -> list[str]:
    """执行一轮里的多个工具调用。

    可并发工具（spawn_subagent）用线程池同时跑，其余工具按原顺序串行执行；
    返回结果与 calls 一一对应，顺序不变。
    """
    results: dict[str, str] = {}
    parallel_calls: list[dict] = []

    for call in calls:
        name = call["function"]["name"]
        if name in PARALLEL_TOOLS:
            parallel_calls.append(call)
        else:
            results[call["id"]] = call_tool(name, call["function"]["arguments"])

    if parallel_calls:
        with ThreadPoolExecutor(max_workers=min(len(parallel_calls), MAX_PARALLEL_TOOLS)) as pool:
            futures = {
                pool.submit(call_tool, call["function"]["name"], call["function"]["arguments"]): call
                for call in parallel_calls
            }
            for future in as_completed(futures):
                call = futures[future]
                results[call["id"]] = future.result()

    return [results[call["id"]] for call in calls]
