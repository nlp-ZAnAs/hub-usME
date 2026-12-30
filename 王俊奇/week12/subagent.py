"""子 Agent：独立上下文的一次性任务执行器。

父 agent 通过 spawn_subagent 工具派发任务；子 agent 拥有独立的对话历史与
工具白名单，执行完只回传最终结论，不污染父 agent 的上下文。

两条硬约束在这里落地：
- 一次任务最多派发 MAX_SUBAGENTS_PER_TASK 个子 agent；
- 子 agent 的工具白名单里没有 spawn_subagent，递归在机制上不可能发生。
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import threading

from config import MAX_PARALLEL_TOOLS, READ_ONLY_TOOLS
from console import emit, is_quiet, set_quiet
from llm import CYAN, RESET, chat
from prompts import build_subagent_prompt

MAX_SUBAGENTS_PER_TASK = 3         # 一次任务（一次用户提问）内最多派发的子 agent 数
SUBAGENT_MAX_ROUNDS = 8            # 单个子 agent 最多模型请求轮次
SUBAGENT_MAX_TOOL_CALLS = 10       # 单个子 agent 最多工具调用总次数（与模型请求轮次是两个独立上限）
SUBAGENT_RESULT_MAX_CHARS = 4000   # 回传给父 agent 的结论最大字符数
SUBAGENT_PRINT_MAX_CHARS = 300     # 结论打印到终端的最大字符数
SUBAGENT_TRACE_MAX = 20            # 保留最近多少条工具调用记录（异常时回传）

BUDGET_LOCK = threading.Lock()     # 配额检查与递增必须原子化


@dataclass(frozen=True)
class Role:
    """子 agent 角色：职责 + 工具白名单"""

    name: str
    description: str
    tools: tuple[str, ...]
    prompt: str


ROLES: dict[str, Role] = {
    "researcher": Role(
        name="researcher",
        description="资料调研：联网检索与阅读本地文档，输出带来源的事实与要点，只读不改文件。",
        tools=("web_search", "web_extract", "read_file", "list_dir", "current_time"),
        prompt=(
            "负责资料调研：检索网页、阅读本地文档，输出带来源链接的事实与要点，不做实现。\n"
            "搜索纪律：目标 4 次以内搜索，找到能支撑结论的信息就停手；"
            "优先用精确关键词（对象+日期+事件），结果够用就别再宽搜；"
            "默认用 basic 深度，只有结果明显不足（少于 3 条有效结果）时才升 advanced；"
            "网页正文用 web_extract 抓取，read_file 只用于本地文件路径；"
            "注意核对结果里的发布日期，别把旧页面当成今天的新鲜事。"
        ),
    ),
    "coder": Role(
        name="coder",
        description="实现改动：写代码、改文件、执行命令，输出改了什么与文件路径。",
        tools=("read_file", "write_file", "run_command", "list_dir", "current_time"),
        prompt="负责实现：按任务说明读写项目文件、执行命令验证，输出改了什么、文件路径与结果。",
    ),
    "reviewer": Role(
        name="reviewer",
        description="审查产出：只读检查已有结果是否符合要求，输出按严重程度排序的问题清单。",
        tools=("read_file", "list_dir", "current_time"),
        prompt="负责审查：检查已有产出是否满足任务说明与项目规范，输出问题清单（按严重程度排序）与结论。",
    ),
}

# 由 main.py 在启动时注入
_tool_specs: list[dict] = []
_tool_runner = None
_skills: dict = {}
_used = 0


def configure(tool_specs: list[dict], tool_runner, skills: dict) -> None:
    """注入工具 schema、工具执行入口与 skill 注册表"""
    global _tool_specs, _tool_runner, _skills
    _tool_specs = tool_specs
    _tool_runner = tool_runner
    _skills = skills


def reset_budget() -> None:
    """重置一次任务的子 agent 配额（新一轮用户提问开始时调用）"""
    global _used
    _used = 0


def remaining() -> int:
    """剩余可派发数量"""
    return max(0, MAX_SUBAGENTS_PER_TASK - _used)


def _run_one(call: dict) -> str:
    """在线程池里执行一个只读工具：继承调用线程的静音状态，避免并发时又刷出详细块"""
    quiet = is_quiet()
    set_quiet(quiet)
    try:
        return _tool_runner(call["function"]["name"], call["function"]["arguments"])
    finally:
        set_quiet(False)


def _run_calls(calls: list[dict]) -> list[str]:
    """执行一轮工具调用：只读工具并发，其余顺序；结果与 calls 一一对应"""
    if not calls:
        return []

    results: dict[str, str] = {}
    parallel_calls: list[dict] = []
    for call in calls:
        name = call["function"]["name"]
        if name in READ_ONLY_TOOLS:
            parallel_calls.append(call)
        else:
            results[call["id"]] = _tool_runner(name, call["function"]["arguments"])

    if parallel_calls:
        with ThreadPoolExecutor(max_workers=min(len(parallel_calls), MAX_PARALLEL_TOOLS)) as pool:
            futures = {pool.submit(_run_one, call): call for call in parallel_calls}
            for future in as_completed(futures):
                call = futures[future]
                try:
                    results[call["id"]] = future.result()
                except Exception as exc:  # 单个工具异常不影响同轮其他结果
                    results[call["id"]] = f"工具 {call['function']['name']} 执行失败：{exc}"

    return [results[call["id"]] for call in calls]


def _force_summary(messages: list[dict]) -> str:
    """达到工具调用上限后强制收尾：不带工具跑一次，让模型基于已有信息给出结论"""
    messages.append(
        {"role": "user", "content": "工具调用次数已达上限，请立即基于已有信息给出最终结论，不要再调用工具。"}
    )
    message = chat(messages, tools=None, verbose=False)
    return message.get("content", "")


def run_subagent(role_name: str, task: str, name: str = "") -> str:
    """在独立对话中执行任务，返回最终结论文本（失败时返回错误文本，不抛异常）"""
    global _used

    role = ROLES.get(role_name)
    if role is None:
        return f"未知子 agent 角色：{role_name}。可用角色：{'、'.join(ROLES)}"
    # 配额检查与递增必须原子化：并发派发时不能三个都看到 _used=0
    with BUDGET_LOCK:
        if _used >= MAX_SUBAGENTS_PER_TASK:
            return (
                f"本次任务已派发 {MAX_SUBAGENTS_PER_TASK} 个子 agent，达到上限，"
                "请基于已有结论自行完成剩余工作。"
            )
        _used += 1

    # 显示名：派发时指定的短名（如「上海调研」），没指定就用角色名
    display_name = name.strip() or role.name

    # 深度限制的硬实现：只暴露角色白名单里的工具，spawn_subagent 不在其中
    tools = [spec for spec in _tool_specs if spec["function"]["name"] in role.tools]
    messages = [
        {"role": "system", "content": build_subagent_prompt(role, _skills)},
        {"role": "user", "content": task},
    ]

    final = ""
    trace: list[str] = []
    tool_calls_used = 0
    try:
        # 子 agent 线程内抑制工具的详细输出，只留一行调用流水，避免并发下刷屏与交错
        set_quiet(True)
        for _ in range(SUBAGENT_MAX_ROUNDS):
            message = chat(messages, tools=tools, verbose=False)
            if message.get("content"):
                final = message["content"]
            messages.append(message)
            if not message.get("tool_calls"):
                break

            skipped: list[dict] = []
            executable: list[dict] = []
            for call in message["tool_calls"]:
                if tool_calls_used + len(executable) >= SUBAGENT_MAX_TOOL_CALLS:
                    skipped.append(call)  # 达到工具调用上限，剩余调用不执行
                    continue
                executable.append(call)
            tool_calls_used += len(executable)

            # 只读工具彼此独立，一轮里的多个调用并发执行
            results = _run_calls(executable)
            for call, result in zip(executable, results):
                tool_name = call["function"]["name"]
                args = call["function"]["arguments"]
                # 实时打印子 agent 的工具调用：父 agent 此刻阻塞等待，两边输出不会交错
                emit(f"{CYAN}[子agent:{display_name}]{RESET} {tool_name} {args[:100]} -> {result[:80]}")
                trace.append(f"[{display_name}] {tool_name} {args[:80]} -> {result[:120]}")
                del trace[:-SUBAGENT_TRACE_MAX]
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

            # 未执行的调用也要补 tool 消息，保证 tool_calls 与 tool 消息一一配对
            for call in skipped:
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": "已达工具调用上限，未执行。"}
                )
            if skipped:
                # 强制收尾：让它基于已有信息给出结论，不要再继续搜
                final = _force_summary(messages)
                break
        else:
            final = final or f"子 agent 达到模型请求轮次上限 {SUBAGENT_MAX_ROUNDS}，未产出结论。"
    except Exception as exc:
        detail = ("\n工具调用记录：\n" + "\n".join(trace)) if trace else ""
        return f"子 agent（{display_name}）执行失败：{exc}{detail}"
    finally:
        set_quiet(False)

    final = final.strip()
    if len(final) > SUBAGENT_RESULT_MAX_CHARS:
        final = final[:SUBAGENT_RESULT_MAX_CHARS] + "\n...（子 agent 结论已截断）"

    # 终端只展示前 300 字符，回传给父 agent 的仍是完整结论
    shown = final[:SUBAGENT_PRINT_MAX_CHARS]
    if len(final) > SUBAGENT_PRINT_MAX_CHARS:
        shown += "\n...（终端输出已截断）"
    emit("------" * 10, f"子 agent 完成：{display_name}")
    emit(shown)
    emit("------" * 10, "子 agent 结束")
    return f"子 agent（{display_name}）已完成，结论：\n{final}"
