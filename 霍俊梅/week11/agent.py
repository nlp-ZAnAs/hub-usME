import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm_client
import skills
from trajectory import Step, Trajectory

from tools import web_search, write_file
from tools.base import ToolResult

try:  # .env 可选：装了 python-dotenv 就自动加载；没装就用 shell 导出的变量
    from dotenv import load_dotenv

    load_dotenv(".env")
except ImportError:
    pass

DEFAULT_MAX_STEPS = 10

SKILLS_DIR = os.getenv("SKILLS_DIR", "skills")
OUTPUT_DIR = os.getenv("AGENT_OUTPUT_DIR", "outputs")

TOOL_SPECS = {
    "web_search": web_search.TOOL_SPEC,
    "load_skill": skills.TOOL_SPEC,
    "run_skill_script": skills.RUN_SCRIPT_TOOL_SPEC,
    "write_file": write_file.TOOL_SPEC,
}
HANDLERS = {
    "web_search": lambda args: web_search.web_search(
        query=args["query"],
        count=args.get("count", 5),
        ori_question=args.get("ori_question"),
    ),
    "load_skill": lambda args: skills.load_skill(args["name"], SKILLS_DIR),
    "run_skill_script": lambda args: skills.run_skill_script(
        args["name"], args["script"], args.get("args"), skills_dir=SKILLS_DIR
    ),
    "write_file": lambda args: write_file.write_file(
        args["path"],
        args["content"],
        overwrite=args.get("overwrite", False),
        base_dir=OUTPUT_DIR,
    ),
}


def resolve_enabled_tools(spec: str) -> list[str]:
    """把 --tools 的值解析成工具名列表；none 表示不提供任何工具（纯 LLM 基线）。"""
    if spec.strip().lower() == "none":
        return []
    names = [n.strip() for n in spec.split(",") if n.strip()]
    unknown = [n for n in names if n not in TOOL_SPECS]
    if unknown:
        raise llm_client.LLMConfigError(
            f"未知工具: {unknown}，可选: {', '.join(TOOL_SPECS)} 或 none"
        )
    return names


def validate_config(enabled_tools: list[str]) -> None:
    """启动时校验，快速失败。只校验已启用工具所需的配置。"""
    if "web_search" in enabled_tools and not os.getenv("DEEPSEEK_API_KEY"):
        raise llm_client.LLMConfigError("DEEPSEEK_API_KEY 未设置")


def react(
    prompt: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    enabled_tools: list[str] | None = None,
    history: list[dict] | None = None,
) -> tuple[str | None, Trajectory]:
    """ReAct 主循环：模型决定调用工具 → 执行 → 结果回填 → 直到给出最终回答。

    enabled_tools 为 None 时启用全部工具；空列表表示不提供工具。
    history 为跨轮对话历史，传入时原地追加本轮所有消息（user/assistant/tool）。
    返回 (最终回答, 轨迹)。最终回答为 None 表示步数用尽仍未收敛。
    """
    enabled = set(TOOL_SPECS) if enabled_tools is None else set(enabled_tools)
    tools = [spec for name, spec in TOOL_SPECS.items() if name in enabled]
    # 本轮可执行集合在 run 开始时固化，run_tool_call 只读这个闭包，不存在漏传绕过的路径
    handlers = {name: HANDLERS[name] for name in enabled}

    def run_tool_call(call) -> tuple[str, dict, ToolResult]:
        """单次 tool_call 的完整处理：解析参数（协议层）→ 查找并执行 handler（执行层）。

        并发时在 worker 线程执行，只读闭包和 handler；永远返回 ToolResult，失败不打断循环。
        """
        name = call.function.name
        # —— 协议层：模型输出的 arguments 是 raw string ——
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError as e:
            args = {"raw": call.function.arguments}
            return name, args, ToolResult.failure(name, f"参数不是合法 JSON: {e}")
        if not isinstance(args, dict):
            args = {"raw": call.function.arguments}
            return name, args, ToolResult.failure(name, "参数必须是 JSON 对象")

        # —— 执行层：查本轮 handler 表并执行 ——
        handler = handlers.get(name)
        if handler is None:
            available = ", ".join(handlers) or "无"
            return name, args, ToolResult.failure(name, f"没有名为 {name} 的工具，可用: {available}")
        try:
            return name, args, handler(args)
        except Exception as e:  # 兜底：单个工具失败不影响整条 ReAct 循环
            return name, args, ToolResult.failure(name, f"{type(e).__name__}: {e}")

    start = time.perf_counter()
    messages = history if history is not None else []
    messages.append({"role": "user", "content": prompt})
    usage_total = {"prompt": 0, "completion": 0}
    trajectory = Trajectory(question=prompt, mode="react")

    for step in range(1, max_steps + 1):
        message, usage = llm_client.chat(messages=messages, tools=tools)
        usage_total["prompt"] += usage["prompt"]
        usage_total["completion"] += usage["completion"]

        tool_calls = message.tool_calls or []

        if not tool_calls:  # 没有工具调用 → 这就是最终回答
            content = message.content or ""
            messages.append({"role": "assistant", "content": content})

            trajectory.final_answer = content
            trajectory.total_tokens = usage_total
            trajectory.total_ms = int((time.perf_counter() - start) * 1000)
            return content, trajectory

        # 显式构造 assistant 消息，避免把 SDK 特有字段回传给各家网关
        assistant_msg: dict = {"role": "assistant", "content": message.content}
        assistant_msg["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in tool_calls
        ]
        messages.append(assistant_msg)

        # 同一轮的多个 tool_call 互不依赖，并发执行。
        # pool.map 按提交顺序返回结果（与 tool_calls 原序一致），
        # 回填顺序不依赖完成顺序，兼容按位置校验 tool 消息的网关。
        with ThreadPoolExecutor(max_workers=len(tool_calls)) as pool:
            outcomes = list(pool.map(run_tool_call, tool_calls))

        for idx, (call, (name, args, result)) in enumerate(zip(tool_calls, outcomes)):
            tool_message = result.to_tool_message(call.id)
            messages.append(tool_message)

            trajectory.add(Step(
                step=step,
                thought=message.content or "",
                tool=name,
                args=args,
                observation=tool_message["content"],
                ok=result.ok,
                error_type=None if result.ok else "exec_error",
                latency_ms=result.elapsed_ms,
                # 一轮模型调用可能触发多个工具，usage 只记在该轮第一条 Step 上
                tokens=usage if idx == 0 else {},
            ))

    print(f"达到最大步数 {max_steps}，未得到最终回答。")
    print(f"[usage] prompt={usage_total['prompt']} completion={usage_total['completion']}")
    trajectory.total_tokens = usage_total
    trajectory.total_ms = int((time.perf_counter() - start) * 1000)
    return None, trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="agent for TBD")
    parser.add_argument("-p", "--prompt", help="单轮模式的问题；不传则进入交互式多轮对话")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--trace", action="store_true", help="打印本次 ReAct 轨迹 JSON")
    parser.add_argument(
        "--tools",
        default=",".join(TOOL_SPECS),
        help=f"启用的工具，逗号分隔，可选: {', '.join(TOOL_SPECS)}；传 none 关闭所有工具（纯 LLM 基线）",
    )

    args = parser.parse_args()
    return args


def build_initial_history(enabled_tools: list[str]) -> list[dict]:
    """构造初始对话历史：启用 load_skill 时把 skill 索引写进 system prompt。"""
    history: list[dict] = []
    if "load_skill" in enabled_tools:
        system_prompt = skills.build_system_prompt(skills.load_skills(SKILLS_DIR))
        if system_prompt:
            history.append({"role": "system", "content": system_prompt})
    return history


TRACE_DIR = Path("/tmp")


def dump_trace(trajectory: Trajectory, tag: str = "") -> Path:
    """把轨迹 JSON 写到 /tmp/agent-trace-<时间>-<pid>[-tag].json，返回路径。

    标识符：时间戳区分先后，pid 区分同时运行的不同进程，tag 区分交互模式下的轮次。
    """
    ts = time.strftime("%Y%m%d-%H%M%S")
    suffix = f"-{tag}" if tag else ""
    path = TRACE_DIR / f"agent-trace-{ts}-{os.getpid()}{suffix}.json"
    path.write_text(
        json.dumps(trajectory.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def interactive(
    max_steps: int,
    enabled_tools: list[str],
    trace: bool,
    history: list[dict] | None = None,
) -> None:
    """交互式多轮对话：历史消息跨轮保留，每轮独立跑一次 ReAct 循环。"""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import StyleAndTextTuples
    from prompt_toolkit.layout import HSplit, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.layout.dimension import Dimension

    history = history if history is not None else []
    initial_history = list(history)
    turn = 0
    skill_map = skills.load_skills(SKILLS_DIR)

    COMMANDS = {
        "/help": "显示可用命令与 skills",
        "/skills": "列出所有 skill 及说明",
        "/clear": "清空对话历史，开始新会话",
        "/exit": "退出交互模式",
    }

    class SlashCompleter(Completer):
        """输入以 / 开头时列出内置命令和 skills。"""

        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if not text.startswith("/") or " " in text:
                return
            items = dict(COMMANDS)
            for name, skill in skill_map.items():
                items[f"/{name}"] = f"skill: {skill.description}"
            for name, desc in items.items():
                if name.startswith(text):
                    yield Completion(
                        name, start_position=-len(text), display=name, display_meta=desc
                    )

    class AgentPromptSession(PromptSession):
        def _get_default_buffer_control_height(self) -> Dimension:
            # 默认只要开启 complete_while_typing 就永久预留 8 行，输入行和下横线
            # 之间空一大块；改成只在补全菜单真的弹出（complete_state 存在）时留空间
            if self.default_buffer.complete_state is not None:
                return Dimension(min=self.reserve_space_for_menu)
            return Dimension()

    session = AgentPromptSession(
        completer=SlashCompleter(), complete_while_typing=True
    )

    def border_width() -> int:
        # 每次渲染都会重新调用（resize 触发重绘时也如此），所以宽度始终跟随终端
        return max(session.output.get_size().columns, 20)

    def bottom_border() -> StyleAndTextTuples:
        return [("fg:ansigray", "─" * border_width())]

    # 不用 bottom_toolbar：它依赖 renderer 知道光标下方还有多少行（CPR 响应），
    # 某些终端不回复时整条工具栏直接不显示。直接把下横线挂到布局最底部的 Window。
    root = session.layout.container
    assert isinstance(root, HSplit)
    root.children.append(
        Window(
            FormattedTextControl(bottom_border),
            dont_extend_height=True,
            height=1,
        )
    )

    def print_help() -> None:
        print("命令:")
        for name, desc in COMMANDS.items():
            print(f"  {name:<10} {desc}")
        print("Skills:")
        if not skill_map:
            print("  （无）")
        for name, skill in skill_map.items():
            print(f"  /{name:<10} {skill.description}")

    def top_prompt() -> StyleAndTextTuples:
        # (样式, 文本) 片段列表；fg:ansigray 在多数主题里是浅灰
        return [("fg:ansigray", "─" * border_width() + "\n"), ("bold", "> ")]

    print("进入交互模式，输入问题后回车；输入 /help 查看命令，/exit 或 Ctrl-D 退出。")
    while True:
        try:
            prompt = session.prompt(top_prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", "q"}:
            break
        if prompt.startswith("/"):
            cmd, _, rest = prompt.partition(" ")
            cmd = cmd.lower()
            if cmd in {"/exit", "/quit"}:
                break
            if cmd == "/help":
                print_help()
                continue
            if cmd == "/skills":
                for name, skill in skill_map.items():
                    print(f"{name}: {skill.description}")
                continue
            if cmd == "/clear":
                history[:] = initial_history
                print("已清空对话历史，开始新会话。")
                continue
            skill_name = cmd[1:]
            if skill_name in skill_map:
                prompt = f"请使用 skill {skill_name}。{rest.strip()}".strip()
            else:
                print(f"未知命令 {cmd}，输入 /help 查看可用命令和 skills。")
                continue

        answer, trajectory = react(prompt, max_steps, enabled_tools, history=history)
        turn += 1
        if answer is not None:
            print(f"助手> {answer}")
        if trace:
            path = dump_trace(trajectory, tag=f"turn{turn}")
            print(f"[trace] 已保存: {path}")
    print("再见。")


def main():
    args = parse_args()
    try:
        llm_client.get_client()
        enabled_tools = resolve_enabled_tools(args.tools)
        validate_config(enabled_tools)
    except llm_client.LLMConfigError as e:
        print(e)
        sys.exit(2)

    if args.prompt:
        message, trajectory = react(
            args.prompt, args.max_steps, enabled_tools, history=build_initial_history(enabled_tools)
        )
        print(message)
        if args.trace:
            path = dump_trace(trajectory)
            print(f"[trace] 已保存: {path}")
    else:
        interactive(
            args.max_steps, enabled_tools, args.trace, history=build_initial_history(enabled_tools)
        )


if __name__ == '__main__':
    main()
