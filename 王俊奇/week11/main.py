
import json
import os
import sys

from config import MAX_TOOL_ROUNDS, MODEL_NAME, PROJECT_DIR, REASONING_PREVIEW_CHARS, get_chat_client
from skill_registry import Skill, load_skills
from tools import TOOLS, dispatch, parse_arguments, set_skills

# ANSI 颜色：Windows 控制台默认不解析转义序列，需在 main() 里先 enable_ansi()
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"


def enable_ansi() -> None:
    """开启 Windows 控制台的虚拟终端处理，让 ANSI 颜色生效"""
    if os.name != "nt":
        return
    import ctypes

    STD_OUTPUT_HANDLE = -11
    ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(STD_OUTPUT_HANDLE)
    mode = ctypes.c_ulong()
    if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING)


def _chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.1) -> dict:
    """流式调用模型：边生成边打印，返回组装好的一条 assistant 消息 dict。

    返回结构：{"role": "assistant", "content": str, "tool_calls": [...]}（无工具调用时不含 tool_calls）
    """
    kwargs = {"model": MODEL_NAME, "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
    stream = get_chat_client().chat.completions.create(stream=True, **kwargs)
    return _collect_stream(stream)


def _collect_stream(stream) -> dict:
    """把流式响应累积成完整的 assistant 消息：文本边收边打印，tool_calls 按 index 拼接"""
    content_parts: list[str] = []
    tool_calls: list[dict] = []
    reasoning_chars = 0
    reasoning_ellipsis = False
    reasoning_started = False
    answering_started = False

    for chunk in stream:
        if not chunk.choices:
            continue  # 末尾可能发来只带 usage 统计的块
        delta = chunk.choices[0].delta

        # 推理模型的思考过程：只打印开头一小段当进度提示，不进对话历史
        reasoning = getattr(delta, "reasoning_content", "") or ""
        if reasoning:
            if not reasoning_started:
                print(f"{DIM}[思考]{RESET} ", end="", flush=True)
                reasoning_started = True
            reasoning_chars += len(reasoning)
            if reasoning_chars <= REASONING_PREVIEW_CHARS:
                print(reasoning, end="", flush=True)
            elif not reasoning_ellipsis:
                print(f"{DIM}...{RESET}", end="", flush=True)
                reasoning_ellipsis = True

        if delta.content:
            if not answering_started:
                if reasoning_started:
                    print(f"{DIM}（思考共 {reasoning_chars} 字符）{RESET}")
                    print(f"{GREEN}[回答]{RESET} ", end="", flush=True)
                answering_started = True
            content_parts.append(delta.content)
            print(delta.content, end="", flush=True)
        for piece in delta.tool_calls or []:
            # 同一条 tool_call 会分成多片到达，用 index 归位后逐片拼接
            while len(tool_calls) <= piece.index:
                tool_calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call = tool_calls[piece.index]
            if piece.id:
                call["id"] = piece.id
            if piece.function and piece.function.name:
                call["function"]["name"] = piece.function.name
            if piece.function and piece.function.arguments:
                call["function"]["arguments"] += piece.function.arguments

    message: dict = {"role": "assistant", "content": "".join(content_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def build_system_prompt(skills: dict[str, Skill]) -> str:
    """构造系统提示词：只放 L1（name + description），skill 正文按需加载"""
    lines = [
        "你是一个命令行助手。",
        f"运行环境：Windows，shell 为 cmd；项目根目录 {PROJECT_DIR.as_posix()}。",
        "",
        "## 可用 Skill",
    ]
    if skills:
        lines += [f"- {skill.name}: {skill.description}" for skill in skills.values()]
    else:
        lines.append("- 无")
    lines += [
        "",
        "## Skill 使用准则",
        "- 当请求命中某个 skill 时，先调用 load_skill 加载它的完整说明，再严格按其执行。",
        "- skill 说明中的脚本与资源路径以该 skill 目录为准，不要凭猜测拼路径。",
        "",
        "## 执行约定",
        "- 命令在项目根目录下执行，产出文件也落在项目根目录。",
        "- 用中文回答。",
    ]
    return "\n".join(lines)


def run_turn(messages: list[dict]) -> None:
    """执行一轮对话：反复调用模型，直到它不再请求工具。

    注意：会原地往 messages 追加本轮产生的 assistant 与 tool 消息，
    调用方需依赖这个副作用来累积对话历史。
    """
    for _ in range(MAX_TOOL_ROUNDS):
        message = _chat(messages, tools=TOOLS)  # 内容已在流式过程中打印

        if message.get("content"):
            print()  # 流式输出不带结尾换行，补一个
        messages.append(message)

        if not message.get("tool_calls"):
            return

        for call in message["tool_calls"]:
            arguments = parse_arguments(call["function"]["arguments"])
            print(f"{CYAN}[tool]{RESET} {call['function']['name']} {json.dumps(arguments, ensure_ascii=False)[:100]}...")
            result = dispatch(call["function"]["name"], arguments)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    print(f"{YELLOW}（已达工具轮次上限 {MAX_TOOL_ROUNDS}，本轮停止）{RESET}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    enable_ansi()
    # 子进程会继承：让 Python 脚本也用 UTF-8 输出，避免中文路径变成乱码回给模型
    os.environ["PYTHONIOENCODING"] = "utf-8"
    skills = load_skills()
    set_skills(skills)
    print(f"{GREEN}已加载 {len(skills)} 个 skill:{RESET} {', '.join(skills) or '无'}")
    messages: list[dict] = [{"role": "system", "content": build_system_prompt(skills)}]
    while True:
        try:
            user_input = input("你(总结本地某个ppt文件成为md文件并生成试题)：").strip()
        except (KeyboardInterrupt, EOFError):
            user_input = "/exit"
        if user_input == "/exit":
            print("再见！")
            break
        if not user_input:
            continue
        messages.append({"role": "user", "content": user_input})
        run_turn(messages)


if __name__ == "__main__":
    main()
