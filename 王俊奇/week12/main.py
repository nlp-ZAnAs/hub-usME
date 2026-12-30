
import json
import os
import sys

from config import MAX_TOOL_ROUNDS, TAVILY_API_KEY
from console import emit
from llm import CYAN, GREEN, RESET, YELLOW, chat
from prompts import build_system_prompt
from skill_registry import load_skills
from subagent import configure as configure_subagent
from subagent import reset_budget as reset_subagent_budget
from tools import TOOLS, call_tool, call_tools, parse_arguments, set_skills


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




def run_turn(messages: list[dict]) -> None:
    """执行一轮对话：反复调用模型，直到它不再请求工具。

    注意：会原地往 messages 追加本轮产生的 assistant 与 tool 消息，
    调用方需依赖这个副作用来累积对话历史。
    """
    reset_subagent_budget()  # 一次任务 = 一次用户提问，重新发放子 agent 配额
    for _ in range(MAX_TOOL_ROUNDS):
        message = chat(messages, tools=TOOLS)  # 内容已在流式过程中打印

        if message.get("content"):
            emit()  # 流式输出不带结尾换行，补一个
        messages.append(message)

        if not message.get("tool_calls"):
            return

        for call in message["tool_calls"]:
            arguments = parse_arguments(call["function"]["arguments"])
            emit(f"{CYAN}[tool]{RESET} {call['function']['name']} {json.dumps(arguments, ensure_ascii=False)[:100]}...")
        # 子 agent 并发执行，其余工具顺序执行；结果按原顺序回填
        for call, result in zip(message["tool_calls"], call_tools(message["tool_calls"])):
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    emit(f"{YELLOW}（已达工具轮次上限 {MAX_TOOL_ROUNDS}，本轮停止）{RESET}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    enable_ansi()
    # 子进程会继承：让 Python 脚本也用 UTF-8 输出，避免中文路径变成乱码回给模型
    os.environ["PYTHONIOENCODING"] = "utf-8"
    skills = load_skills()
    set_skills(skills)
    configure_subagent(TOOLS, call_tool, skills)  # 注入子 agent 的工具与 skill
    emit(f"{GREEN}已加载 {len(skills)} 个 skill:{RESET} {', '.join(skills) or '无'}")
    if not TAVILY_API_KEY:
        emit(f"{YELLOW}未检测到环境变量 TAVILY_API_KEY，web_search 联网搜索不可用{RESET}")
    messages: list[dict] = [{"role": "system", "content": build_system_prompt(skills)}]
    while True:
        try:
            user_input = input("你(测试子agent调用：请创建多个子agent总结北京、上海、广州这3个城市今天有哪些新闻，找出三个即可。)：").strip()
        except (KeyboardInterrupt, EOFError):
            user_input = "/exit"
        if user_input == "/exit":
            emit("再见！")
            break
        if not user_input:
            continue
        messages.append({"role": "user", "content": user_input})
        run_turn(messages)


if __name__ == "__main__":
    main()
