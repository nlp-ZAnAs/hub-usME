import argparse
import json
import os
import sys
import time
from pathlib import Path

import llm_client
from trajectory import Step, Trajectory

from tools import compare
from tools.base import ToolResult

try:  # .env 可选：装了 python-dotenv 就自动加载；没装就用 shell 导出的变量
    from dotenv import load_dotenv

    load_dotenv(".env")
except ImportError:
    pass

DEFAULT_MAX_STEPS = 5

# 运行时配置在入口读取（工具函数保持纯函数）；读取必须发生在 load_dotenv() 之后
BERT_PATH = os.getenv("COMPARE_BERT_PATH", "")
CKPT_PATH = os.getenv("COMPARE_CKPT", "")
THRESHOLD = float(os.getenv("COMPARE_THRESHOLD", "0.8"))

TOOLS = [compare.TOOL_SPEC]
HANDLERS = {
    "compare_texts": lambda args: compare.compare_text(
        BERT_PATH, CKPT_PATH, args["text1"], args["text2"], threshold=THRESHOLD
    ),
}


def dispatch(name: str, args: dict) -> ToolResult:
    """统一工具出口：永远返回 ToolResult，失败不打断循环。"""
    handler = HANDLERS.get(name)
    if handler is None:
        return ToolResult.failure(name, f"没有名为 {name} 的工具")
    try:
        return handler(args)
    except Exception as e:  # 兜底：单个工具失败不影响整条 ReAct 循环
        return ToolResult.failure(name, f"{type(e).__name__}: {e}")


def validate_config() -> None:
    """启动时校验，快速失败。"""
    if not BERT_PATH or not os.path.exists(BERT_PATH):
        raise llm_client.LLMConfigError(f"COMPARE_BERT_PATH 无效: {BERT_PATH!r}")
    if not CKPT_PATH or not os.path.exists(CKPT_PATH):
        raise llm_client.LLMConfigError(f"COMPARE_CKPT 无效: {CKPT_PATH!r}")



def react(prompt: str, max_steps: int = DEFAULT_MAX_STEPS) -> tuple[str | None, Trajectory]:
    """ReAct 主循环：模型决定调用工具 → 执行 → 结果回填 → 直到给出最终回答。

    返回 (最终回答, 轨迹)。最终回答为 None 表示步数用尽仍未收敛。
    """
    start = time.perf_counter()
    messages = [{"role": "user", "content": prompt}]
    usage_total = {"prompt": 0, "completion": 0}
    trajectory = Trajectory(question=prompt, mode="react")

    for step in range(1, max_steps + 1):
        message, usage = llm_client.chat(messages=messages, tools=TOOLS)
        usage_total["prompt"] += usage["prompt"]
        usage_total["completion"] += usage["completion"]

        tool_calls = message.tool_calls or []

        # 显式构造 assistant 消息，避免把 SDK 特有字段回传给各家网关
        assistant_msg: dict = {"role": "assistant", "content": message.content}
        if tool_calls:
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

        if not tool_calls:  # 没有工具调用 → 这就是最终回答
            content = message.content or ""
            print(content)
            print(f"\n[usage] prompt={usage_total['prompt']} completion={usage_total['completion']}")

            trajectory.final_answer = content
            trajectory.total_tokens = usage_total
            trajectory.total_ms = int((time.perf_counter() - start) * 1000)
            return content, trajectory

        for idx, call in enumerate(tool_calls):
            name = call.function.name
            print(f"[step {step}] → {name}({call.function.arguments})")

            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as e:
                args = {"raw": call.function.arguments}
                result = ToolResult.failure(name, f"参数不是合法 JSON: {e}")
            else:
                result = dispatch(name, args)

            if result.ok:
                print(f"[step {step}] ← {result.result}")
            else:
                print(f"[step {step}] ← 失败: {result.error}")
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
    parser.add_argument("-p", "--prompt", required=True, help="Prompt to send to LLM")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--trace", action="store_true", help="打印本次 ReAct 轨迹 JSON")

    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    try:
        llm_client.get_client()
        validate_config()
    except llm_client.LLMConfigError as e:
        print(e)
        sys.exit(2)

    _, trajectory = react(args.prompt, args.max_steps)

    if args.trace:
        print(json.dumps(trajectory.to_dict(), ensure_ascii=False, indent=2))
    


if __name__ == '__main__':
    main()
