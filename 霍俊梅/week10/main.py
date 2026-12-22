import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm_client
from trajectory import Step, Trajectory

from tools import compare, web_search
from tools.base import ToolResult

try:  # .env 可选：装了 python-dotenv 就自动加载；没装就用 shell 导出的变量
    from dotenv import load_dotenv

    load_dotenv(".env")
except ImportError:
    pass

DEFAULT_MAX_STEPS = 10

# 运行时配置在入口读取（工具函数保持纯函数）；读取必须发生在 load_dotenv() 之后
BERT_PATH = os.getenv("COMPARE_BERT_PATH", "")
CKPT_PATH = os.getenv("COMPARE_CKPT", "")
THRESHOLD = float(os.getenv("COMPARE_THRESHOLD", "0.8"))

TOOL_SPECS = {
    "compare_texts": compare.TOOL_SPEC,
    "web_search": web_search.TOOL_SPEC,
}
HANDLERS = {
    "compare_texts": lambda args: compare.compare_text(
        BERT_PATH, CKPT_PATH, args["text1"], args["text2"], threshold=THRESHOLD
    ),
    "web_search": lambda args: web_search.web_search(
        query=args["query"],
        count=args.get("count", 5),
        ori_question=args.get("ori_question")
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
    if "compare_texts" in enabled_tools:
        if not BERT_PATH or not os.path.exists(BERT_PATH):
            raise llm_client.LLMConfigError(f"COMPARE_BERT_PATH 无效: {BERT_PATH!r}")
        if not CKPT_PATH or not os.path.exists(CKPT_PATH):
            raise llm_client.LLMConfigError(f"COMPARE_CKPT 无效: {CKPT_PATH!r}")
    if "web_search" in enabled_tools and not os.getenv("DEEPSEEK_API_KEY"):
        raise llm_client.LLMConfigError("DEEPSEEK_API_KEY 未设置")


def react(
    prompt: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    enabled_tools: list[str] | None = None,
) -> tuple[str | None, Trajectory]:
    """ReAct 主循环：模型决定调用工具 → 执行 → 结果回填 → 直到给出最终回答。

    enabled_tools 为 None 时启用全部工具；空列表表示不提供工具。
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
    messages = [{"role": "user", "content": prompt}]
    usage_total = {"prompt": 0, "completion": 0}
    trajectory = Trajectory(question=prompt, mode="react")

    for step in range(1, max_steps + 1):
        message, usage = llm_client.chat(messages=messages, tools=tools)
        usage_total["prompt"] += usage["prompt"]
        usage_total["completion"] += usage["completion"]

        tool_calls = message.tool_calls or []
        # print(json.dumps(tool_calls, indent=2, ensure_ascii=False,                                                                                                   
        #            default=lambda o: o.model_dump(exclude_none=True))) 
        
        if not tool_calls:  # 没有工具调用 → 这就是最终回答
            content = message.content or ""
            # print(content)
            # print(f"\n[usage] prompt={usage_total['prompt']} completion={usage_total['completion']}")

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
    parser.add_argument("-p", "--prompt", required=True, help="Prompt to send to LLM")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--trace", action="store_true", help="打印本次 ReAct 轨迹 JSON")
    parser.add_argument(
        "--tools",
        default=",".join(TOOL_SPECS),
        help=f"启用的工具，逗号分隔，可选: {', '.join(TOOL_SPECS)}；传 none 关闭所有工具（纯 LLM 基线）",
    )

    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    try:
        llm_client.get_client()
        enabled_tools = resolve_enabled_tools(args.tools)
        validate_config(enabled_tools)
    except llm_client.LLMConfigError as e:
        print(e)
        sys.exit(2)

    message, trajectory = react(args.prompt, args.max_steps, enabled_tools)
    print(message)

    if args.trace:
        print(json.dumps(trajectory.to_dict(), ensure_ascii=False, indent=2))
    


if __name__ == '__main__':
    main()
