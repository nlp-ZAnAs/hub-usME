# -*- coding: utf-8 -*-
"""
ReAct 工具调用主循环（Function Calling + NoTool 对照）。

核心流程：
  1. 将用户问题与工具 schema 一起发给大模型；
  2. 若模型返回 tool_calls，解析参数并交给 ToolProvider 执行；
  3. 把工具执行结果以 role="tool" 回填到消息列表，继续下一轮推理；
  4. 直到模型不再调用工具给出最终回答，或达到 max_steps 后触发一次无工具收尾总结。
"""

import json
import time
from typing import Any, Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory
from tools import registry

SYSTEM_PROMPT = """你是一名严谨的 AI 工具助手，可以调用本地计算器以及作者往期作业训练的 NLP 模型来完成任务。

工作原则：
1. 涉及精确数学计算（多位数运算、开方、对数、比值、百分比等）时，必须调用 `calculate`，绝不心算或估算。
2. 当用户要求识别文本语种或使用本地语种分类模型时，必须调用 `detect_language`（第 3 周自训 12 类 RNN 模型）。
3. 当用户要求评估中文句子通顺度/困惑度 PPL 或预测下一个汉字时，必须调用 `evaluate_chinese_fluency`（第 4 周自训 Transformer 语言模型）。
4. 需要多个信息才能完成任务时，按逻辑分步调用工具（例如先用语言模型算出两句 PPL，再调用计算器算精确比值或降幅）。
5. 如果工具返回错误或空结果，请根据报错提示修正参数重试；若确实无法处理（例如纯标点或除以 0），如实向用户说明原因，绝不编造模型输出或数字。
6. 对于不需要工具就能直接回答的常识/概念问题，请直接回答，不要无意义地调用工具。
7. 回答时尽量简洁准确，并说明结果来源（计算器或具体模型名称）。

当前最多允许 {max_steps} 步工具调用。"""

NO_TOOL_SYSTEM_PROMPT = """你是一名严谨的 AI 助手。当前没有任何外部工具或本地模型可供调用。

请仅凭自身能力尽量准确地回答用户问题；对于必须运行用户本地私有模型权重才能得到的精确指标（如特定自训模型的困惑度、置信度），请如实说明无法直接读取，不要编造数值。"""


Emit = Callable[[dict[str, Any]], None]


def _noop(_event: dict[str, Any]) -> None:
    pass


class ToolProvider(Protocol):
    """工具接入契约，循环逻辑与具体工具实现解耦。"""

    name: str

    def openai_tools(self) -> list[dict[str, Any]]:
        ...

    def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        ...


class FunctionCallProvider:
    """进程内函数调用 Provider，直接对接 tools.registry。"""

    name = "function_call"

    def __init__(self, tool_names: list[str] | None = None):
        self._tool_names = tool_names

    def openai_tools(self) -> list[dict[str, Any]]:
        return registry.get_specs(self._tool_names)

    def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return registry.dispatch(tool_name, args)


class NoToolProvider:
    """不提供任何工具的对照组，用于对比纯大模型与工具增强后的效果差异。"""

    name = "no_tools"

    def openai_tools(self) -> list[dict[str, Any]]:
        return []

    def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": False,
            "content": "当前处于无工具对照模式，没有可用工具。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }


def _forced_summary(messages: list[dict[str, Any]], step_no: int, max_steps: int) -> tuple[str, dict[str, int]]:
    """步数耗尽后给模型一次不带工具的收尾机会，整理已拿到的观察结果。"""
    closing = messages + [
        {
            "role": "user",
            "content": (
                f"（系统提示）工具调用步数已用尽（{step_no}/{max_steps}）。"
                "请仅基于上面已获得的工具观察结果回答用户；未获取到的部分如实说明，不要编造，也不要再调用工具。"
            ),
        }
    ]
    try:
        msg, usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text, usage
    except Exception as e:
        return f"（已达到最大步数 {max_steps}，且收尾调用失败：{type(e).__name__}: {e}）", {
            "prompt": 0,
            "completion": 0,
        }
    return f"（已达到最大步数 {max_steps}，未能生成有效回答。）", {"prompt": 0, "completion": 0}


def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    """运行一次完整的 Agent 问答，返回结构化 Trajectory。"""
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    tools = provider.openai_tools()
    system_content = (
        SYSTEM_PROMPT.format(max_steps=max_steps)
        if tools
        else NO_TOOL_SYSTEM_PROMPT
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]
    total_prompt = 0
    total_completion = 0

    emit({
        "type": "start",
        "mode": provider.name,
        "question": question,
        "tools": [t["function"]["name"] for t in tools],
    })

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools or None)
        total_prompt += usage.get("prompt", 0)
        total_completion += usage.get("completion", 0)

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = {"prompt": total_prompt, "completion": total_completion}
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 先整体回填 assistant 消息（包含全部 tool_calls），再逐条回填 role="tool"
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = (
                    f"参数解析失败：arguments 不是合法 JSON（{e}）。"
                    "请输出严格合法的 JSON 参数对象后重试。"
                )

            emit({
                "type": "tool_start",
                "step": step_no,
                "tool": name,
                "args": args,
            })

            if parse_err:
                res = {
                    "ok": False,
                    "content": parse_err,
                    "error_type": "exec_error",
                    "latency_ms": 0,
                }
            else:
                res = provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": res.get("content", ""),
            })

            if step_no >= max_steps:
                break

    summary, close_usage = _forced_summary(messages, step_no, max_steps)
    total_prompt += close_usage.get("prompt", 0)
    total_completion += close_usage.get("completion", 0)
    traj.final_answer = summary
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = {"prompt": total_prompt, "completion": total_completion}
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj
