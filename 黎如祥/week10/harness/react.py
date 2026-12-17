# -*- coding: utf-8 -*-
"""
ReAct 联网调研主循环（Function Calling + NoTool 对照）。

核心职责：
  - 将当前真实日期注入系统提示词，确保模型能正确处理「最近 / 今年 / 最新」等相对时间；
  - 循环执行「模型决策 → 工具调用 → 观察回填 → 再思考」，直至给出最终答案或步数耗尽强制收尾；
  - 区分有工具模式与无工具对照模式的系统提示词，避免无工具时模型输出伪造调用标签。
"""

from datetime import datetime
import json
import time
from typing import Any, Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory
from tools import registry

SYSTEM_PROMPT = """你是一名具备联网搜索、网页精读与精确计算能力的 AI 调研助手。

今天是 {today}（{weekday}）。当用户询问「最近」「今年」「最新进展」等时效性问题时，请结合今天的日期构造准确的搜索关键词。

工作原则：
1. 涉及最新新闻、近期事件、实时或近年版本更新、以及需要核验的客观数据时，优先调用 `search_news`（新闻动态）或 `web_search`（通用网页/官方文档），绝不凭记忆编造近期事实或 URL。
2. 当搜索摘要不够充分、或用户要求深入阅读页面细节时，挑选搜索结果中可信的真实链接调用 `fetch_webpage` 抓取正文；如果某个网页抓取失败（如 403/空正文），可改抓搜索结果里的另一个链接。
3. 涉及数值运算（高差、比值、增长率、单位换算等）时，必须调用 `calculate` 计算，不要心算。
4. 工具返回错误、拒绝（如内网地址拦截）或空结果时，如实向用户说明原因，绝不编造网页内容或数值。
5. 对无需联网的常识或基础概念问答，请直接作答，不要无意义地发起网络搜索。
6. 凡是基于联网搜索或网页抓取得到的结论，回答末尾必须列出实际引用过的来源标题与真实 URL。

当前最多允许 {max_steps} 步工具调用，请优先用最少且准确的工具步骤解决问题。"""

NO_TOOL_SYSTEM_PROMPT = """你是一名严谨的 AI 助手。今天是 {today}（{weekday}）。当前没有任何联网搜索或外部工具可供调用。

请仅凭自身已有知识回答用户问题；对于超出知识截止时间、必须联网才能查到的最新新闻或真实网页链接，请如实说明无法联网获取，不要编造新闻标题、发布日期或链接。"""

Emit = Callable[[dict[str, Any]], None]


def _noop(_event: dict[str, Any]) -> None:
    pass


class ToolProvider(Protocol):
    """工具接入契约，主循环与具体工具实现解耦。"""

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
    """无工具对照组，用于对比纯大模型与联网 Agent 在时效性问题上的差异。"""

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
    closing = messages + [
        {
            "role": "user",
            "content": (
                f"（系统提示）工具调用步数已用尽（{step_no}/{max_steps}）。"
                "请仅基于已拿到的搜索与抓取结果整理最终回答，并附上已查到的真实来源链接；"
                "未查到的部分如实说明，不要编造，也不要再调用工具。"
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
    """运行一次完整的联网 Agent 问答，返回结构化 Trajectory。"""
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    now = datetime.now()
    weekdays = "一二三四五六日"
    today_str = now.strftime("%Y-%m-%d")
    weekday_str = "星期" + weekdays[now.weekday()]

    tools = provider.openai_tools()
    system_content = (
        SYSTEM_PROMPT.format(max_steps=max_steps, today=today_str, weekday=weekday_str)
        if tools
        else NO_TOOL_SYSTEM_PROMPT.format(today=today_str, weekday=weekday_str)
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

            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})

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
