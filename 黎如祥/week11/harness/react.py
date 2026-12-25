# -*- coding: utf-8 -*-
"""
Skill-Aware ReAct Harness 主循环。

支持两种运行模式做公平对照：
  - with_skill（默认）：启用三层渐进式披露
      1) 常驻注入 Level 1 Skill 索引；
      2) 规则匹配（triggers）命中时零成本注入 Level 2 正文；未命中时由模型根据索引自主调 load_skill 兜底；
      3) 做到具体步骤时由模型按需调 read_skill_reference / run_skill_script 加载 Level 3 资源。
  - no_skill（对照组）：不注入任何 Skill 索引与正文，仅提供通用只读文件工具（list_homework_weeks / read_homework_file），
      用于直观对比「同一模型、同一问题，有 Skill 与无 Skill 的输出规范度与检出率差异」。
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory
from harness.context import ContextManager
from skills import registry as skill_registry
from tools import registry as tool_registry

WITH_SKILL_SYSTEM_PROMPT = """你是一名严谨的 AI 工程助手，运行在支持「三层渐进式披露 Skill」的 Harness 中。

工作原则：
1. 每次收到任务，先观察下方【可用技能索引】以及是否已自动展开【技能正文】。
2. 如果某个技能适用于当前问题但正文尚未展开，先调用 `load_skill` 加载它的完整流程；若已自动展开，则直接严格按正文步骤、红线与输出格式执行。
3. 遇到需要查阅技能参考细则或运行自动化脚本的步骤，按需调用 `read_skill_reference` 与 `run_skill_script`，不要靠猜测跳过检查。
4. 若当前问题与所有可用技能无关（例如普通概念问答），请克制不要调用 `load_skill` 或任何工具，直接简洁回答。
5. 绝不凭空编造未核实的文件名、函数名、行号或检查结果。

当前最多允许 {max_steps} 步工具调用。"""

NO_SKILL_SYSTEM_PROMPT = """你是一名 AI 工程助手，可以使用基础只读工具查看本地 `黎如祥/weekXX` 作业目录中的文件。

工作原则：
1. 回答前先使用可用工具查看相关文件，不要凭空猜测不存在的文件名或函数名。
2. 禁止读取 `.env` 等敏感文件。
3. 尽可能清晰、有条理地回应用户的请求。

当前最多允许 {max_steps} 步工具调用。"""

Emit = Callable[[dict[str, Any]], None]


def _noop(_event: dict[str, Any]) -> None:
    pass


class ToolProvider(Protocol):
    name: str
    use_skills: bool

    def openai_tools(self) -> list[dict[str, Any]]:
        ...

    def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        ...


class SkillHarnessProvider:
    """完整的 Skill Harness Provider：暴露技能渐进加载工具 + 作业只读检查工具。"""

    name = "with_skill"
    use_skills = True

    def openai_tools(self) -> list[dict[str, Any]]:
        return tool_registry.get_specs(
            (*tool_registry.SKILL_TOOL_NAMES, *tool_registry.BASE_TOOL_NAMES)
        )

    def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return tool_registry.dispatch(tool_name, args)


class NoSkillProvider:
    """无 Skill 对照 Provider：仅暴露通用只读文件工具，不注入任何 Skill。"""

    name = "no_skill"
    use_skills = False

    def openai_tools(self) -> list[dict[str, Any]]:
        return tool_registry.get_specs(tool_registry.BASE_TOOL_NAMES)

    def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return tool_registry.dispatch(tool_name, args)


def _forced_summary(messages: list[dict[str, Any]], step_no: int, max_steps: int) -> tuple[str, dict[str, int]]:
    closing = messages + [
        {
            "role": "user",
            "content": (
                f"（系统提示）工具调用步数已用尽（{step_no}/{max_steps}）。"
                "请仅根据已获取的检查结果按要求格式整理最终回复，未核查到的部分如实说明，不要编造，也不要再调用工具。"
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
    max_steps: int = 10,
    budget: int = 32_000,
    enable_rule_match: bool = True,
    emit: Emit | None = None,
) -> Trajectory:
    """运行一套完整的 Skill Harness 问答，返回带上下文账本与技能激活记录的 Trajectory。"""
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    cm = ContextManager(budget=budget)
    tools = provider.openai_tools()
    system_base = (
        WITH_SKILL_SYSTEM_PROMPT.format(max_steps=max_steps)
        if provider.use_skills
        else NO_SKILL_SYSTEM_PROMPT.format(max_steps=max_steps)
    )

    skill_index = ""
    skill_body = ""
    if provider.use_skills:
        # Level 1：常驻技能索引
        skill_index = skill_registry.index_block()
        traj.skill_events.append({
            "level": "L1_index",
            "mechanism": "always_on",
            "skills": [s["name"] for s in skill_registry.list_skills()],
            "est_tokens": skill_registry.estimate_tokens(skill_index),
        })

        # Level 2（路径 A）：零成本触发词规则匹配，命中后直接展开正文
        if enable_rule_match:
            hits = skill_registry.match(question)
            if hits:
                blocks = []
                for h in hits:
                    body = skill_registry.load_body(h["name"])
                    blocks.append(f"【已自动触发技能正文（Level 2）：{h['name']}】\n\n{body}")
                    traj.skill_events.append({
                        "level": "L2_body",
                        "mechanism": "rule_match",
                        "skill": h["name"],
                        "matched_terms": h["matched_terms"],
                        "est_tokens": skill_registry.estimate_tokens(body),
                    })
                skill_body = "\n\n".join(blocks)

    history: list[dict[str, Any]] = [{"role": "user", "content": question}]
    total_prompt = 0
    total_completion = 0
    step_no = 0
    round_no = 0

    emit({
        "type": "start",
        "mode": provider.name,
        "question": question,
        "tools": [t["function"]["name"] for t in tools],
        "skill_events": list(traj.skill_events),
    })

    while step_no < max_steps:
        round_no += 1
        messages, ledger = cm.build(
            round_no=round_no,
            system_base=system_base,
            tools=tools,
            skill_index=skill_index,
            skill_body=skill_body,
            history=history,
        )
        traj.context_rounds.append(ledger.to_dict())
        emit({"type": "context", "ledger": ledger.to_dict()})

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

        history.append({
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
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 协议不变量：assistant.tool_calls 中的每个 tool_call_id 必须有配对的 role="tool" 回执，
            # 否则下一次请求（含步数耗尽后的收尾总结）会被 OpenAI/DeepSeek API 直接判 400。
            if step_no >= max_steps:
                history.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": f"（系统提示）工具调用已达最大步数上限（{max_steps}），本次调用已跳过。",
                })
                continue

            step_no += 1
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数解析失败：arguments 不是合法 JSON（{e}）。请输出严格合法 JSON 后重试。"

            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = provider.call(name, args)

            # 记录模型自主触发的 L2 / L3 渐进式加载事件
            if res.get("ok"):
                if name == "load_skill":
                    traj.skill_events.append({
                        "level": "L2_body",
                        "mechanism": "model_tool_call",
                        "skill": args.get("skill_name"),
                        "est_tokens": (res.get("data") or {}).get("tokens", 0),
                    })
                elif name == "read_skill_reference":
                    traj.skill_events.append({
                        "level": "L3_reference",
                        "mechanism": "model_tool_call",
                        "skill": args.get("skill_name"),
                        "filename": args.get("filename"),
                        "est_tokens": (res.get("data") or {}).get("tokens", 0),
                    })
                elif name == "run_skill_script":
                    traj.skill_events.append({
                        "level": "L3_script",
                        "mechanism": "model_tool_call",
                        "skill": args.get("skill_name"),
                        "script": args.get("script_name"),
                        "args": args.get("args", []),
                    })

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

            history.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": res.get("content", ""),
            })

    final_messages, final_ledger = cm.build(
        round_no=round_no + 1,
        system_base=system_base,
        tools=tools,
        skill_index=skill_index,
        skill_body=skill_body,
        history=history,
    )
    traj.context_rounds.append(final_ledger.to_dict())
    summary, close_usage = _forced_summary(final_messages, step_no, max_steps)
    total_prompt += close_usage.get("prompt", 0)
    total_completion += close_usage.get("completion", 0)
    traj.final_answer = summary
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = {"prompt": total_prompt, "completion": total_completion}
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj
