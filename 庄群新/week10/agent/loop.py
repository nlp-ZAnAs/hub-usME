# -*- coding: utf-8 -*-
"""核心循环：一个 while、一次模型调用、若干次工具调用（week09 的同一条骨架）。

这一周真正改的是「给模型看什么」：
  · local 模式只给 search_local_knowledge —— 它没有联网这个选项，就不可能偷偷联网；
  · web   模式只给 search_web；
  · auto  两个都给，并在 system prompt 里写清顺序：先词库、词库没命中再联网。

三个必须写进代码的约束（都是从 week09 的坑里带过来的）：
  1. 每轮把整条 messages 重发一遍，上下文与 token 都是累积的；
  2. assistant 的 tool_calls 必须整条回填，再逐条回 tool 消息，少一条下一轮 400；
  3. 出口只有两个：模型不再要工具，或者步数用完（强制收尾，禁止继续调工具）。
"""

from __future__ import annotations

import json
import time
from datetime import datetime

from agent import messages as msg
from config import DEFAULT_MAX_STEPS
from tools import registry


SYSTEM_TEMPLATE = """你是一名「先查资料再回答」的问答助手。今天是 {today}（{weekday}）。

当前模式：{mode_label}
{rule}

通用原则：
1. 不许凭记忆直接作答；事实性内容必须来自工具返回的文本。
2. 工具返回「暂无结果」时，如实说没查到，并说明还可以怎么查；不要编一个看起来合理的答案。
3. 回答里要给出依据：本地词库写清是哪一条术语，联网结果用 [序号] 标在句末。
4. 同一个工具 + 同样的参数失败两次，就换参数或换说法，不要原样重试。
5. 用户问的是「怎么做/是什么」时给结论 + 关键理由，不要复述整段原文。
6. 最多 {max_steps} 步工具调用，优先用最少的步骤解决。

输出格式：中文，先给结论，再给依据；可以用短列表，不要写长导语。
"""

MODE_RULES = {
    "local": ("本地知识库（只查本人整理的 AI 概念笔记）",
              "规则：只能调用 search_local_knowledge。\n"
              "词库里没有的内容，直接说「本地词库里没有这条」，不要用记忆补，也不要说「我可以联网查」。"),
    "web": ("联网搜索（DeepSeek 网页搜索）",
            "规则：只能调用 search_web。\n"
            "至少搜一次再回答；引用要标 [序号]，序号必须来自工具返回的编号。"),
    "auto": ("自动（先本地词库，没命中再联网）",
             "规则：先调用 search_local_knowledge。\n"
             "命中（有明确相关条目）就直接用词库回答，不必联网；\n"
             "词库返回「暂无结果」或明显不相关时，再调用 search_web，并在回答里说明这次用了联网。"),
}


def _noop(_event: dict) -> None:
    pass


def _build_messages(question: str, max_steps: int, mode: str) -> list[dict]:
    now = datetime.now()
    label, rule = MODE_RULES.get(mode, MODE_RULES["auto"])
    system = SYSTEM_TEMPLATE.format(
        today=now.strftime("%Y-%m-%d"),
        weekday="星期" + "一二三四五六日"[now.weekday()],
        mode_label=label, rule=rule, max_steps=max_steps)
    return [{"role": "system", "content": system},
            {"role": "user", "content": question}]


def _force_summary(llm, messages: list[dict], step_no: int, max_steps: int) -> str:
    closing = messages + [{"role": "user", "content":
        f"（系统）工具调用次数已用完（{step_no}/{max_steps}）。"
        "请只根据上面已经拿到的工具结果回答；没拿到的部分直接说拿不到，不要编造。"
        "不要再请求调用工具。"}]
    try:
        m, _ = llm.chat(closing, tools=None)
        return (m.get("content") or "").strip() or "（模型在收尾时没有给出回答）"
    except Exception as e:                                     # noqa: BLE001
        return f"（收尾调用失败：{type(e).__name__}: {e}；以上面的工具结果为准）"


def run(question: str, llm, emit=_noop, max_steps: int = DEFAULT_MAX_STEPS,
        mode: str = "auto") -> dict:
    started = time.perf_counter()
    emit = emit or _noop
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question 不能为空")
    mode = mode if mode in ("local", "web", "auto") else "auto"

    traj = {"question": question, "mode": mode, "model": getattr(llm, "model", "?"),
            "max_steps": max_steps, "steps": [], "final_answer": "", "total_ms": 0,
            "tokens": {"prompt": 0, "completion": 0}}

    messages = _build_messages(question, max_steps, mode)
    tools = registry.specs(mode)
    emit({"type": "start", "question": question, "mode": mode, "model": traj["model"],
          "tools": registry.names(mode), "max_steps": max_steps})

    step_no = 0
    while step_no < max_steps:
        m, usage = llm.chat(messages, tools=tools)
        traj["tokens"]["prompt"] += usage.get("prompt", 0)
        traj["tokens"]["completion"] += usage.get("completion", 0)

        thinking = (m.get("reasoning_content") or m.get("content") or "").strip()
        tool_calls = m.get("tool_calls")

        # 出口 1：模型不再要工具
        if not tool_calls:
            traj["final_answer"] = (m.get("content") or "").strip() or "（模型没有给出回答）"
            emit({"type": "final", "answer": traj["final_answer"]})
            break

        if thinking:
            emit({"type": "thinking", "content": thinking})

        messages.append({"role": "assistant", "content": m.get("content") or "",
                         "tool_calls": tool_calls})

        for tc in tool_calls:
            step_no += 1
            name = tc["function"]["name"]
            raw = tc["function"].get("arguments") or "{}"
            try:
                args = raw if isinstance(raw, dict) else json.loads(raw)
                parse_err = ""
            except Exception as e:                             # noqa: BLE001
                args, parse_err = {}, f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args if not parse_err else {"_raw": raw}})

            if parse_err:
                res = {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                       "content": msg.param_block(name, "arguments", "合法 JSON 字符串", raw,
                                                  '{"query": "..."}'), "data": {}}
            else:
                res = registry.dispatch(name, args).to_dict()

            step = {"step": step_no, "thought": thinking, "tool": name, "args": args,
                    "ok": bool(res["ok"]), "error_type": res.get("error_type"),
                    "latency_ms": int(res.get("latency_ms") or 0),
                    "observation": res.get("content", ""), "data": res.get("data", {})}
            traj["steps"].append(step)
            emit({"type": "step", "step": step})

            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": res.get("content", "")})

        if step_no >= max_steps:
            traj["final_answer"] = _force_summary(llm, messages, step_no, max_steps)
            emit({"type": "final", "answer": traj["final_answer"], "forced": True})
            break

    traj["total_ms"] = int((time.perf_counter() - started) * 1000)
    emit({"type": "overview", "total_ms": traj["total_ms"], "steps": len(traj["steps"]),
          "errors": sum(1 for s in traj["steps"] if not s["ok"]), "tokens": traj["tokens"]})
    emit({"type": "end"})
    return traj
