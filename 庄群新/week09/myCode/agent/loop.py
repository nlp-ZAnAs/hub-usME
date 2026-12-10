# -*- coding: utf-8 -*-
"""核心循环：一个 while、一次模型调用、若干次工具调用。

刻意写成「最笨的版本」，因为要看清三件事：
  1. 每一轮都把整条 messages 重新发一遍 —— 上下文是累积的，token 也是累积的；
  2. assistant 的 tool_calls 必须整条回填，再逐条回 tool 消息，少一条下一轮就 400；
  3. 循环出口只有两个：模型不再要工具，或者步数用完（强制收尾）。

事件（emit）是唯一对外输出通道：CLI 打印它，网页把它变成时间线卡片。
"""

from datetime import datetime

from agent import messages as msg
from config import DEFAULT_MAX_STEPS
from tools import registry

SYSTEM_PROMPT = """你是一名「用工具干活」的分析助手。你不能凭记忆回答，必须调用工具。

今天是 {today}（{weekday}）。

工作原则：
1. 判断语种、判断领域、判断两条文本是否同义，都必须调用对应工具，不要自己猜。
2. 工具返回失败时，如实说明「没拿到什么、为什么」，不要编一个看起来合理的结果。
3. 一次能给多条候选的，就一次给（match_questions 支持 2-20 条），不要逐对调用。
4. 同一个工具 + 同样的参数失败两次，就换参数或换思路，不要原样重试。
5. 结论要带来源：哪个工具、置信度多少、是否低于阈值。
6. 工具的能力有上限（分类 macro-F1 约 0.58、匹配阈值 0.63、语种短文本会错），
   低置信度的结论要标注「待复核」，不要说成确定的。

当前最多 {max_steps} 步工具调用，请优先用最少步骤解决问题。
"""


def _noop(_event: dict) -> None:
    pass


def _build_messages(question: str, max_steps: int) -> list[dict]:
    now = datetime.now()
    week = "一二三四五六日"[now.weekday()]
    sys_prompt = SYSTEM_PROMPT.format(today=now.strftime("%Y-%m-%d"), weekday=f"星期{week}",
                                      max_steps=max_steps)
    return [{"role": "system", "content": sys_prompt},
            {"role": "user", "content": question}]


def _force_summary(llm, messages: list[dict], step_no: int, max_steps: int) -> str:
    """步数用完了：明确告诉模型「别再要工具了」，只让它复述已拿到的结果。"""
    closing = messages + [{"role": "user", "content":
        f"（系统）工具调用次数已用完（{step_no}/{max_steps}）。"
        "请只根据上面已经拿到的工具结果回答；没拿到的部分直接说拿不到，不要编造。"
        "不要再请求调用工具。"}]
    try:
        m, _ = llm.chat(closing, tools=None)
        text = (m.get("content") or "").strip()
        return text or "（模型在收尾时没有给出回答）"
    except Exception as e:
        return f"（收尾调用失败：{type(e).__name__}: {e}；以上面的工具结果为准）"


def run(question: str, llm, emit=_noop, max_steps: int = DEFAULT_MAX_STEPS) -> dict:
    import time

    started = time.perf_counter()
    emit = emit or _noop
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question 不能为空")

    traj = {
        "question": question,
        "mode": getattr(llm, "name", "unknown"),
        "max_steps": max_steps,
        "steps": [],
        "final_answer": "",
        "total_ms": 0,
        "tokens": {"prompt": 0, "completion": 0},
    }
    messages = _build_messages(question, max_steps)
    tools = registry.specs()

    emit({"type": "start", "question": question, "mode": traj["mode"],
          "tools": registry.names(), "max_steps": max_steps})

    step_no = 0
    while step_no < max_steps:
        m, usage = llm.chat(messages, tools=tools)
        traj["tokens"]["prompt"] += usage.get("prompt", 0)
        traj["tokens"]["completion"] += usage.get("completion", 0)
        tool_calls = m.get("tool_calls")

        # 出口 1：模型不再要工具 → 这轮就是最终答案
        if not tool_calls:
            traj["final_answer"] = (m.get("content") or "").strip() \
                or "（模型没有给出回答，也没有调用工具）"
            emit({"type": "final", "answer": traj["final_answer"]})
            break

        if (m.get("content") or "").strip():
            emit({"type": "thinking", "content": m["content"].strip()})

        # 整条 assistant 回填（含全部 tool_calls），否则下一轮 400
        messages.append({"role": "assistant", "content": m.get("content") or "",
                         "tool_calls": tool_calls})

        for tc in tool_calls:
            step_no += 1
            name = tc["function"]["name"]
            raw = tc["function"].get("arguments") or "{}"
            try:
                args = raw if isinstance(raw, dict) else __import__("json").loads(raw)
                parse_err = ""
            except Exception as e:
                args, parse_err = {}, f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args if not parse_err else {"_raw": raw}})

            if parse_err:
                res = {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                       "content": msg.param_block(name, "arguments", "合法 JSON 字符串",
                                                  raw, example='{"text": "..."}'),
                       "data": {}}
            else:
                res = registry.dispatch(name, args).to_dict()

            step = {"step": step_no, "thought": (m.get("content") or "").strip(),
                    "tool": name, "args": args, "ok": bool(res["ok"]),
                    "error_type": res.get("error_type"),
                    "latency_ms": int(res.get("latency_ms") or 0),
                    "observation": res.get("content", ""),
                    "data": res.get("data", {})}
            traj["steps"].append(step)
            emit({"type": "step", "step": step})

            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": res.get("content", "")})

        # 出口 2：步数用满 → 强制收尾
        if step_no >= max_steps:
            traj["final_answer"] = _force_summary(llm, messages, step_no, max_steps)
            emit({"type": "final", "answer": traj["final_answer"], "forced": True})
            break

    traj["total_ms"] = int((time.perf_counter() - started) * 1000)
    emit({"type": "overview", "total_ms": traj["total_ms"], "steps": len(traj["steps"]),
          "errors": sum(1 for s in traj["steps"] if not s["ok"]), "tokens": traj["tokens"]})
    emit({"type": "end"})
    return traj