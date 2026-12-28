"""第十二周作业演示：非阻塞派发、主链路继续、一层深度限制。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import Harness, SubagentPool  # noqa: E402
from policy import QwenPolicy, ScriptedPolicy  # noqa: E402
from tools import schemas_for  # noqa: E402

OUT = ROOT / "outputs"
DEMO_QUERY = "请分别调研海康威视和萤石网络，同时告诉我现在几点，最后汇总。"


def dump(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def check_depth_limit() -> dict:
    names_main = {t["function"]["name"] for t in schemas_for("main")}
    names_sub = {t["function"]["name"] for t in schemas_for("sub")}
    h = Harness(ScriptedPolicy(), role="sub", pool=None, work_delay=0)
    blocked = h._exec("dispatch_subagent", {"task": "再派一层"})
    return {
        "main_has_dispatch": "dispatch_subagent" in names_main,
        "sub_has_dispatch": "dispatch_subagent" in names_sub,
        "sub_exec_blocked": blocked.get("error") == "depth_limit",
        "blocked": blocked,
    }


def check_nonblocking() -> dict:
    pool = SubagentPool(ScriptedPolicy(), work_delay=0.6)
    t0 = time.perf_counter()
    r1 = pool.dispatch("检索海康威视的业务定位，只返回结论。", "海康威视")
    r2 = pool.dispatch("检索萤石网络的业务定位，只返回结论。", "萤石网络")
    dispatch_ms = int((time.perf_counter() - t0) * 1000)
    mid = pool.snapshot()
    time_tool = Harness(ScriptedPolicy(), work_delay=0)._exec("get_time", {})
    still_running = any(j["status"] == "running" for j in pool.snapshot())
    collected = pool.collect()
    return {
        "dispatch_ms": dispatch_ms,
        "dispatch_returned_immediately": dispatch_ms < 200,
        "job_ids": [r1.get("job_id"), r2.get("job_id")],
        "status_after_dispatch": mid,
        "main_did_other_work": time_tool,
        "still_running_when_main_continued": still_running,
        "collect": collected,
    }


def run_scripted() -> dict:
    events = []
    h = Harness(ScriptedPolicy(), emit=events.append, work_delay=0.4)
    t0 = time.perf_counter()
    log = h.run(DEMO_QUERY)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    tool_names = []
    collect_round = None
    time_round = None
    dispatch_rounds = []
    for step in log.steps:
        for call in step.get("tool_calls") or []:
            tool_names.append(call["name"])
            if call["name"] == "dispatch_subagent":
                dispatch_rounds.append(step["round"])
            if call["name"] == "get_time":
                time_round = step["round"]
            if call["name"] == "collect_subagents":
                collect_round = step["round"]
    return {
        "query": DEMO_QUERY,
        "elapsed_ms": elapsed_ms,
        "final": log.final,
        "tool_names": tool_names,
        "dispatch_rounds": dispatch_rounds,
        "time_round": time_round,
        "collect_round": collect_round,
        "main_worked_between_dispatch_and_collect": bool(
            dispatch_rounds and time_round and collect_round and max(dispatch_rounds) < time_round < collect_round
        ),
        "jobs": log.jobs,
        "trace": log.to_dict(),
    }


def run_qwen() -> dict:
    policy = QwenPolicy()
    h = Harness(policy, work_delay=0.05)
    log = h.run(DEMO_QUERY, max_rounds=8)
    return {"query": DEMO_QUERY, "final": log.final, "jobs": log.jobs, "trace": log.to_dict()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    depth = check_depth_limit()
    dump("check_depth.json", depth)
    nonblock = check_nonblocking()
    dump("check_nonblocking.json", nonblock)
    scripted = run_scripted()
    dump("case_scripted.json", scripted["trace"])
    summary = {
        "depth": {k: depth[k] for k in ("main_has_dispatch", "sub_has_dispatch", "sub_exec_blocked")},
        "nonblocking": {
            "dispatch_ms": nonblock["dispatch_ms"],
            "dispatch_returned_immediately": nonblock["dispatch_returned_immediately"],
            "still_running_when_main_continued": nonblock["still_running_when_main_continued"],
            "collect_ok": nonblock["collect"]["ok"],
        },
        "scripted": {
            "final": scripted["final"],
            "tool_names": scripted["tool_names"],
            "main_worked_between_dispatch_and_collect": scripted["main_worked_between_dispatch_and_collect"],
            "elapsed_ms": scripted["elapsed_ms"],
        },
    }
    if "--qwen" in sys.argv:
        qwen = run_qwen()
        dump("case_qwen.json", qwen["trace"])
        summary["qwen"] = {"final": qwen["final"], "jobs": qwen["jobs"]}
    dump("results_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    ok = (
        depth["main_has_dispatch"]
        and not depth["sub_has_dispatch"]
        and depth["sub_exec_blocked"]
        and nonblock["dispatch_returned_immediately"]
        and nonblock["still_running_when_main_continued"]
        and nonblock["collect"]["ok"]
        and scripted["main_worked_between_dispatch_and_collect"]
        and "海康" in scripted["final"]
        and "萤石" in scripted["final"]
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
