"""自写 ReAct harness：主代理把 subagent 当后台工具派发，只允许一层。"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from policy import parse_tool_calls, visible_text
from tools import call_base, schemas_for

Emit = Callable[[dict[str, Any]], None]


def _noop(_event: dict[str, Any]) -> None:
    return None


MAIN_SYSTEM = (
    "你是主助手。复杂、可拆开的调研要调用 dispatch_subagent 派给子代理；"
    "该工具立刻返回 job_id，不会等待子代理做完。"
    "派发之后你可以继续调用 get_time、calculator 或其他工具。"
    "需要汇总时再调用 collect_subagents。"
    "子代理不能再派发。不要编造工具结果。回答面向用户，不要解释函数名。"
)

SUB_SYSTEM = (
    "你是子代理，只完成主代理交给你的这一项任务。"
    "查公司资料必须先调用 search_kb，query 用公司简称，例如 海康威视 或 萤石网络。"
    "需要计算时调用 calculator。你没有派发子代理的权限。"
    "拿到工具结果后再给出简洁结论，不要向用户提问，不要在未检索时说没有资料。"
)


@dataclass
class Job:
    job_id: str
    title: str
    task: str
    status: str = "running"
    result: str = ""
    error: str = ""
    started_at: float = field(default_factory=time.time)
    ended_at: float = 0.0
    thread: threading.Thread | None = None
    trace: dict[str, Any] = field(default_factory=dict)


class SubagentPool:
    def __init__(self, policy: Any, emit: Emit = _noop, work_delay: float = 0.35):
        self.policy = policy
        self.emit = emit
        self.work_delay = work_delay
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.max_jobs = 4

    def dispatch(self, task: str, title: str = "") -> dict[str, Any]:
        task = (task or "").strip()
        if not task:
            return {"ok": False, "content": "task 不能为空"}
        with self._lock:
            running = sum(1 for j in self.jobs.values() if j.status == "running")
            if running >= self.max_jobs:
                return {"ok": False, "content": f"同时运行的子代理已达上限 {self.max_jobs}"}
            job_id = uuid.uuid4().hex[:8]
            job = Job(job_id=job_id, title=title or task[:16], task=task)
            self.jobs[job_id] = job

        def worker() -> None:
            if self.work_delay:
                time.sleep(self.work_delay)
            try:
                sub = Harness(self.policy, role="sub", pool=None, emit=self.emit, work_delay=0)
                log = sub.run(task, max_rounds=4)
                job.result = log.final
                job.trace = log.to_dict()
                job.status = "done"
            except Exception as e:
                job.status = "error"
                job.error = str(e)
            job.ended_at = time.time()
            self.emit(
                {
                    "type": "subagent_done",
                    "job_id": job.job_id,
                    "title": job.title,
                    "status": job.status,
                    "result": job.result or job.error,
                }
            )

        t = threading.Thread(target=worker, name=f"sub-{job_id}", daemon=True)
        job.thread = t
        t.start()
        self.emit({"type": "subagent_start", "job_id": job_id, "title": job.title, "task": task})
        return {
            "ok": True,
            "job_id": job_id,
            "title": job.title,
            "status": "running",
            "content": f"已派发子代理 {job_id}（{job.title}），主流程可继续。",
        }

    def snapshot(self) -> list[dict[str, Any]]:
        rows = []
        for job in self.jobs.values():
            rows.append(
                {
                    "job_id": job.job_id,
                    "title": job.title,
                    "status": job.status,
                    "elapsed_ms": int(((job.ended_at or time.time()) - job.started_at) * 1000),
                }
            )
        return rows

    def collect(self, job_ids: list[str] | None = None, timeout: float = 60.0) -> dict[str, Any]:
        ids = list(job_ids or self.jobs.keys())
        deadline = time.time() + timeout
        jobs_out = []
        for job_id in ids:
            job = self.jobs.get(job_id)
            if not job:
                jobs_out.append({"job_id": job_id, "ok": False, "error": "job 不存在"})
                continue
            remain = max(0.0, deadline - time.time())
            if job.thread:
                job.thread.join(timeout=remain)
            ok = job.status == "done"
            jobs_out.append(
                {
                    "job_id": job.job_id,
                    "title": job.title,
                    "ok": ok,
                    "status": job.status,
                    "result": job.result,
                    "error": job.error,
                    "elapsed_ms": int(((job.ended_at or time.time()) - job.started_at) * 1000),
                }
            )
        content = "\n".join(
            f"{j.get('title')}: {j.get('result') or j.get('error') or j.get('status')}" for j in jobs_out
        )
        return {"ok": all(j.get("ok") for j in jobs_out) if jobs_out else True, "jobs": jobs_out, "content": content}


@dataclass
class TurnLog:
    user: str
    role: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    jobs: list[dict[str, Any]] = field(default_factory=list)
    final: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "user": self.user,
            "role": self.role,
            "steps": self.steps,
            "events": self.events,
            "jobs": self.jobs,
            "final": self.final,
        }


class Harness:
    def __init__(
        self,
        policy: Any,
        role: str = "main",
        pool: SubagentPool | None = None,
        emit: Emit = _noop,
        work_delay: float = 0.35,
    ):
        self.policy = policy
        self.role = role
        self.emit = emit
        self.work_delay = work_delay
        if role == "main":
            self.pool = pool or SubagentPool(policy, emit=emit, work_delay=work_delay)
        else:
            self.pool = None

    def tools(self) -> list[dict[str, Any]]:
        return schemas_for(self.role)

    def run(self, user_query: str, max_rounds: int = 8) -> TurnLog:
        log = TurnLog(user=user_query, role=self.role)
        orig_emit = self.emit

        def capturing(event: dict[str, Any]) -> None:
            log.events.append(event)
            orig_emit(event)

        self.emit = capturing
        if self.pool:
            self.pool.emit = capturing

        system = MAIN_SYSTEM if self.role == "main" else SUB_SYSTEM
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_query},
        ]
        try:
            for round_i in range(1, max_rounds + 1):
                raw = self.policy.complete(messages, self.tools(), self.role)
                calls = parse_tool_calls(raw or "")
                step = {"round": round_i, "assistant_raw": raw, "tool_calls": calls}
                log.steps.append(step)
                self.emit({"type": "model", "role": self.role, "round": round_i, "calls": calls, "text": visible_text(raw)})

                if not calls:
                    used_search = any(
                        s.get("auto_search")
                        or any(c.get("name") == "search_kb" for c in (s.get("tool_calls") or []))
                        for s in log.steps
                    )
                    if self.role == "sub" and not used_search:
                        result = call_base("search_kb", {"query": user_query, "limit": 3})
                        step["auto_search"] = result
                        messages.append({"role": "assistant", "content": "先检索本地资料。"})
                        messages.append(
                            {
                                "role": "tool",
                                "name": "search_kb",
                                "content": json.dumps(result, ensure_ascii=False),
                            }
                        )
                        continue
                    if self.role == "main" and self.pool and any(j.status == "running" for j in self.pool.jobs.values()):
                        collected = self.pool.collect()
                        step["auto_collect"] = collected
                        messages.append({"role": "assistant", "content": visible_text(raw) or "先汇总子任务。"})
                        messages.append(
                            {
                                "role": "tool",
                                "name": "collect_subagents",
                                "content": json.dumps(collected, ensure_ascii=False),
                            }
                        )
                        continue
                    log.final = visible_text(raw)
                    if self.pool:
                        log.jobs = self.pool.snapshot()
                    return log

                messages.append({"role": "assistant", "content": raw})
                for call in calls:
                    result = self._exec(call["name"], call.get("arguments") or {})
                    step.setdefault("tool_results", []).append({"name": call["name"], "result": result})
                    self.emit(
                        {
                            "type": "tool",
                            "role": self.role,
                            "name": call["name"],
                            "arguments": call.get("arguments") or {},
                            "result": result,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "name": call["name"],
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
            if self.role == "main" and self.pool and self.pool.jobs:
                collected = self.pool.collect()
                log.steps.append({"round": "collect_timeout", "tool_results": [collected]})
                log.final = collected.get("content") or "（达到最大轮次）"
            else:
                log.final = "（达到最大工具轮次，未产出最终回答）"
            if self.pool:
                log.jobs = self.pool.snapshot()
            return log
        finally:
            self.emit = orig_emit

    def _exec(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name in ("dispatch_subagent", "list_subagents", "collect_subagents"):
            if self.role != "main" or self.pool is None:
                return {"ok": False, "content": "子代理不允许再派发或收取子代理。", "error": "depth_limit"}
            if name == "dispatch_subagent":
                return self.pool.dispatch(str(args.get("task", "")), str(args.get("title") or ""))
            if name == "list_subagents":
                rows = self.pool.snapshot()
                return {"ok": True, "jobs": rows, "content": json.dumps(rows, ensure_ascii=False)}
            ids = args.get("job_ids")
            if isinstance(ids, str):
                ids = [ids]
            if not ids:
                ids = None
            return self.pool.collect(ids)
        return call_base(name, args)
