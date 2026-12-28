"""策略层：脚本策略保证演示可复现；Qwen 策略走本地模型工具调用。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
QWEN_PATH = Path(r"d:\BaiduNetdiskDownload\Agent开发学习资料\pretrain_models\Qwen3-0.6B")


def tool_call(name: str, arguments: dict[str, Any] | None = None) -> str:
    payload = {"name": name, "arguments": arguments or {}}
    return f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    for m in TOOL_CALL_RE.finditer(text or ""):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        if name:
            calls.append({"name": name, "arguments": args or {}})
    return calls


def visible_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    text = TOOL_CALL_RE.sub("", text)
    return re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", text).strip()


class ScriptedPolicy:
    """按作业演示路径走：主代理先派发，再干别的，最后收取汇总。"""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], role: str) -> str:
        names = {t["function"]["name"] for t in tools}
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        used = [m.get("name") for m in tool_msgs]

        if role == "sub":
            if "search_kb" not in used:
                query = _guess_query(user)
                return tool_call("search_kb", {"query": query, "limit": 3})
            last = _last_tool_json(tool_msgs)
            content = (last or {}).get("content") or "没有查到资料。"
            return f"子任务完成。{content}"

        wants_parallel = any(k in user for k in ("分别", "两家", "同时", "汇总", "对比"))
        if wants_parallel and "dispatch_subagent" in names:
            dispatched = [m for m in tool_msgs if m.get("name") == "dispatch_subagent"]
            if len(dispatched) < 2:
                if len(dispatched) == 0:
                    return tool_call(
                        "dispatch_subagent",
                        {"title": "海康威视", "task": "检索海康威视的业务定位和公开动态要点，只返回结论。"},
                    )
                return tool_call(
                    "dispatch_subagent",
                    {"title": "萤石网络", "task": "检索萤石网络的业务定位和2024年营业收入，只返回结论。"},
                )
            if "get_time" not in used and "get_time" in names:
                return tool_call("get_time")
            if "collect_subagents" not in used:
                ids = []
                for m in dispatched:
                    data = _as_json(m.get("content"))
                    if data.get("job_id"):
                        ids.append(data["job_id"])
                return tool_call("collect_subagents", {"job_ids": ids})
            return _summarize(tool_msgs)

        if "几点" in user or "时间" in user:
            if "get_time" not in used:
                return tool_call("get_time")
            last = _last_tool_json(tool_msgs)
            return f"现在是 {(last or {}).get('content', '')}。"

        if "search_kb" not in used and any(k in user for k in ("海康", "萤石", "营收")):
            return tool_call("search_kb", {"query": user, "limit": 3})
        if tool_msgs:
            last = _last_tool_json(tool_msgs)
            return str((last or {}).get("content") or visible_text(user))
        return "我可以帮你查本地资料、看时间，或把两家公司的调研分给子任务再汇总。"


class QwenPolicy:
    def __init__(self, model_path: str | Path = QWEN_PATH, device: str = "auto", max_new_tokens: int = 384):
        import threading

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.lock = threading.Lock()
        self.max_new_tokens = max_new_tokens
        self.device = _resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
        dtype = torch.bfloat16 if self.device.type in ("xpu", "cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path), trust_remote_code=True, dtype=dtype
        ).to(self.device)
        self.model.eval()

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], role: str) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.lock:
            with self.torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
        gen = out[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=False)


def _resolve_device(name: str = "auto"):
    import torch

    want = (name or "auto").lower()
    if want == "cpu":
        return torch.device("cpu")
    if want == "xpu" or (want == "auto" and hasattr(torch, "xpu") and torch.xpu.is_available()):
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if want == "xpu":
            raise RuntimeError("xpu unavailable")
    if want in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _guess_query(task: str) -> str:
    if "萤石" in task:
        return "萤石网络"
    if "海康" in task:
        return "海康威视"
    return task[:40]


def _as_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        obj = json.loads(raw or "{}")
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _last_tool_json(tool_msgs: list[dict[str, Any]]) -> dict[str, Any]:
    if not tool_msgs:
        return {}
    return _as_json(tool_msgs[-1].get("content"))


def _summarize(tool_msgs: list[dict[str, Any]]) -> str:
    now = ""
    parts = []
    for m in tool_msgs:
        data = _as_json(m.get("content"))
        if m.get("name") == "get_time":
            now = data.get("content") or ""
        if m.get("name") == "collect_subagents":
            for job in data.get("jobs") or []:
                title = job.get("title") or job.get("job_id")
                parts.append(f"{title}：{job.get('result') or job.get('error') or '无结果'}")
    head = f"汇总时间 {now}。" if now else ""
    body = " ".join(parts) if parts else "子任务没有返回内容。"
    return f"{head}{body}"
