"""Qwen3 工具调用 Agent：解析 <tool_call> → 执行本地工具 → 回填结果。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tools import dispatch, openai_tools

QWEN_PATH = Path(r"d:\BaiduNetdiskDownload\Agent开发学习资料\pretrain_models\Qwen3-0.6B")

TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


@dataclass
class TurnLog:
    user: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    final: str = ""


def resolve_device(name: str = "auto") -> torch.device:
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


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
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


class ToolAgent:
    def __init__(self, model_path: str | Path = QWEN_PATH, device: str = "auto", max_new_tokens: int = 256):
        self.device = resolve_device(device)
        self.max_new_tokens = max_new_tokens
        self.tools = openai_tools()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
        dtype = torch.bfloat16 if self.device.type in ("xpu", "cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            dtype=dtype,
        ).to(self.device)
        self.model.eval()
        self.system = (
            "你是面向业务同学的投研助手，回答要自然、简洁、可直接采用。"
            "需要查重、查问答、计算或时间时必须先调用工具，禁止编造工具结果；"
            "不要向用户解释你调用了什么函数或 JSON，只给结论。"
        )

    def _generate(self, messages: list[dict[str, Any]]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=self.tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=False)

    def run(self, user_query: str, max_rounds: int = 3) -> TurnLog:
        log = TurnLog(user=user_query)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user_query},
        ]

        for round_i in range(1, max_rounds + 1):
            raw = self._generate(messages)
            # strip thinking blocks if any
            visible = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            calls = parse_tool_calls(visible)
            step = {"round": round_i, "assistant_raw": raw, "tool_calls": calls}
            log.steps.append(step)

            if not calls:
                # clean final answer
                final = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", visible).strip()
                log.final = final
                return log

            # Qwen tool role messages
            messages.append({"role": "assistant", "content": visible})
            for call in calls:
                result = dispatch(call["name"], call.get("arguments") or {})
                step.setdefault("tool_results", []).append(result)
                messages.append(
                    {
                        "role": "tool",
                        "name": call["name"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        log.final = "（达到最大工具轮次，未产出最终回答）"
        return log
