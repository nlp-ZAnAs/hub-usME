# -*- coding: utf-8 -*-
"""LLM 接入：两种实现，同一个接口。

  ChatLLM  —— OpenAI 兼容 /chat/completions（DeepSeek、vLLM、各类网关都能用）
  MockLLM  —— 按剧本返回固定的 tool_calls / final 答案

为什么不用 openai SDK：这台机器的 py312 里没装，而且直接发 HTTP 能把
「请求体长什么样、tool_calls 长什么样」看得更清楚——这周本来就在讲协议。
"""

import json
import os

import requests

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


class LLMError(RuntimeError):
    pass


def _norm_message(m: dict) -> dict:
    """把各家网关的 message 统一成 {content, tool_calls:[{id, function:{name, arguments}}]}"""
    out = {"role": "assistant", "content": m.get("content") or ""}
    tcs = m.get("tool_calls") or []
    if tcs:
        norm = []
        for i, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):        # 有的网关直接给对象
                args = json.dumps(args or {}, ensure_ascii=False)
            norm.append({"id": tc.get("id") or f"call_{i}",
                         "type": "function",
                         "function": {"name": fn.get("name") or "", "arguments": args}})
        out["tool_calls"] = norm
    return out


class ChatLLM:
    name = "chat"

    def __init__(self, base_url: str = "", api_key: str = "", model: str = "", timeout: int = 90):
        self.base_url = (base_url or LLM_BASE_URL).rstrip("/")
        self.api_key = api_key or LLM_API_KEY
        self.model = model or LLM_MODEL
        self.timeout = timeout
        if not self.api_key:
            raise LLMError(
                "没有配置 API Key：请设置环境变量 LLM_API_KEY（或 DEEPSEEK_API_KEY），"
                "或者改用 --mock-llm 跑剧本模式")

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0):
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        try:
            r = requests.post(f"{self.base_url}/chat/completions",
                              headers={"Authorization": f"Bearer {self.api_key}",
                                       "Content-Type": "application/json"},
                              json=body, timeout=self.timeout)
        except requests.Timeout:
            raise LLMError(f"请求模型超时（>{self.timeout}s）")
        except requests.RequestException as e:
            raise LLMError(f"连不上模型网关：{type(e).__name__}: {e}")

        if r.status_code != 200:
            raise LLMError(f"网关返回 HTTP {r.status_code}：{r.text[:300]}")

        try:
            payload = r.json()
            msg = payload["choices"][0]["message"]
        except (ValueError, KeyError, IndexError) as e:
            raise LLMError(f"响应格式不是 OpenAI 兼容格式：{e}；原文 {r.text[:300]}")

        usage = payload.get("usage") or {}
        tokens = {"prompt": int(usage.get("prompt_tokens") or 0),
                  "completion": int(usage.get("completion_tokens") or 0)}
        return _norm_message(msg), tokens


class MockLLM:
    """按剧本走：turns 里每项要么 {"tool_calls":[...]}，要么 {"final":"..."}。

    存在的意义：没有 Key 也能把「循环 + 工具 + 界面」完整跑起来，
    而且评测时轨迹完全可复现（真实模型每次调用顺序都可能变）。
    """

    name = "mock"

    def __init__(self, plan_path: str | os.PathLike):
        with open(plan_path, encoding="utf-8") as f:
            plan = json.load(f)
        self.question = plan.get("question", "")
        self.turns = plan.get("turns", [])
        self.i = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0):
        if self.i < len(self.turns):
            turn = self.turns[self.i]
            self.i += 1
        else:
            turn = {"final": "（剧本已结束）工具调用到此为止，以上面的结果为准。"}

        if "final" in turn:
            return {"role": "assistant", "content": turn["final"]}, {"prompt": 0, "completion": 0}

        tcs = []
        for j, call in enumerate(turn.get("tool_calls") or []):
            tcs.append({"id": f"call_{self.i}_{j}", "type": "function",
                        "function": {"name": call["name"],
                                     "arguments": json.dumps(call.get("args") or {},
                                                             ensure_ascii=False)}})
        return {"role": "assistant", "content": turn.get("content", ""), "tool_calls": tcs}, \
               {"prompt": 0, "completion": 0}