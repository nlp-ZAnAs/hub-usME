# -*- coding: utf-8 -*-
"""LLM 接入：DeepSeek 的 OpenAI 兼容接口（requests 直连，不引 SDK）。

和 week09 的 ChatLLM 是同一个思路，这一周多了两件事：
  1. 模型会返回 `reasoning_content`（思考过程）——顺手把它当「thinking」事件推给前端，
     这样时间线上能看见它「为什么决定先查词库」；
  2. 工具调用的参数是 JSON 字符串，各家网关有的直接给对象，这里统一序列化，
     免得下一轮回填时 400。
"""

from __future__ import annotations

import json

import requests

import config


class LLMError(RuntimeError):
    pass


def _norm_message(m: dict) -> dict:
    out = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("reasoning_content"):
        out["reasoning_content"] = m["reasoning_content"]
    tcs = m.get("tool_calls") or []
    if tcs:
        norm = []
        for i, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args or {}, ensure_ascii=False)
            norm.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                         "function": {"name": fn.get("name") or "", "arguments": args}})
        out["tool_calls"] = norm
    return out


class ChatLLM:
    name = "chat"

    def __init__(self, base_url: str = "", api_key: str = "", model: str = "",
                 timeout: int | None = None):
        self.base_url = (base_url or config.LLM_BASE_URL).rstrip("/")
        self.api_key = api_key or config.DEEPSEEK_API_KEY
        self.model = model or config.LLM_MODEL
        self.timeout = timeout or config.LLM_TIMEOUT
        if not self.api_key:
            raise LLMError("没有配置 API Key：请设置环境变量 DEEPSEEK_API_KEY，"
                           "或写进 week10/secret.env")

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0) -> tuple[dict, dict]:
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
            m = payload["choices"][0]["message"]
        except (ValueError, KeyError, IndexError) as e:
            raise LLMError(f"响应不是 OpenAI 兼容格式：{e}；原文 {r.text[:300]}")

        usage = payload.get("usage") or {}
        tokens = {"prompt": int(usage.get("prompt_tokens") or 0),
                  "completion": int(usage.get("completion_tokens") or 0)}
        return _norm_message(m), tokens
