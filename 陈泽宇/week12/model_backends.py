"""
真模型实验后端：
1. 本地 GPU 模型后端 `LocalQwenBackend`：固定版本 `Qwen/Qwen2.5-0.5B-Instruct`
   （revision `7ae557604adf67be50417f59c2c2f167def9a775`，与第十一周保持一致），支持本机缓存目录离线推理；
2. OpenAI 兼容远程客户端 `EnvOpenAIBackend`：对齐教师 `code/common/llm_client.py`，
   仅从环境变量读取 `LLM_API_KEY` / `DEEPSEEK_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`，绝不硬编码密钥。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

PINNED_QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PINNED_QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_LOCAL_QWEN_DIR = Path("G:/八斗教育/week7-信息抽取/.work/qwen-instruct")


class LLMConfigError(RuntimeError):
    """缺少 API Key 或环境变量格式错误时抛出。"""


class LocalQwenBackend:
    """使用本地 GPU / CPU 加载 Qwen2.5-0.5B-Instruct 执行确定性贪心生成（temperature=0 / do_sample=False）。"""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        candidate = Path(model_dir) if model_dir else DEFAULT_LOCAL_QWEN_DIR
        self.source = str(candidate) if candidate.is_dir() else PINNED_QWEN_MODEL
        self.is_local_dir = candidate.is_dir()
        self.tokenizer = None
        self.model = None
        self.device_name = "unloaded"
        self.device = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu"
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        kwargs = {} if self.is_local_dir else {"revision": PINNED_QWEN_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(self.source, **kwargs)
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.source, dtype=dtype, attn_implementation="sdpa", **kwargs
            ).to(self.device).eval()
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.source, torch_dtype=dtype, attn_implementation="sdpa", **kwargs
            ).to(self.device).eval()

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 160) -> dict[str, Any]:
        import torch

        self.load()
        assert self.tokenizer is not None and self.model is not None
        chat_msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        prompt = self.tokenizer.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs.input_ids.size(1))
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = round(time.perf_counter() - t0, 3)
        gen_ids = output[0, prompt_tokens:]
        reply = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "backend": "local_qwen",
            "model": PINNED_QWEN_MODEL,
            "revision": PINNED_QWEN_REVISION,
            "device": self.device_name,
            "reply": reply,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(gen_ids.size(0)),
            "seconds": elapsed,
        }


class EnvOpenAIBackend:
    """兼容教师代码环境变量约定的远程 OpenAI 兼容客户端（密钥只从环境读取）。"""

    def __init__(self) -> None:
        api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise LLMConfigError("未配置 API Key：请先在环境变量中设置 LLM_API_KEY 或 DEEPSEEK_API_KEY。")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
        self.model_name = os.getenv("LLM_MODEL", "deepseek-v4-flash")
        raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
        extra_headers = None
        if raw_headers:
            try:
                parsed = json.loads(raw_headers)
            except json.JSONDecodeError as exc:
                raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{exc}") from exc
            if not isinstance(parsed, dict):
                raise LLMConfigError("LLM_EXTRA_HEADERS 顶层必须是 JSON 对象。")
            extra_headers = parsed

        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=self.base_url, default_headers=extra_headers)

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 240) -> dict[str, Any]:
        chat_msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=chat_msgs,
            temperature=0.0,
            max_tokens=max_new_tokens,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        if not getattr(resp, "choices", None):
            raise RuntimeError("远程模型未返回候选 choices")
        reply = (resp.choices[0].message.content or "").strip()
        return {
            "backend": "openai_compatible_api",
            "model": self.model_name,
            "base_url": self.base_url,
            "reply": reply,
            "prompt_tokens": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(resp.usage, "completion_tokens", 0) or 0),
            "seconds": elapsed,
        }
