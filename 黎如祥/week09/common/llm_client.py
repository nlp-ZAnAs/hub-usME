# -*- coding: utf-8 -*-
"""
统一的 OpenAI 兼容 LLM 客户端（沿用第 9 周课堂规范，全部配置走环境变量 / .env）。

环境变量：
  LLM_API_KEY          必填（也兼容 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / OPENAI_API_KEY）
  LLM_BASE_URL         默认 https://api.deepseek.com
  LLM_MODEL            默认 deepseek-chat
  LLM_EXTRA_HEADERS    可选 JSON 字符串，用于需要额外请求头的网关
  LLM_DISABLE_THINKING 设为 1 时尝试关闭思考模式（如 Qwen3）
"""

import json
import os
from functools import lru_cache
from pathlib import Path

from openai import OpenAI

try:
    from dotenv import load_dotenv
except ImportError:  # 没装 python-dotenv 时也不报错，直接读系统环境变量
    load_dotenv = None


WEEK_ROOT = Path(__file__).resolve().parent.parent


class LLMConfigError(RuntimeError):
    """缺少必要配置时在启动阶段给出清晰报错。"""


def load_env_file() -> None:
    """自动加载 week09/.env（不覆盖外部已显式设置的环境变量）。"""
    env_path = WEEK_ROOT / ".env"
    if not env_path.exists():
        return
    if load_dotenv is not None:
        load_dotenv(env_path, override=False)
        return
    # 兜底轻量解析，避免缺少 python-dotenv 时无法读 .env
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    load_env_file()
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if not api_key or api_key == "sk-your-api-key-here":
        raise LLMConfigError(
            "未配置有效的 API Key。请复制 .env.example 为 .env 并填写 LLM_API_KEY，"
            "或在终端设置环境变量 LLM_API_KEY / DEEPSEEK_API_KEY。"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()

    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{e}") from e

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers=extra_headers or None,
    )


def get_model() -> str:
    load_env_file()
    return os.getenv("LLM_MODEL", "deepseek-chat").strip()


def build_extra_body() -> dict:
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
):
    """
    发起一次 Chat Completions 请求，返回 (message, usage)。
    默认 temperature=0 保证同题轨迹尽量稳定可复现。
    """
    client = get_client()
    kwargs: dict = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    resp = client.chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
