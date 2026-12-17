# -*- coding: utf-8 -*-
"""
统一的 OpenAI 兼容 LLM 客户端（配置全部走环境变量或 .env）。

加载优先级：
  1. 进程环境变量（LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）
  2. week10/.env
  3. 回退读取同仓库 ../week09/.env（方便本地免重复填写 Key，均已被 .gitignore 忽略）
"""

import json
import os
from functools import lru_cache
from pathlib import Path

from openai import OpenAI

WEEK_ROOT = Path(__file__).resolve().parent.parent


class LLMConfigError(RuntimeError):
    """缺少必要 API 配置时在启动阶段给出明确提示。"""


def _parse_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load_env_files() -> None:
    """按优先级加载本地 .env，不覆盖外部已显式设置的环境变量。"""
    _parse_env_file(WEEK_ROOT / ".env")
    _parse_env_file(WEEK_ROOT.parent / "week09" / ".env")


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    load_env_files()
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
    load_env_files()
    return os.getenv("LLM_MODEL", "deepseek-flash").strip()


def build_extra_body() -> dict:
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
):
    """发起一次 Chat Completions 请求，返回 (message, usage)。"""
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
