
import os
import sys
import json
from pathlib import Path
from openai import OpenAI
from functools import lru_cache

try:  # .env 可选：装了 python-dotenv 就自动加载；没装就用 shell 导出的变量
    from dotenv import load_dotenv

    load_dotenv(".env")
except ImportError:
    pass

class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段就暴露，而不是在调用的地方变成难懂的 401。"""


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise LLMConfigError("Env variable LLM_API_KEY or OPENROUTER_API_KEY not found")
    base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    

    # 额外请求头用 JSON 传入而不是硬编码：不同网关的鉴权/路由头各不相同，
    # 写死在代码里会让交付物带上私有环境信息。
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def get_model() -> str:
    model = os.getenv("LLM_MODEL")
    if not model:
        model = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
    return model


def build_extra_body() -> dict:
    """
    构造请求的 extra_body。

    推理模型（如开启思考的 Qwen3 / deepseek 系列）会先输出一大段思考 token；
    max_tokens 给小了会被思考吃光、正文变空。演示场景里关掉更省时省钱。
    """

    disable = os.getenv("LLM_DISABLE_THINKING", "1") in {"1", "true", "yes", "on"}
    if disable:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}

def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0
):
    """
    单次对话调用。返回 (message, usage)。

    model 为 None 时读环境变量（get_model()），显式传入时以传入值为准。
    temperature 默认 0：这一讲要演示「同一个问题、同一条轨迹」，
    用默认温度会让演示结果在课堂上飘，学生以为是 bug。
    """
    client: OpenAI = get_client()
    kwargs = {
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
    
    




