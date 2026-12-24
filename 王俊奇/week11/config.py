"""全局配置与 LLM 客户端。

所有路径常量与阈值集中在此，避免 agent.py 与 tools.py 互相 import 形成循环依赖。
"""

import os
from pathlib import Path

from openai import OpenAI

PROJECT_DIR = Path(__file__).resolve().parent
SKILLS_DIR = PROJECT_DIR / "skills"

MODEL_NAME = "deepseek-flash"
MAX_TOOL_ROUNDS = 100       # 单轮对话内最多执行多少轮工具调用
MAX_OUTPUT_CHARS = 80000    # 命令/文件输出截断阈值，避免撑爆上下文
REASONING_PREVIEW_CHARS = 200  # 思考过程最多打印多少字符，超出部分省略（只做进度提示用）
COMMAND_TIMEOUT = 120      # 单条命令超时秒数

_client: OpenAI | None = None


def get_chat_client() -> OpenAI:
    """返回复用的 OpenAI 兼容客户端，凭据来自 AGICTO_API_KEY / AGICTO_BASE_URL"""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("AGICTO_API_KEY"),
            base_url=os.getenv("AGICTO_BASE_URL"),
        )
    return _client
