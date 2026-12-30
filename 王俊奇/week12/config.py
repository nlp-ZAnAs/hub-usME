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

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")  # Tavily 联网搜索密钥，未配置则 web_search 不可用
WEB_SEARCH_MAX_RESULTS = 5      # 返回给模型的搜索结果条数上限
WEB_SEARCH_SNIPPET_CHARS = 200   # 每条结果摘要的最大字符数
WEB_SEARCH_RAW_CHARS = 1500      # 页面正文的最大字符数
WEB_SEARCH_ANSWER_CHARS = 300    # Tavily 综合答案的最大字符数
WEB_SEARCH_SEARCH_DEPTH = "basic"  # 默认检索深度：basic | advanced
WEB_EXTRACT_MAX_URLS = 3        # 一次最多抓取的网页数
WEB_EXTRACT_RAW_CHARS = 3000    # 每个网页正文的最大字符数

READ_ONLY_TOOLS = {"web_search", "read_file", "list_dir", "current_time", "web_extract"}
"""只读工具：彼此没有依赖，可在一轮里并发执行"""

MAX_PARALLEL_TOOLS = 4          # 单轮最多并发的工具数

_client: OpenAI | None = None
_tavily_client = None


def get_chat_client() -> OpenAI:
    """返回复用的 OpenAI 兼容客户端，凭据来自 AGICTO_API_KEY / AGICTO_BASE_URL"""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("AGICTO_API_KEY"),
            base_url=os.getenv("AGICTO_BASE_URL"),
        )
    return _client


def get_tavily_client():
    """返回复用的 Tavily 客户端，密钥来自环境变量 TAVILY_API_KEY。

    SDK 惰性导入：未安装 tavily-python 时只在调用处报错，不影响其他工具。
    """
    global _tavily_client
    if _tavily_client is None:
        if not TAVILY_API_KEY:
            raise RuntimeError("未配置环境变量 TAVILY_API_KEY，联网搜索不可用")
        from tavily import TavilyClient

        _tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
    return _tavily_client
