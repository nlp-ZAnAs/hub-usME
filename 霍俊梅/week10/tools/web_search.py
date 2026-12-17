import os
import time
from urllib.parse import urlparse
import json

import requests
try:
    from .base import ToolResult
except ImportError:  # 允许 `python tools/test_compare.py` 直接运行
    from base import ToolResult
    

    

MAX_COUNT = 3

# API 的 authority 字段：0~4，>=3 为极权威，-1 表示未知。
# 搜索接口不支持按域名/权威度查询，只能在拿到结果后过滤，因此默认设为 3（只留极权威来源）。
# 可用环境变量临时放宽以做对比实验，如 WEB_SEARCH_MIN_AUTHORITY=2 或 -1（关闭）。
DEFAULT_MIN_AUTHORITY = 3


def _is_allowed(result: dict, min_authority: int, allowed_domains: list[str]) -> bool:
    authority = result.get("authority")
    if authority is None:
        authority = -1  # 未知权威，按最低处理
    if authority < min_authority:
        return False
    if allowed_domains:
        host = (urlparse(result.get("url") or "").hostname or "").lower()
        if not any(host == d or host.endswith("." + d) for d in allowed_domains):
            return False
    return True


TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "联网搜索，用于获取模型知识截止之后或需要实时/外部信息的事实。"
            "结果已限定为官方/权威来源（低权威与未知来源已过滤），返回空数组时可换用更具体的关键词或换用其他信息源。"
            "每条结果包含 title（标题）、url（链接）、date（发布时间，RFC3339 或 null）"
            "和 summary（与查询相关的长摘要）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索词：简洁、具体的关键词或短问句，不要照搬整段用户提问。必须包括 'lang:zh,en'",
                },
                "count": {
                    "type": "integer",
                    "description": "返回结果条数，默认 5。快速确认事实用 3~5，广泛调研可调到 10。",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 5,
                },
                "ori_question": {
                    "type": "string",
                    "description": "用户提问内容，可以选择提供，如果你觉得几次query效果不理想"
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def web_search(
    query: str,
    count: int = 5,
    ori_question: str | None = None,
    need_content: bool = False,
) -> ToolResult:
    
    start = time.perf_counter()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

    if not api_key:
        return ToolResult.failure("web_search", "DEEPSEEK_API_KEY not found")

    # 与 TOOL_SPEC 的 minimum/maximum 对齐；上限以 /tools/search 文档为准
    count = max(1, min(count, MAX_COUNT))

    min_authority = int(os.getenv("WEB_SEARCH_MIN_AUTHORITY", str(DEFAULT_MIN_AUTHORITY)))
    allowed_domains = [
        d.strip().lower().lstrip(".")
        for d in os.getenv("WEB_SEARCH_ALLOWED_DOMAINS", "").split(",")
        if d.strip()
    ]
    filtering = min_authority > -1 or bool(allowed_domains)
    # 过滤发生在拿到结果之后，先多要一些再截断，避免过滤后不足 count 条
    fetch_count = min(count * 2, MAX_COUNT) if filtering else count

    payload = {"query": query, "count": fetch_count, "need_content": need_content}
    if ori_question:
        payload["ori_question"] = ori_question
    query = query + " lang:zh,en"

    try:
        response = requests.post(
            base_url + "/tools/search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=(3, 15),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.exceptions.RequestException, ValueError) as e:
        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolResult.failure("web_search", f"{type(e).__name__}: {e}", elapsed_ms=elapsed)

    results = [
        {
            "title": result.get("title"),
            "url": result.get("url"),
            "date": result.get("date"),
            "summary": result.get("summary"),
        }
        for result in data.get("results", [])
        if _is_allowed(result, min_authority, allowed_domains)
    ][:count]

    elapsed = int((time.perf_counter() - start) * 1000)
    return ToolResult.success("web_search", json.dumps(results, ensure_ascii=False), elapsed_ms=elapsed)



if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv("../../.env")
    
    result = web_search("major AI announcements this week?")
    print(result)
    
    
    