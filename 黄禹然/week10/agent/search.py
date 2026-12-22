"""
搜索层：问题 → 候选 URL 列表（Tavily）

职责：把自然语言问题变成一组可能含答案的网页 URL。
输出：[{"url":..., "title":..., "content":...}, ...]

TODO 由学员填写：见下方 TODO 标记。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def search(query: str, top_k: int = 5) -> list[dict]:
    """
    用 Tavily 搜索，返回候选结果列表。

    TODO:
      1. 从 config 读 SEARCH_API_KEY（已配好）
      2. 用 tavily-python 的 TavilyClient 搜索 query，取 top_k 条
      3. 每条抽 url / title / content，组成 dict 返回
    提示：
      from tavily import TavilyClient
      client = TavilyClient(api_key=config.SEARCH_API_KEY)
      resp = client.search(query, max_results=top_k)
      结果在 resp["results"] 里
    """
    # === 实现 ===
    from tavily import TavilyClient

    client = TavilyClient(api_key=config.SEARCH_API_KEY)
    resp = client.search(query, max_results=top_k)

    # Tavily 把结果放在 resp["results"]，每条是一个 dict
    # 我们只保留下游需要的三个字段，去掉用不上的分数/时间戳等
    return [
        {
            "url": r["url"],
            "title": r.get("title", ""),
            "content": r.get("content", ""),
        }
        for r in resp.get("results", [])
    ]


if __name__ == "__main__":
    # 自检：搜一句话，打印前 3 条 URL
    if config.check(need_llm=False, need_search=True):
        print("搜索 key 未配置，先填 .env")
        raise SystemExit(1)
    for r in search("萤石网络 2025 年半年度报告 营业收入", top_k=3):
        print(r["url"])
