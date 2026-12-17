"""
联网检索工具：通过 Tavily Search API 在互联网上查找资料。

它是 register 中第三个工具，补的是本地年报与图谱都覆盖不了的部分：
外部公开信息、近期动态、年报里根本没有的背景资料，以及股价等行情数字。

返回值沿用注册表约定的 `{ok, content, error_type, latency_ms, data}`：
content 是给模型读的文本，每条结果都带标题与 URL，让引用可核验；
data 保留结构化结果，前端与评测可以直接取字段。

API Key 只从环境变量 TAVILY_API_KEY 读取，不写进代码、不进返回内容。
"""

from __future__ import annotations

import json
import os
import time

from .http_utils import request

TAVILY_URL = "https://api.tavily.com/search"
MAX_RESULTS = 10


def search_web(query: str, max_results: int = 5, search_depth: str = "basic",
               topic: str = "general", time_range: str = "") -> dict:
    """
    用 Tavily 搜索互联网。

    search_depth 只接受 basic / advanced：advanced 更细但消耗 2 倍额度，
    默认 basic 足够课堂演示。max_results 上限 10，避免返回内容挤爆上下文。
    topic=finance 用于股价等行情查询，会返回发布时间与一条简要回答；
    time_range 可传 day/week/month/year，用于限定「最近」的范围。
    """
    t0 = time.perf_counter()
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0,
                "content": "query 不能为空", "data": None}

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return {"ok": False, "error_type": "exec_error", "latency_ms": 0,
                "content": "未配置环境变量 TAVILY_API_KEY，无法调用 Tavily。"
                           "请先设置该环境变量再使用联网检索；不要用记忆代替检索结果。",
                "data": None}

    depth = search_depth if search_depth in ("basic", "advanced") else "basic"
    topic = (topic or "general").strip()
    if topic not in ("general", "news", "finance"):
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0,
                "content": f"topic 必须是 general / news / finance 之一，收到 {topic!r}", "data": None}
    tr = (time_range or "").strip()
    if tr and tr not in ("day", "week", "month", "year"):
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0,
                "content": f"time_range 必须是 day / week / month / year 之一，收到 {tr!r}", "data": None}
    try:
        n = max(1, min(int(max_results or 5), MAX_RESULTS))
    except (TypeError, ValueError):
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0,
                "content": f"max_results 必须是整数，收到 {max_results!r}", "data": None}

    payload = {
        "query": q,
        "search_depth": depth,
        "max_results": n,
        "topic": topic,
        "include_published_date": topic == "finance",
        "include_answer": "basic" if topic == "finance" else False,
        "include_raw_content": False,
    }
    if tr:
        payload["time_range"] = tr
    # 复用 http_utils 的 Session 与错误分类。不重试：Tavily 按次计费，
    # 失败重试会重复扣额度，课堂上宁可让模型如实说调用失败。
    r = request(
        "POST", TAVILY_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"},
        timeout=12.0,
        retries=0,
    )
    if not r.ok:
        return {"ok": False, "error_type": r.error_type, "latency_ms": r.latency_ms,
                "content": f"Tavily 联网检索失败（{r.error_type}：{r.error}）。"
                           f"这次没有拿到任何网页结果，不要凭记忆编造；"
                           f"可改用 search_report 查本地年报。",
                "data": None}

    try:
        body = json.loads(r.data)
    except json.JSONDecodeError:
        return {"ok": False, "error_type": "exec_error", "latency_ms": r.latency_ms,
                "content": "Tavily 返回的不是合法 JSON", "data": None}

    results = body.get("results") or []
    if not results:
        return {"ok": True, "error_type": "empty", "latency_ms": r.latency_ms,
                "content": f"Tavily 在网上没有找到与「{q}」相关的资料。"
                           f"如实说明查不到，不要用记忆补充。",
                "data": {"results": [], "query": q, "topic": topic, "time_range": tr}}

    rows = []
    for x in results[:n]:
        rows.append({
            "title": x.get("title") or "",
            "url": x.get("url") or "",
            "published_date": x.get("published_date") or "",
            "content": (x.get("content") or "")[:400],
            "score": x.get("score"),
        })

    answer = body.get("answer") or ""
    lines = [f"Tavily 联网检索「{q}」找到 {len(rows)} 条（topic={topic}，depth={depth}）："]
    if topic == "finance" and answer:
        lines.append(f"Tavily 简要回答（需对照来源核验）：{answer}")
    for i, x in enumerate(rows, 1):
        head = f"[{i}] {x['title']}"
        if x["published_date"]:
            head += f"（发布时间：{x['published_date']}）"
        lines.append(f"{head}\nURL: {x['url']}\n{x['content']}")
    if topic == "finance":
        lines.append("股价随时变动，上面的发布时间就是这条行情的时间点；"
                     "回答必须写明来源标题、URL 与发布时间，不要当成交易所实时行情。"
                     "不做投资建议、不预测涨跌。")
    else:
        lines.append("只依据以上网页回答，引用时写明来源标题与 URL。"
                     "网页内容可能过时；涉及年报数字请用 search_report 核对。")

    return {
        "ok": True, "error_type": None, "latency_ms": r.latency_ms,
        "content": "\n\n".join(lines),
        "data": {"results": rows, "query": q, "topic": topic,
                 "time_range": tr, "answer": answer},
    }
