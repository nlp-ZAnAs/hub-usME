# -*- coding: utf-8 -*-
"""工具二：联网搜索（DeepSeek 网页搜索 API）。

接口就是文档里那一个：POST /v1/tools/search
    {"query": "...", "count": 10, "need_content": true}
返回结构化结果列表（title / url / site_name / date / summary / content）。

这里只做三件事：
  1. 把 query 收干净（接口限制 1~128 字符）；
  2. 结果裁剪成模型能吃的长度（content 可能很长，全塞进去就是烧 token）；
  3. 编号 + 带 URL，让模型能给出可点开的引用。

不在这里做「总结」：检索工具只负责把资料取回来，总结是模型的事。
"""

from __future__ import annotations

import time

import requests

import config
from agent import messages as msg
from tools import base

TAG = "联网搜索"
MAX_ITEMS = 8
MAX_CHARS_PER_ITEM = 900


def _clean_query(q: str) -> str:
    q = " ".join((q or "").split())
    return q[:128]


def search_web(query: str = "", count: int = 5, need_content: bool = True,
               api_key: str | None = None, timeout: int | None = None) -> base.Result:
    t0 = time.perf_counter()
    query = _clean_query(query)
    if not query:
        return base.Result(False,
                           msg.param_block("search_web", "query", "1~128 字符的字符串",
                                           query, '{"query": "DeepSeek 网页搜索 API 文档"}'),
                           {}, "param", base._ms(t0))

    key = (api_key if api_key is not None else config.DEEPSEEK_API_KEY) or ""
    if not key:
        return base.fail(
            msg.fail_block(TAG, "没有配置 DEEPSEEK_API_KEY",
                           ["把 Key 写进环境变量，或 week10/secret.env",
                            "只想看本地知识问答的话，用 --mode local 启动"]),
            t0, {"query": query})

    try:
        count = max(1, min(int(count or 5), 50))
    except (TypeError, ValueError):
        count = 5

    body = {"query": query, "count": count, "need_content": bool(need_content)}
    try:
        r = requests.post(config.SEARCH_URL,
                          headers={"Authorization": f"Bearer {key}",
                                   "Content-Type": "application/json"},
                          json=body, timeout=timeout or config.SEARCH_TIMEOUT)
    except requests.Timeout:
        return base.Result(False,
                           msg.fail_block(TAG, f"请求超时（>{timeout or config.SEARCH_TIMEOUT}s）",
                                          ["把 query 换短一点再试", "稍后重试一次"]),
                           {}, "timeout", base._ms(t0))
    except requests.RequestException as e:
        return base.fail(
            msg.fail_block(TAG, f"连不上搜索接口：{type(e).__name__}: {e}",
                           ["确认本机能访问 https://api.deepseek.com", "稍后重试一次"]),
            t0, {"query": query})

    if r.status_code != 200:
        hint = ""
        if r.status_code in (401, 403):
            hint = "Key 无效或没有这个接口的权限"
        elif r.status_code == 402:
            hint = "账户余额不足"
        elif r.status_code == 429:
            hint = "限流"
        return base.fail(
            msg.fail_block(TAG, f"接口返回 HTTP {r.status_code}{('：' + hint) if hint else ''}：{r.text[:200]}",
                           ["用本地知识库回答（--mode local）", "稍后重试"]),
            t0, {"query": query, "status": r.status_code})

    try:
        results = (r.json() or {}).get("results") or []
    except ValueError:
        return base.fail(msg.fail_block(TAG, f"返回的不是 JSON：{r.text[:200]}",
                                        ["稍后重试一次"]), t0, {"query": query})

    results = results[:MAX_ITEMS]
    if not results:
        return base.empty(
            msg.empty_block(TAG, f"「{query}」的网页结果",
                            reasons=["搜索接口没有返回任何条目", "query 可能太窄或过新"],
                            next_steps=["换一种说法（去掉引号/站点限定）再搜一次",
                                        "如果是自己笔记里的概念，改用 search_local_knowledge"]),
            t0, {"query": query, "kept": 0})

    lines = []
    for i, item in enumerate(results, start=1):
        text = (item.get("content") or item.get("summary") or item.get("snippet") or "").strip()
        text = " ".join(text.split())
        if len(text) > MAX_CHARS_PER_ITEM:
            text = text[:MAX_CHARS_PER_ITEM] + "…"
        meta = " · ".join(x for x in [item.get("site_name"), (item.get("date") or "")[:10]] if x)
        lines.append(f"[{i}] {item.get('title') or '(无标题)'}\n    {meta}\n    {item.get('url')}\n    {text}")

    content = msg.ok_block(
        TAG, f"搜到 {len(results)} 条网页结果（query=「{query}」）",
        lines=lines,
        source="DeepSeek 网页搜索 API（/v1/tools/search）",
        note="引用要用 [序号] 标在句末；只写结果里说过的事，不要补没出现的细节。网页内容可能有错，冲突时要说明。")
    return base.ok(content, t0, {"query": query, "kept": len(results),
                                 "items": [{k: item.get(k) for k in
                                            ("title", "url", "site_name", "date")}
                                           for item in results]})
