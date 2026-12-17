# -*- coding: utf-8 -*-
"""
工具 1 & 2：联网搜索（web_search）与实时新闻搜索（search_news）。

设计亮点（对齐第 9/10 周课堂原则）：
  1. 多源降级：web_search 按「可选 Tavily API → Yahoo Search（中英文主力）→ 360 搜索 →
     中文维基百科 API」顺序自动降级，规避单一免费搜索引擎反爬/限流风险；
  2. 链接还原：自动解码 Yahoo（/RU=.../）与 Bing News RSS（apiclick.aspx?url=...）
     跳转链接，向模型暴露干净的真实目标 URL，便于后续交给 fetch_webpage 抓取正文与引用；
  3. 上下文长度纪律：限制返回条数并将单条摘要裁剪至 180 字以内，防止撑爆上下文窗口。
"""

import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any

from bs4 import BeautifulSoup

from common import http_utils
from common.llm_client import load_env_files

YAHOO_WEB_URL = "https://search.yahoo.com/search"
SO360_WEB_URL = "https://www.so.com/s"
BING_NEWS_RSS_URL = "https://www.bing.com/news/search"
WIKI_ZH_API = "https://zh.wikipedia.org/w/api.php"
TAVILY_API_URL = "https://api.tavily.com/search"

WIKI_HEADERS = {
    "User-Agent": "BadouNLPStudyAgent/1.0 (https://github.com/LunarX-0246/nlp_study)",
}


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _clean_text(text: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def decode_yahoo_url(url: str) -> str:
    """将 Yahoo Search 的重定向链接（.../RU=<encoded>/RK=...）还原为真实目标 URL。"""
    if not url:
        return ""
    match = re.search(r"/RU=([^/]+)/", url)
    if match:
        target = urllib.parse.unquote(match.group(1))
        if target.startswith(("http://", "https://")):
            return target
    return url


def decode_bing_news_url(url: str) -> str:
    """将 Bing News RSS 的 apiclick.aspx 跳转链接还原为真实原文 URL。"""
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    if "bing.com" in parsed.netloc and "url" in qs and qs["url"]:
        target = urllib.parse.unquote(qs["url"][0])
        if target.startswith(("http://", "https://")):
            return target
    return url


def _search_tavily(query: str, max_results: int, api_key: str) -> tuple[list[dict[str, str]], str | None, str]:
    res = http_utils.request(
        "POST",
        TAVILY_API_URL,
        json_body={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout=10.0,
    )
    if not res.ok:
        return [], res.error_type, f"Tavily 请求失败：{res.error}"
    try:
        payload = json.loads(res.text)
    except json.JSONDecodeError as e:
        return [], "exec_error", f"Tavily 返回非合法 JSON：{e}"

    rows = []
    for item in (payload.get("results") or [])[:max_results]:
        rows.append({
            "title": _clean_text(item.get("title", ""), 100),
            "url": (item.get("url") or "").strip(),
            "snippet": _clean_text(item.get("content", ""), 180),
            "engine": "Tavily",
        })
    return rows, None, ""


def _search_yahoo_web(query: str, max_results: int) -> tuple[list[dict[str, str]], str | None, str]:
    res = http_utils.request(
        "GET",
        YAHOO_WEB_URL,
        params={"p": query},
        timeout=10.0,
        use_session=False,
    )
    if not res.ok:
        return [], res.error_type, f"Yahoo 搜索失败：{res.error}"

    soup = BeautifulSoup(res.text, "html.parser")
    rows: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for div in soup.select("div.dd.algo"):
        a = div.select_one("h3 a[href]") or div.select_one("a[href]")
        if not a or not a.get("href"):
            continue
        real_url = decode_yahoo_url(str(a["href"]))
        if not real_url.startswith(("http://", "https://")) or real_url in seen_urls:
            continue

        h3 = div.select_one("h3")
        raw_title = h3.get_text(" ", strip=True) if h3 else a.get_text(" ", strip=True)
        # 去掉 Yahoo 标题前缀里可能带上的站点域名重复文本
        title = _clean_text(raw_title, 110)
        if not title:
            continue

        seen_urls.add(real_url)
        p = div.select_one(".compText") or div.select_one("p")
        snippet = _clean_text(p.get_text(" ", strip=True) if p else "", 180)
        rows.append({
            "title": title,
            "url": real_url,
            "snippet": snippet,
            "engine": "Yahoo Search",
        })
        if len(rows) >= max_results:
            break

    return rows, None, ""


def _search_so360_web(query: str, max_results: int) -> tuple[list[dict[str, str]], str | None, str]:
    res = http_utils.request(
        "GET",
        SO360_WEB_URL,
        params={"q": query},
        timeout=8.0,
        use_session=False,
    )
    if not res.ok:
        return [], res.error_type, f"360 搜索失败：{res.error}"

    soup = BeautifulSoup(res.text, "html.parser")
    rows: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for li in soup.select("li.res-list"):
        a = li.select_one("h3 a")
        if not a:
            continue
        title = _clean_text(a.get_text(" ", strip=True), 110)
        href = str(a.get("data-mdurl") or a.get("href") or "").strip()
        if not title or not href.startswith(("http://", "https://")) or href in seen_urls:
            continue
        seen_urls.add(href)

        p = li.select_one(".res-desc") or li.select_one("p")
        snippet = _clean_text(p.get_text(" ", strip=True) if p else "", 180)
        rows.append({
            "title": title,
            "url": href,
            "snippet": snippet,
            "engine": "360 搜索（降级源）",
        })
        if len(rows) >= max_results:
            break

    return rows, None, ""


def _search_wikipedia(query: str, max_results: int) -> tuple[list[dict[str, str]], str | None, str]:
    res = http_utils.request(
        "GET",
        WIKI_ZH_API,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": max_results,
            "utf8": 1,
        },
        headers=WIKI_HEADERS,
        timeout=8.0,
    )
    if not res.ok:
        return [], res.error_type, f"维基百科搜索失败：{res.error}"
    try:
        payload = json.loads(res.text)
    except json.JSONDecodeError as e:
        return [], "exec_error", f"维基百科返回非合法 JSON：{e}"

    items = ((payload.get("query") or {}).get("search") or [])[:max_results]
    rows: list[dict[str, str]] = []
    for it in items:
        title = (it.get("title") or "").strip()
        raw_snip = it.get("snippet") or ""
        snip = _clean_text(BeautifulSoup(raw_snip, "html.parser").get_text(" ", strip=True), 180)
        url = "https://zh.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        rows.append({
            "title": title,
            "url": url,
            "snippet": snip,
            "engine": "中文维基百科（降级源）",
        })
    return rows, None, ""


def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """联网检索网页信息，支持多源自动降级并返回带真实链接的结构化摘要。"""
    t0 = time.perf_counter()
    q = (query or "").strip()
    if not q:
        return {
            "ok": False,
            "content": (
                "联网搜索失败：query 为空。"
                "请传入精炼的搜索关键词，例如 'Python 3.13 新特性' 或 '珠穆朗玛峰 最新官方高程'。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    limit = max(1, min(int(max_results or 5), 10))
    load_env_files()
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()

    errors: list[str] = []
    rows: list[dict[str, str]] = []
    engine_used = ""
    last_err_type = "exec_error"

    if tavily_key:
        rows, err_type, err_msg = _search_tavily(q, limit, tavily_key)
        if rows:
            engine_used = "Tavily Search"
        elif err_msg:
            errors.append(err_msg)
            last_err_type = err_type or last_err_type

    if not rows:
        rows, err_type, err_msg = _search_yahoo_web(q, limit)
        if rows:
            engine_used = "Yahoo Search"
        elif err_msg:
            errors.append(err_msg)
            last_err_type = err_type or last_err_type

    if not rows:
        rows, err_type, err_msg = _search_so360_web(q, limit)
        if rows:
            engine_used = "360 搜索（自动降级）"
        elif err_msg:
            errors.append(err_msg)
            last_err_type = err_type or last_err_type

    if not rows:
        rows, err_type, err_msg = _search_wikipedia(q, limit)
        if rows:
            engine_used = "中文维基百科 API（自动降级）"
        elif err_msg:
            errors.append(err_msg)
            last_err_type = err_type or last_err_type

    latency_ms = int((time.perf_counter() - t0) * 1000)

    if not rows:
        if errors:
            return {
                "ok": False,
                "content": (
                    f"联网搜索失败：所有搜索源均未成功（{'；'.join(errors)}）。\n"
                    "下一步建议：换更简短的关键词重试；若仍失败请如实告知用户暂时无法联网获取结果，不要编造。"
                ),
                "error_type": last_err_type,
                "latency_ms": latency_ms,
                "data": None,
            }
        return {
            "ok": False,
            "content": (
                f"未搜索到与「{q}」相关的网页结果。\n"
                "可能原因：关键词过长或包含过多限定词。\n"
                "下一步建议：精简为 2~4 个核心词重试，或改用 search_news 查询近期新闻。"
            ),
            "error_type": "empty",
            "latency_ms": latency_ms,
            "data": None,
        }

    lines = [
        f"联网搜索完成（来源：{engine_used}，查询时间：{_now_str()}，共返回 {len(rows)} 条）",
        f"查询词：{q}",
        "",
    ]
    for idx, item in enumerate(rows, 1):
        lines.append(f"[{idx}] {item['title']}")
        lines.append(f"    链接：{item['url']}")
        if item["snippet"]:
            lines.append(f"    摘要：{item['snippet']}")
    lines.append("")
    lines.append("提示：如需核验某条结果的完整细节，可把对应链接传给 fetch_webpage 抓取正文；回答时请注明参考链接。")

    return {
        "ok": True,
        "content": "\n".join(lines),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {"query": q, "engine": engine_used, "results": rows},
    }


def _format_pubdate(raw_date: str) -> str:
    if not raw_date:
        return "未知时间"
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return raw_date[:25]


def search_news(query: str, max_results: int = 5) -> dict[str, Any]:
    """通过 Bing News RSS 检索近期实时新闻资讯（标题、媒体、时间、摘要与原文链接）。"""
    t0 = time.perf_counter()
    q = (query or "").strip()
    if not q:
        return {
            "ok": False,
            "content": (
                "新闻搜索失败：query 为空。"
                "请传入明确的新闻主题关键词，例如 'DeepSeek' 或 '人工智能 开源模型'。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    limit = max(1, min(int(max_results or 5), 10))
    # 使用无共享 Cookie 请求，避免跨子域区域 Cookie 将 RSS 重定向到主页 HTML
    res = http_utils.request(
        "GET",
        BING_NEWS_RSS_URL,
        params={"q": q, "format": "rss", "setlang": "zh-hans"},
        timeout=8.0,
        use_session=False,
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)

    if not res.ok:
        return {
            "ok": False,
            "content": (
                f"新闻检索接口失败（{res.error_type}: {res.error}）。\n"
                "下一步建议：改用 web_search 补充检索，或换更简短关键词重试；若仍失败请如实说明。"
            ),
            "error_type": res.error_type,
            "latency_ms": latency_ms,
            "data": None,
        }

    xml_text = res.text.lstrip("\ufeff").strip()
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        return {
            "ok": False,
            "content": f"新闻 RSS 解析失败（{e}）。建议改用 web_search 检索该话题。",
            "error_type": "exec_error",
            "latency_ms": latency_ms,
            "data": None,
        }

    rows: list[dict[str, str]] = []
    for item in root.findall(".//item"):
        title = _clean_text(item.findtext("title") or "", 100)
        raw_link = (item.findtext("link") or "").strip()
        url = decode_bing_news_url(raw_link)
        pub_date = _format_pubdate(item.findtext("pubDate") or "")
        desc = _clean_text(item.findtext("description") or "", 180)

        source = ""
        for child in item:
            if child.tag.endswith("Source") and child.text:
                source = child.text.strip()
                break

        if not title or not url:
            continue
        rows.append({
            "title": title,
            "source": source or "未知媒体",
            "pub_date": pub_date,
            "url": url,
            "snippet": desc,
        })
        if len(rows) >= limit:
            break

    if not rows:
        return {
            "ok": False,
            "content": (
                f"未找到与「{q}」相关的近期新闻报道。\n"
                "下一步建议：缩短为更宽泛的主题词重试，或改用 web_search 查询常规网页。"
            ),
            "error_type": "empty",
            "latency_ms": latency_ms,
            "data": None,
        }

    lines = [
        f"实时新闻检索完成（来源：Bing News RSS，查询时间：{_now_str()}，共返回 {len(rows)} 条）",
        f"查询词：{q}",
        "",
    ]
    for idx, r in enumerate(rows, 1):
        lines.append(f"[{idx}] [{r['pub_date']} | {r['source']}] {r['title']}")
        lines.append(f"    链接：{r['url']}")
        if r["snippet"]:
            lines.append(f"    摘要：{r['snippet']}")
    lines.append("")
    lines.append("提示：仅返回标题与摘要，如需核对报道细节请调用 fetch_webpage；回答时请注明来源媒体、时间与链接。")

    return {
        "ok": True,
        "content": "\n".join(lines),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {"query": q, "engine": "Bing News RSS", "results": rows},
    }
