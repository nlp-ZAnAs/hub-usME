"""
DeepSeek 官方 Search API 包装：把「联网搜索」做成 Agent 可调用的工具。

端点：POST https://api.deepseek.com/v1/tools/search
文档：https://api-docs.deepseek.com/guides/search/

为什么单独一个工具、不塞进 search_report：
  search_report 检索的是【本课年报语料】，每段都带「公司 年份 页码」，答案可源到页；
  联网搜索拿到的是【公开网页】，只有 URL 与发布日期。两者的可信度与用途不同，
  写进同一个工具模型就分不清该信谁，所以它是第三个工具，描述里明确写了分工。

配置（复用 LLM 客户端那套，不新增必填项）：
  LLM_API_KEY / DEEPSEEK_API_KEY   Search API 与模型共用同一个 key（按成功请求计费）
  LLM_BASE_URL                     默认 https://api.deepseek.com
  WEB_SEARCH_BASE_URL              可选；只想给搜索单独换网关时用
                                   （有些网关只代理 chat/completions，不代理 /v1/tools/search）

返回约定与其它工具一致：
  {"ok": bool, "content": str, "error_type": str|None, "latency_ms": int, "data": dict}
  「查不到」→ ok=True, error_type="empty"；「接口坏了 / 没配 key」→ ok=False,
  error_type="exec_error"。这个区分是故意的（与 tools/rag.py 同一套约定）：
  前者让模型如实说没有，后者让模型知道是工具的问题、可以换路或如实报告。
"""

from __future__ import annotations

import os
import time

import requests

DEFAULT_BASE_URL = "https://api.deepseek.com"
SEARCH_PATH = "/v1/tools/search"
DEFAULT_TIMEOUT = 20.0     # 联网搜索比普通接口慢，5s 会误杀
MAX_RETRIES = 2            # 只对 408 / 429 / 5xx 重试；其它 4xx 重试也是白搭
RETRY_WAIT = 0.8

MAX_COUNT = 10             # API 允许 1~50；这里收敛到 10，是为了控制上下文长度
SUMMARY_LIMIT = 400        # 每条结果摘要最多保留多少字符
CONTENT_LIMIT = 1200       # need_content=True 时正文最多保留多少字符

# 官方文档列出的错误码；带上含义，模型（和读日志的人）才知道下一步该干嘛
_STATUS_HINT = {
    400: "请求参数不合法（query 需 1~10000 字符且不能全是空白，count 需 1~50）",
    401: "API Key 缺失或无效（检查 LLM_API_KEY / DEEPSEEK_API_KEY；Search API 与模型共用同一个 key）",
    402: "账户余额不足（Search API 按成功请求计费）",
    403: "请求被安全策略拒绝",
    404: "搜索接口不存在（base_url 可能指向了不支持 Search API 的网关）",
    408: "读取请求体超时",
    413: "请求体过大",
    429: "触发限流（Search API 账号级上限 100 QPS）",
    500: "服务端内部错误",
    504: "下游请求超时",
}


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def _api_key() -> str:
    return (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip()


def _base_url() -> str:
    """搜索接口的 base_url。去掉末尾的 / 和 /v1（文档里的路径自己带 /v1）。"""
    raw = (os.getenv("WEB_SEARCH_BASE_URL")
           or os.getenv("LLM_BASE_URL")
           or DEFAULT_BASE_URL).strip()
    raw = raw.rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-len("/v1")]
    return raw


def _fail(content: str, error_type: str = "exec_error", ms: int = 0) -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": ms, "data": None}


def web_search(query: str, count: int = 5, need_content: bool = False) -> dict:
    """
    联网搜索，返回带标题、URL、日期、摘要的结果。

    Args:
        query: 搜索词，支持 site: / "精确短语" / after:2025 / lang:zh 等语法。
        count: 返回条数，1..10，默认 5。
        need_content: 是否附带抓取的网页正文（更长、更慢），默认 False。
    """
    t0 = time.perf_counter()

    query = (query or "").strip()
    if not query:
        return _fail("query 不能为空", "bad_args")

    key = _api_key()
    if not key:
        return _fail(
            "未配置 API Key：请设置环境变量 LLM_API_KEY（或 DEEPSEEK_API_KEY）后再用 web_search。",
            "exec_error",
        )

    try:
        n = int(count or 5)
    except (TypeError, ValueError):
        n = 5
    n = max(1, min(n, MAX_COUNT))

    url = _base_url() + SEARCH_PATH
    payload = {"query": query, "count": n, "need_content": bool(need_content)}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    resp = None
    last_err = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload,
                                 timeout=DEFAULT_TIMEOUT)
        except requests.Timeout:
            last_err, resp = "timeout", None
        except requests.RequestException as e:
            last_err, resp = f"{type(e).__name__}: {e}", None

        if resp is not None:
            # 只有 408 / 429 / 5xx 值得重试；其它 4xx 重试拿到的是同样结果
            if resp.status_code not in (408, 429) and resp.status_code < 500:
                break
            last_err = f"HTTP {resp.status_code}"
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_WAIT * (attempt + 1))

    if resp is None:
        etype = "timeout" if last_err == "timeout" else "exec_error"
        return _fail(f"搜索请求失败：{last_err}", etype, _ms(t0))

    if resp.status_code != 200:
        hint = _STATUS_HINT.get(resp.status_code, "")
        detail = ""
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                detail = (err.get("message") if isinstance(err, dict) else str(err)) or ""
        except ValueError:
            detail = resp.text[:200]
        msg = f"HTTP {resp.status_code} {hint}".strip()
        if detail:
            msg += f"：{detail}"
        etype = "timeout" if resp.status_code in (408, 504) else "exec_error"
        return _fail(f"搜索接口报错：{msg}", etype, _ms(t0))

    try:
        parsed = resp.json()
        results = (parsed.get("results") if isinstance(parsed, dict) else None) or []
    except ValueError:
        return _fail("搜索接口返回的不是合法 JSON", "exec_error", _ms(t0))

    ms = _ms(t0)
    if not results:
        return {
            "ok": True, "error_type": "empty", "latency_ms": ms,
            "content": f"联网搜索没有找到与「{query}」相关的结果。"
                       "不要凭记忆补充，如实说明没有搜到即可。",
            "data": {"query": query, "count": n, "results": []},
        }

    lines = [f"联网搜索到 {len(results)} 条结果（DeepSeek Search）："]
    clean = []
    for i, r in enumerate(results, 1):
        title = (r.get("title") or "").strip()
        link = r.get("url") or ""
        site = r.get("site_name") or ""
        date = r.get("date") or ""
        score = r.get("rerank_score")
        summary = (r.get("summary") or r.get("snippet") or "").strip().replace("\n", " ")
        body = (r.get("content") or "").strip().replace("\n", " ")

        clean.append({
            "rank": i, "title": title, "url": link, "site": site, "date": date,
            "rerank_score": score, "snippet": r.get("snippet") or "",
            "summary": r.get("summary") or "",
            "authority": r.get("authority"),
            "content": body[:CONTENT_LIMIT] if body else "",
        })

        lines.append(f"[{i}] {title}")
        lines.append(f"    URL: {link}")
        meta = []
        if site:
            meta.append(f"站点={site}")
        if date:
            meta.append(f"日期={date[:10]}")
        if isinstance(score, (int, float)):
            meta.append(f"相关度={float(score):.2f}")
        if r.get("authority") is not None:
            meta.append(f"权威度={r['authority']}")
        if meta:
            lines.append("    " + "  ".join(meta))
        if body:
            lines.append(f"    正文: {body[:CONTENT_LIMIT]}")
        elif summary:
            lines.append(f"    摘要: {summary[:SUMMARY_LIMIT]}")

    lines.append("引用时必须写出 URL；只依据以上结果回答，搜不到就说搜不到。")

    return {
        "ok": True, "error_type": None, "latency_ms": ms,
        "content": "\n".join(lines),
        "data": {"query": query, "count": n, "results": clean},
    }


if __name__ == "__main__":
    # 手工自测：python tools/web_search.py "DeepSeek V4.1 更新"
    import sys

    q = " ".join(sys.argv[1:]) or "DeepSeek V4.1 更新"
    out = web_search(q, count=3)
    print("ok=%s  error_type=%s  latency=%sms" % (out["ok"], out["error_type"], out["latency_ms"]))
    print(out["content"][:2000])
    print("data.results:", len((out.get("data") or {}).get("results") or []))
