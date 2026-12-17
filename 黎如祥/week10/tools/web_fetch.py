# -*- coding: utf-8 -*-
"""
工具 3：网页正文抓取与阅读（fetch_webpage）。

配合 web_search / search_news 实现「先搜线索 → 再进页面读正文」的两步联网调研：
  1. SSRF 安全校验：仅允许公网 http/https，拦截 localhost、内网 IP 与非法协议；
  2. 正文清洗：移除脚本/样式/导航/页脚等噪声，优先提取 <article>/<main> 主内容；
  3. 长度裁剪：按 max_chars 截断并标明原文总长度，防止单页 HTML 撑爆模型上下文。
"""

import ipaddress
import re
import socket
import time
import urllib.parse
from typing import Any

from bs4 import BeautifulSoup

from common import http_utils

_BLOCKED_HOSTS = {"localhost", "localhost.localdomain"}
_NOISE_TAGS = ("script", "style", "noscript", "svg", "iframe", "nav", "footer", "aside", "form")


_FAKE_IP_NET = ipaddress.ip_network("198.18.0.0/15")


def _is_unsafe_ip(ip_str: str, *, allow_proxy_fake_ip: bool = False) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    # 桌面代理 TUN/Fake-IP 模式下，公网域名会被 DNS 映射到 198.18.0.0/15（RFC 2544）
    if allow_proxy_fake_ip and isinstance(ip, ipaddress.IPv4Address) and ip in _FAKE_IP_NET:
        return False
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str) -> str | None:
    """校验 URL 合法性与公网安全性；返回 None 表示通过，否则返回具体拒绝原因。"""
    raw = (url or "").strip()
    if not raw:
        return "URL 不能为空，请传入完整的 http:// 或 https:// 网页地址。"

    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        return f"仅支持 http/https 协议，当前协议为 '{parsed.scheme or '空'}'。"

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return "URL 缺少有效域名或主机名。"

    if host in _BLOCKED_HOSTS or host.endswith((".local", ".internal", ".localhost")):
        return f"安全策略拒绝访问本机或内网域名 '{host}'（防 SSRF）。"

    # 若主机名本身是 IP 字面量，严格拦截所有私有/回环/保留段
    if _is_unsafe_ip(host, allow_proxy_fake_ip=False):
        return f"安全策略拒绝访问私有/回环 IP 地址 '{host}'（防 SSRF）。"

    # 对公网域名做 DNS 解析检查，拦截指向真实内网/回环的 DNS 重绑定，同时兼容代理 Fake-IP
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in infos:
            ip_addr = info[4][0]
            if _is_unsafe_ip(ip_addr, allow_proxy_fake_ip=True):
                return f"安全策略拒绝访问解析到内网/回环 IP（{ip_addr}）的地址 '{host}'（防 SSRF）。"
    except socket.gaierror:
        return f"无法解析域名 '{host}'，请检查链接拼写是否来自真实搜索结果。"

    return None


def _extract_readable_text(html: str) -> tuple[str, str]:
    """从 HTML 提取页面标题与清洗后的正文文本。"""
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()

    for tag in soup(_NOISE_TAGS):
        tag.decompose()

    # 优先选取语义化正文容器，长度过短时回退整个 body
    main_node = None
    for selector in ("article", "main", "[role='main']", "#content", ".content"):
        cand = soup.select_one(selector)
        if cand and len(cand.get_text(" ", strip=True)) >= 200:
            main_node = cand
            break

    target = main_node or soup.body or soup
    raw_lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in target.get_text("\n").splitlines()
    ]
    clean_lines = [line for line in raw_lines if len(line) >= 2]
    text = "\n".join(clean_lines)
    return title, text


def fetch_webpage(url: str, max_chars: int = 2500) -> dict[str, Any]:
    """抓取指定公网 URL 的网页正文并返回裁剪后的纯文本。"""
    t0 = time.perf_counter()
    target_url = (url or "").strip()
    limit = max(300, min(int(max_chars or 2500), 5000))

    err = validate_public_url(target_url)
    if err:
        return {
            "ok": False,
            "content": (
                f"网页抓取被拒绝：{err}\n"
                "请改用 web_search 或 search_news 返回的公网 https:// 链接，不要编造或访问内网地址。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    res = http_utils.request("GET", target_url, timeout=10.0, retries=1)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    if not res.ok:
        return {
            "ok": False,
            "content": (
                f"网页抓取失败：{target_url} 返回错误（{res.error_type}: {res.error}）。\n"
                "可能原因：目标网站防爬虫拦截（403/429）、链接失效或响应超时。\n"
                "下一步建议：改抓搜索结果中的其他参考链接，或直接基于已有搜索摘要作答并说明该页面无法访问。"
            ),
            "error_type": res.error_type,
            "latency_ms": latency_ms,
            "data": None,
        }

    ctype = (res.content_type or "").lower()
    if ctype and not any(k in ctype for k in ("text/", "html", "xml", "json")):
        return {
            "ok": False,
            "content": (
                f"无法提取正文：目标链接内容类型为 '{ctype}'（非文本/HTML 网页）。"
                "请选择 HTML 网页链接重试。"
            ),
            "error_type": "exec_error",
            "latency_ms": latency_ms,
            "data": None,
        }

    title, body = _extract_readable_text(res.text)
    if len(body) < 30:
        return {
            "ok": False,
            "content": (
                f"网页正文为空或过短（仅 {len(body)} 字符）：{res.url}。\n"
                "可能原因：页面强依赖前端 JavaScript 渲染或需要登录。\n"
                "下一步建议：换用搜索结果中的其他静态文档/百科链接重试。"
            ),
            "error_type": "empty",
            "latency_ms": latency_ms,
            "data": None,
        }

    truncated = len(body) > limit
    excerpt = body[:limit].rstrip() + ("\n……（正文已截断）" if truncated else "")

    header = (
        f"网页正文抓取完成（耗时：{latency_ms} ms，原文提取 {len(body)} 字，"
        f"{'已截取前 ' + str(limit) + ' 字' if truncated else '完整返回'}）\n"
        f"标题：{title or '无标题'}\n"
        f"最终链接：{res.url}\n"
        f"--- 正文内容 ---\n"
        f"{excerpt}"
    )
    return {
        "ok": True,
        "content": header,
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {
            "url": res.url,
            "title": title,
            "total_chars": len(body),
            "truncated": truncated,
            "text": excerpt,
        },
    }
