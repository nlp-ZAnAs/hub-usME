# -*- coding: utf-8 -*-
"""
HTTP 工具层公共设施：连接池复用、超时、退避重试、失败三态归一化。

参考第 9/10 周课堂 http_utils.py 设计：
  - 连接被远端重置时先重建 Session 再重试，避免复用已断 socket；
  - 将网络异常统一收敛为 timeout / exec_error，空结果交由上层业务工具判定。
"""

import time
from dataclasses import dataclass
from typing import Any

import requests

DEFAULT_TIMEOUT = 8.0
DEFAULT_RETRIES = 2
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

_SESSION = requests.Session()
_SESSION.headers.update({"Connection": "keep-alive"})


def _reset_session() -> None:
    global _SESSION
    try:
        _SESSION.close()
    except Exception:
        pass
    _SESSION = requests.Session()
    _SESSION.headers.update({"Connection": "keep-alive"})


@dataclass
class HttpResult:
    """统一的 HTTP 返回结构。"""

    ok: bool
    status_code: int = 0
    url: str = ""
    text: str = ""
    content_type: str = ""
    error_type: str | None = None
    error: str = ""
    latency_ms: int = 0


def request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
    max_bytes: int = 2 * 1024 * 1024,
    use_session: bool = True,
) -> HttpResult:
    """发起 HTTP 请求并返回结构化 HttpResult（永不抛未捕获异常）。"""
    merged_headers = {
        "User-Agent": DEFAULT_UA,
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    if headers:
        merged_headers.update(headers)

    started = time.perf_counter()
    last_err = ""

    for attempt in range(retries + 1):
        try:
            caller = _SESSION.request if use_session else requests.request
            resp = caller(
                method,
                url,
                params=params,
                json=json_body,
                headers=merged_headers,
                timeout=timeout,
                stream=True,
            )
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total >= max_bytes:
                    break
            raw = b"".join(chunks)[:max_bytes]
            resp.close()

            latency = int((time.perf_counter() - started) * 1000)
            if resp.status_code >= 400:
                return HttpResult(
                    ok=False,
                    status_code=resp.status_code,
                    url=str(resp.url),
                    error_type="exec_error",
                    error=f"HTTP {resp.status_code}",
                    latency_ms=latency,
                )

            enc = resp.encoding
            if not enc or enc.lower() == "iso-8859-1":
                enc = "utf-8"
            try:
                text = raw.decode(enc)
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="replace")
            return HttpResult(
                ok=True,
                status_code=resp.status_code,
                url=str(resp.url),
                text=text,
                content_type=resp.headers.get("Content-Type", ""),
                latency_ms=latency,
            )

        except requests.Timeout:
            last_err = "timeout"
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
                continue
        except requests.RequestException as e:
            last_err = f"{type(e).__name__}: {e}"
            _reset_session()
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
                continue

    latency = int((time.perf_counter() - started) * 1000)
    err_type = "timeout" if last_err == "timeout" else "exec_error"
    return HttpResult(
        ok=False,
        url=url,
        error_type=err_type,
        error=last_err,
        latency_ms=latency,
    )
