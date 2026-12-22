"""
抓取清洗层：URL → 干净正文

职责：下载网页，只抽正文（去导航/广告/脚本）。
输出：{url, text, fetched_at, html_sha256}
      —— 这几个字段和 week10 快照池的单页结构对齐，将来直接落快照。

TODO 由学员填写：见下方 TODO 标记。
"""

import hashlib
import requests
import trafilatura
from datetime import datetime, timezone, timedelta


def fetch(url: str, timeout: int = 15) -> dict:
    """
    抓一个 URL，返回干净正文 dict。

    TODO:
      1. requests.get(url, timeout=timeout) 拿 HTML（加个 User-Agent 头）
      2. trafilatura.extract(html) 抽正文（核心：只留正文、去噪声）
      3. 算 html_sha256 = hashlib.sha256(html.encode()).hexdigest()
      4. fetched_at = 当前时间（带 +08:00 时区）
      5. 返回 {url, text, fetched_at, html_sha256}
    提示：
      import requests, trafilatura
      html = requests.get(url, headers={"User-Agent": "..."}, timeout=timeout).text
      text = trafilatura.extract(html) or ""
    """
    # === 实现 ===
    headers = {"User-Agent": "Mozilla/5.0 (compatible; NetAgent/1.0)"}
    html = requests.get(url, headers=headers, timeout=timeout).text

    # trafilatura 只抽正文，去掉导航/广告/脚本；抽不到返回 None → 用 "" 兜底
    text = trafilatura.extract(html) or ""

    html_sha256 = hashlib.sha256(html.encode("utf-8")).hexdigest()
    fetched_at = datetime.now(timezone(timedelta(hours=8))).isoformat()

    return {
        "url": url,
        "text": text,
        "fetched_at": fetched_at,
        "html_sha256": html_sha256,
    }


if __name__ == "__main__":
    # 自检：抓一个静态页，打印正文前 200 字
    test_url = "https://www.ezviz.com/cn/history.html"
    r = fetch(test_url)
    print("URL:", r["url"])
    print("sha256:", r["html_sha256"][:16], "...")
    print("正文前200字:", r["text"][:200])
