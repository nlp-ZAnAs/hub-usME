"""
切块层：网页粗正文 → 可检索 chunk

职责：fetch 抽出的正文带列表符号/空行/噪声，切成语义完整的块。
输出：[{content, url, fetched_at, page_id, chunk_id}]

设计取舍（复用 week10 切块思想，但网页更简单）：
  - 网页没有表格按行分段那套复杂逻辑（fetch 抽的是纯文本）
  - 按段落切（空行分段）优先，段太长再按字符切——保留语义边界
  - 每块盖 url/fetched_at/page_id，溯源时能回到来源网页
"""

import re

DEFAULT_TARGET = 500   # 目标字符数（复用 week10 中值）
DEFAULT_MIN = 80       # 太短的尾巴并回上一块


def clean_text(text: str) -> str:
    """清洗 trafilatura 残留噪声：列表符号、多余空行、行首空白。"""
    lines = []
    for line in text.splitlines():
        s = line.strip()
        # 去掉 markdown 列表符号 "- " / "* " / "1. " 但保留内容
        s = re.sub(r"^[-*]\s+", "", s)
        s = re.sub(r"^\d+\.\s+", "", s)
        if s:
            lines.append(s)
    # 合并连续空行为单个空行（段落分隔）
    return "\n".join(lines)


def _split_long(text: str, target: int) -> list[str]:
    """把超长段落按字符切，尽量在句号处断。"""
    if len(text) <= target:
        return [text]
    parts = []
    buf = ""
    for sent in re.split(r"(?<=[。！？!?])", text):
        if len(buf) + len(sent) > target and buf:
            parts.append(buf.strip())
            buf = ""
        buf += sent
    if buf.strip():
        parts.append(buf.strip())
    return parts


def chunk_page(page: dict, target: int = DEFAULT_TARGET, min_len: int = DEFAULT_MIN) -> list[dict]:
    """
    把一个 fetch 结果（dict）切成多个 chunk。

    page: {url, text, fetched_at, html_sha256}
    返回: [{content, url, fetched_at, page_id, chunk_id}, ...]
    """
    page_id = page["html_sha256"][:16]  # 用指纹前16位当页 id，稳定可复现
    text = clean_text(page["text"])
    if not text:
        return []

    # 先按空行分段落，超长段落再按句号切
    pieces = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if para:
            pieces.extend(_split_long(para, target))

    # 短尾巴并回上一块，避免裸碎片
    # 注意：不能写 pieces[-2] += "\n" + pieces.pop()——pop 先执行，
    # 若原本只有 2 块，pop 后剩 1 块，pieces[-2] 会越界。先 pop 再拼上一块。
    if len(pieces) > 1 and len(pieces[-1]) < min_len:
        tail = pieces.pop()
        pieces[-1] += "\n" + tail

    return [
        {
            "content": p,
            "url": page["url"],
            "fetched_at": page["fetched_at"],
            "page_id": page_id,
            "chunk_id": f"{page_id}_{i:03d}",
        }
        for i, p in enumerate(pieces)
    ]


if __name__ == "__main__":
    demo = {
        "url": "https://example.com",
        "text": "- 2025\n  - 深耕垂直场景\n  - 蓝海大模型2.0发布\n\n营业收入28.27亿元，同比增长8.44%。净利润5.67亿元。",
        "fetched_at": "2026-12-17T18:00:00+08:00",
        "html_sha256": "a" * 64,
    }
    for c in chunk_page(demo):
        print(f"[{c['chunk_id']}] {c['content'][:60]}")
