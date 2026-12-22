# -*- coding: utf-8 -*-
"""语料构建：Markdown 表格 → 一条一条的知识条目（jsonl）。

为什么先做这一步，而不是把整篇 Markdown 切块入库：
  1. 这份语料的天然单位是「一个术语」，表格一行就是一个完整答案；
  2. 按行入库，检索返回的东西本身就是「术语 + 解释 + 易混点」，模型不用再猜哪句是定义；
  3. 条目化之后才有可判定的评测口径（命中哪个术语），切块做不到。

语料来源是固定的（knowledge/corpus/ai_terms.md），所以本脚本是幂等的：
同样的 Markdown 永远产出同样的 jsonl，可以直接进回归。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS_DIR = HERE / "corpus"
MD_PATH = CORPUS_DIR / "ai_terms.md"
OUT_PATH = CORPUS_DIR / "entries.jsonl"

# 章节标题里的「一、」「二、」只是给人看的序号，入库时去掉
SECTION_NO = re.compile(r"^[一二三四五六七八九十]+、\s*")
# 「1. **模型架构 vs 完整模型**：...」这种易混辨析
CONFUSE_LINE = re.compile(r"^\d+\.\s*\*\*(.+?)\*\*[：:]\s*(.+)$")


def _cells(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in body.split("|")]


def _is_separator(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c)


def parse(md_text: str) -> list[dict]:
    entries: list[dict] = []
    section = "未分类"
    for raw in md_text.splitlines():
        line = raw.rstrip()

        if line.startswith("## "):
            section = SECTION_NO.sub("", line[3:].strip())
            continue

        if line.startswith("|"):
            cells = _cells(line)
            if len(cells) < 3 or _is_separator(cells) or cells[0] == "术语":
                continue
            term, plain, confusion = cells[0], cells[1], cells[2]
            entries.append({"term": term, "category": section,
                            "plain": plain, "confusion": confusion})

        m = CONFUSE_LINE.match(line.strip())
        if m:
            entries.append({"term": m.group(1).strip(), "category": section,
                            "plain": m.group(2).strip(), "confusion": ""})
    return entries


def doc_text(e: dict) -> str:
    """喂给 embedding 的文档文本：术语 + 分类 + 解释 + 易混点。

    刻意只拼这些字段，不加「第几周」之类噪声——文档侧不加任何指令前缀，
    指令只加在查询侧（非对称编码）。
    """
    parts = [f"术语：{e['term']}", f"分类：{e['category']}",
             f"解释：{e['plain']}"]
    if e["confusion"]:
        parts.append(f"易混点：{e['confusion']}")
    return "\n".join(parts)


def build(md_path: Path = MD_PATH, out_path: Path = OUT_PATH) -> list[dict]:
    entries = parse(md_path.read_text(encoding="utf-8"))
    for i, e in enumerate(entries):
        e["id"] = f"k{i + 1:03d}"
        e["text"] = doc_text(e)
        e["source"] = f"{md_path.name}#{e['category']}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return entries


def load(out_path: Path = OUT_PATH) -> list[dict]:
    with out_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    entries = build()
    cats: dict[str, int] = {}
    for e in entries:
        cats[e["category"]] = cats.get(e["category"], 0) + 1
    print(f"条目数：{len(entries)}  →  {OUT_PATH}")
    for k, v in cats.items():
        print(f"  {v:>3}  {k}")
    dup = {t for t in [e["term"] for e in entries] if [x["term"] for x in entries].count(t) > 1}
    if dup:
        print("重复术语：", "、".join(sorted(dup)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
