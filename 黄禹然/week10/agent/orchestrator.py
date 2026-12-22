"""
编排层：串起整条链，带"证据够不够"判断

两种运行模式（评测可控性的关键）：
  - live  ：真实联网搜索（search.py + fetch.py）—— 在线问答
  - snapshot：从冻结快照池读网页 —— 评测（不调 Tavily，分数可复现）

流程：问题 → 取网页 → 切块 → 建索引 → 检索 → 生成 → 溯源
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import search as search_mod
import fetch as fetch_mod
import chunk as chunk_mod
import index as index_mod
import retrieve as retrieve_mod
import llm as llm_mod
import cite as cite_mod


def get_pages(question: str, mode: str = "live", snapshot: dict | None = None) -> list[dict]:
    """取网页：live 联网搜+抓，snapshot 从冻结池读。"""
    if mode == "snapshot":
        # 评测模式：直接用快照池里预抓好的页面（不联网）
        assert snapshot is not None, "snapshot 模式必须传快照"
        return snapshot["pages"]

    # live 模式：搜索 + 抓取
    candidates = search_mod.search(question, top_k=5)
    pages = []
    for c in candidates:
        try:
            pages.append(fetch_mod.fetch(c["url"]))
        except Exception as e:
            # 单个网页抓失败就跳过，不让它拖垮整条链（防御性）
            print(f"  [跳过] {c['url']}: {e}")
            continue
    return pages


def answer(question: str, mode: str = "live", snapshot: dict | None = None) -> dict:
    """完整跑一遍：返回答案 + 引用 + 溯源结果 + 各阶段中间产物。"""
    pages = get_pages(question, mode=mode, snapshot=snapshot)
    if not pages:
        return {"answer": "查不到相关信息", "grounded": True, "stage": "no_pages"}

    # 切块
    chunks = []
    for p in pages:
        chunks.extend(chunk_mod.chunk_page(p))
    if not chunks:
        return {"answer": "查不到相关信息", "grounded": True, "stage": "no_chunks"}

    # 建索引（每次问答建临时索引，评测规模小可接受）
    idx_dir = config.INDEX_TMP / "current"
    index_mod.build_index(chunks, idx_dir)

    # 检索
    retriever = retrieve_mod.Retriever(idx_dir)
    hits = retriever.search(question, top_k=5)

    # 生成 + 溯源
    gen = llm_mod.generate(question, hits)
    verification = cite_mod.verify(gen)

    return {
        "question": question,
        "answer": gen["answer"],
        "sources": gen["sources"],
        "grounded": verification["grounded"],
        "cited_urls": verification["cited_urls"],
        "fabricated": verification["fabricated"],
        "n_pages": len(pages),
        "n_chunks": len(chunks),
        "top_hits": [h["chunk"]["chunk_id"] for h in hits],
        "stage": "ok",
    }


if __name__ == "__main__":
    if config.check(need_llm=True, need_search=True):
        print("配置不全")
        raise SystemExit(1)
    r = answer("萤石网络2025上半年营业收入是多少？", mode="live")
    print("答案：", r["answer"])
    print("溯源：", r["grounded"], "引用：", r["cited_urls"])
