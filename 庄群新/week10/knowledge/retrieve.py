# -*- coding: utf-8 -*-
"""检索：查询 → 向量 → 余弦 top-k。

刻意保留三样东西，好让「检索过程」在页面上看得见：
  score（相似度）、rank（第几名）、以及是否低于阈值（低置信）。
阈值不是拍脑袋定的，见 eval/selftest.py 里打印的分数分布。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:                                    # 既支持 python knowledge/retrieve.py，也支持包内导入
    from . import build_corpus
    from .embedder import DEFAULT_MODEL_DIR, QUERY_INSTRUCTION, get_embedder
except ImportError:                     # pragma: no cover
    import build_corpus
    from embedder import DEFAULT_MODEL_DIR, QUERY_INSTRUCTION, get_embedder

HERE = Path(__file__).resolve().parent
INDEX_DIR = HERE / "index"

# 低于这个分就不往上下文里塞：宁可告诉模型「词库里没有」，也不要给它一段不相关的字。
# 0.50 不是拍脑袋：eval/selftest.py 里量过——16 道正题 top1 分数 0.648~0.881，
# 5 道无关题 top1 只有 0.20~0.344。0.50 落在两个分布中间，且留了余量。
DEFAULT_MIN_SCORE = 0.50


class Retriever:
    def __init__(self, index_dir: Path = INDEX_DIR):
        self.index_dir = Path(index_dir)
        self.entries = build_corpus.load()
        self.vectors = np.load(self.index_dir / "embeddings.npy")
        self.meta = json.loads((self.index_dir / "index_meta.json").read_text(encoding="utf-8"))
        if len(self.entries) != self.vectors.shape[0]:
            raise RuntimeError(
                f"索引与条目数不一致：entries={len(self.entries)} vectors={self.vectors.shape[0]}；"
                "请重跑 knowledge/build_index.py")

    def search(self, query: str, top_k: int = 4, min_score: float = DEFAULT_MIN_SCORE) -> list[dict]:
        q = get_embedder().encode_query(query, self.meta.get("query_instruction", QUERY_INSTRUCTION))
        scores = self.vectors @ q                                  # 都归一化过 → 内积即余弦
        order = np.argsort(-scores)[: max(1, top_k)]
        hits = []
        for rank, idx in enumerate(order, start=1):
            score = float(scores[idx])
            hits.append({**self.entries[int(idx)], "score": round(score, 4), "rank": rank,
                         "low_confidence": score < min_score})
        return hits


_SINGLETON: Retriever | None = None


def get_retriever(index_dir: Path = INDEX_DIR) -> Retriever:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = Retriever(index_dir)
    return _SINGLETON


def main() -> int:
    import sys
    query = sys.argv[1] if len(sys.argv) > 1 else "BiEncoder 和 CrossEncoder 有什么区别"
    for h in get_retriever().search(query, top_k=5):
        flag = "  (低)" if h["low_confidence"] else ""
        print(f'{h["score"]:.4f}  {h["term"]}{flag}  — {h["plain"][:60]}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
