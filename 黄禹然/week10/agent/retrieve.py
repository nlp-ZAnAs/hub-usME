"""
检索层：query → Top-K 证据块（向量 + BM25 + RRF 融合）

复用 week10 核心逻辑：
  - 非对称编码：查询带指令，文档不带（bge-small 要求）
  - RRF 按排名融合，每路等权一票
  - 不做 company/year 过滤（联网语料没有这俩字段）
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import index as idx_mod

QUERY_INSTRUCTION = idx_mod.QUERY_INSTRUCTION


def rrf_fuse(rank_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """RRF 融合：score = Σ 1/(k+rank)，rank 从 1 数。"""
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class Retriever:
    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.chunks = json.loads((self.index_dir / "chunks.json").read_text(encoding="utf-8"))
        self._embedder = None

        import faiss
        import numpy as np
        # 对称于写入端：faiss.read_index 底层 fopen 处理不了中文路径，
        # 用 Python 读 bytes → np.uint8 数组 → 反序列化。
        # 注意 deserialize_index 要的是 ndarray，不是 Python bytes。
        raw = (self.index_dir / "faiss.bin").read_bytes()
        self.faiss_index = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8))
        with open(self.index_dir / "bm25.pkl", "rb") as f:
            payload = pickle.load(f)
        self.bm25 = payload["bm25"]
        self.bm25_tokens = payload["tokens"]

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = idx_mod.get_embedder()
        return self._embedder

    def vector_search(self, query: str, top_k: int = 10) -> list[int]:
        # 非对称编码：查询侧拼指令（和训练/建索引配对）
        qv = self.embedder.encode(
            [f"{QUERY_INSTRUCTION}{query}"], normalize_embeddings=True
        ).astype("float32")
        scores, idxs = self.faiss_index.search(qv, top_k)
        return [int(i) for i in idxs[0] if i >= 0]

    def bm25_search(self, query: str, top_k: int = 10) -> list[int]:
        import jieba
        jieba.setLogLevel(30)
        tokens = [t for t in jieba.lcut(query) if t.strip()]
        scores = self.bm25.get_scores(tokens)
        return sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]

    def search(self, query: str, top_k: int = 5, recall_k: int = 20,
               mode: str = "hybrid") -> list[dict]:
        """
        mode: vector | bm25 | hybrid
        返回 [{chunk, rank, score, source}]
        """
        v = self.vector_search(query, recall_k)
        b = self.bm25_search(query, recall_k)

        if mode == "vector":
            ranked = [(i, 1.0) for i in v]
        elif mode == "bm25":
            ranked = [(i, 1.0) for i in b]
        else:
            ranked = rrf_fuse([v, b])

        hits = []
        for rank, (doc_id, score) in enumerate(ranked[:top_k], start=1):
            c = self.chunks[doc_id]
            hits.append({
                "chunk": c,
                "rank": rank,
                "score": round(float(score), 6),
                "source": c["url"],
            })
        return hits


if __name__ == "__main__":
    import config
    r = Retriever(config.INDEX_TMP / "selftest")
    for h in r.search("萤石网络营收是多少", top_k=3):
        print(f"#{h['rank']} {h['chunk']['content'][:50]} ({h['score']})")
