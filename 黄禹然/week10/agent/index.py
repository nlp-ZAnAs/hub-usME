"""
索引层：chunks → FAISS 向量索引 + BM25 关键词索引

复用 week10 双路思想：向量查语义、BM25 查字面。
关键差异：模型用本地 bge-small-zh-v1.5（不依赖 API）。

输出目录：data/index_tmp/<name>/
  - chunks.json    元数据（和向量行号严格对齐）
  - faiss.bin      向量索引
  - bm25.pkl       BM25 索引
  - embed_meta.json 模型信息
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# bge-small 模型路径：优先工作区内的 models/，可用 EMBED_MODEL_DIR 环境变量覆盖
import os
MODEL_DIR = Path(os.getenv("EMBED_MODEL_DIR", str(config.ROOT / "models" / "bge-small-zh-v1.5")))
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def get_embedder():
    """加载本地 sentence-transformers 模型（懒加载，全局缓存）。"""
    from sentence_transformers import SentenceTransformer
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"找不到 embedding 模型目录：{MODEL_DIR}\n"
            "请先把 bge-small-zh-v1.5 下载到这里，或设 EMBED_MODEL_DIR 环境变量。"
        )
    return SentenceTransformer(str(MODEL_DIR))


def build_index(chunks: list[dict], out_dir: Path, batch: int = 32) -> None:
    """建双路索引。"""
    import faiss
    import numpy as np
    import jieba
    from rank_bm25 import BM25Okapi

    out_dir.mkdir(parents=True, exist_ok=True)
    # 元数据和顺序严格对齐，单独存一份
    (out_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )

    # ---------- 向量路 ----------
    embedder = get_embedder()
    texts = [c["content"] for c in chunks]
    vecs = embedder.encode(texts, batch_size=batch, normalize_embeddings=True).astype("float32")
    dim = vecs.shape[1]
    index = faiss.IndexFlatIP(dim)  # 归一化后内积=余弦
    index.add(vecs)
    # 注意：faiss.write_index 底层是 C++ fopen，处理不了中文路径（如"联网Agent"），
    # 会报 "could not open ... No such file or directory"。改用 serialize_index → bytes，
    # 由 Python 的 Path.write_bytes 落盘（Python 自身正确处理 Unicode 路径）。
    (out_dir / "faiss.bin").write_bytes(faiss.serialize_index(index))
    (out_dir / "embed_meta.json").write_text(
        json.dumps({"model": str(MODEL_DIR), "dim": dim, "count": len(texts)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ---------- BM25 路 ----------
    corpus_tokens = [
        [t for t in jieba.lcut(c["content"]) if t.strip()]
        for c in chunks
    ]
    bm25 = BM25Okapi(corpus_tokens)
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "tokens": corpus_tokens}, f)

    print(f"索引完成：{len(chunks)} 块，{dim} 维 → {out_dir}")


if __name__ == "__main__":
    # 自检：造 3 个假 chunk 建索引
    demo = [
        {"content": "萤石网络2025上半年营业收入28.27亿元", "url": "u1", "fetched_at": "t", "page_id": "p1", "chunk_id": "p1_000"},
        {"content": "研发投入占营业收入比例14.95%", "url": "u1", "fetched_at": "t", "page_id": "p1", "chunk_id": "p1_001"},
        {"content": "海康威视是萤石网络控股股东，持股48%", "url": "u2", "fetched_at": "t", "page_id": "p2", "chunk_id": "p2_000"},
    ]
    build_index(demo, config.INDEX_TMP / "selftest")
