# -*- coding: utf-8 -*-
"""建索引：条目 → 向量矩阵 + 元信息。

只有 82 条、1024 维：82×1024×4B ≈ 336KB，一次全量内积不到 1ms。
所以**不用 FAISS、也不用向量库**，numpy 直接存 .npy 就够——
这是「先算自己的账」那个判断在作业里的落地：规模不到，就别急着上组件。

落盘三样东西，缺一不可：
  entries.jsonl     原文条目（和向量矩阵严格同一行号）
  embeddings.npy    归一化后的向量
  index_meta.json   模型路径 / 维度 / 条数 / 指令 / 建库时间 / 语料 SHA256
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

try:
    from . import build_corpus
    from .embedder import DEFAULT_MODEL_DIR, QUERY_INSTRUCTION, get_embedder
except ImportError:                     # pragma: no cover
    import build_corpus
    from embedder import DEFAULT_MODEL_DIR, QUERY_INSTRUCTION, get_embedder

HERE = Path(__file__).resolve().parent
INDEX_DIR = HERE / "index"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def build(index_dir: Path = INDEX_DIR, rebuild_corpus: bool = True) -> dict:
    if rebuild_corpus:
        entries = build_corpus.build()
    else:
        entries = build_corpus.load()

    emb = get_embedder()
    started = time.perf_counter()
    vectors = emb.encode([e["text"] for e in entries])
    encode_ms = int((time.perf_counter() - started) * 1000)

    # 体检：句向量最经典的静默故障是「取错 pooling 位置」，此时所有向量几乎一样长、
    # 彼此余弦都接近 1，检索永远返回同一批结果，而指标不会报错。这里先量一眼。
    sims = vectors @ vectors.T
    n = len(sims)
    off_diag = float((sims.sum() - np.trace(sims)) / (n * (n - 1)))
    distinct = float((np.sort(sims, axis=1)[:, -2]).mean())   # 每条与最近邻的平均相似度
    if distinct > 0.95:
        raise RuntimeError(
            f"向量几乎相同（最近邻平均相似度 {distinct:.3f}），八成是 pooling/padding 取错了")

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", vectors)

    meta = {
        "model_dir": str(emb.model_dir),
        "dim": int(vectors.shape[1]),
        "count": int(vectors.shape[0]),
        "normalized": True,
        "query_instruction": QUERY_INSTRUCTION,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus_sha256": _sha256(build_corpus.OUT_PATH),
        "encode_ms": encode_ms,
        "mean_pairwise_sim": round(off_diag, 4),
        "mean_nearest_sim": round(distinct, 4),
    }
    (index_dir / "index_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    meta = build()
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
