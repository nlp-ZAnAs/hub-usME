# -*- coding: utf-8 -*-
"""本地 embedding：Qwen3-Embedding-0.6B，只用 transformers，不引额外依赖。

为什么不用 sentence-transformers：
  这台机器的 py312 里没装它，而 Qwen3-Embedding 的句向量算法本身只有三步——
  取最后一层隐状态 → 取最后一个 token（last-token pooling）→ L2 归一化。
  模型目录里的 1_Pooling/config.json 也明写了 pooling_mode_lasttoken=true。
  三十行能做完的事，不值得为它多装一个包（还要再拉一遍 torch 依赖）。

两个容易踩的点：
  1. **last-token 不是「最后一个位置」**。padding 在右边时，最后一个位置是 pad，
     要按 attention_mask 求和算出每个样本真实的末位下标；
  2. **查询侧加指令、文档侧不加**。config_sentence_transformers.json 里
     query 有 Instruct 前缀、document 是空串——这就是所谓非对称编码，只改一边会静默掉分。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEFAULT_MODEL_DIR = Path(os.getenv(
    "QWEN3_EMBEDDING_PATH", r"D:\BaiduNetdiskDownload\Qwen3-Embedding-0.6B"))

# 模型卡给的是英文 web search 指令；这里换成贴合本任务的中文指令。
# 指令只影响查询向量，文档向量不带前缀（见上）。
QUERY_INSTRUCTION = "Instruct: 给定问题，检索能回答它的 AI 概念条目\nQuery: "


class Embedder:
    """进程内单例式使用：加载一次（0.6B，约 1.2GB），之后每次编码都是毫秒级。"""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(f"找不到 embedding 模型：{self.model_dir}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # padding 放右边：这样「最后一个真实 token」的下标正好是 mask.sum()-1。
        # 放左边就得取 L-1，两种写法混用会静默取到 pad 位（向量几乎一样，检索全乱）。
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), padding_side="right")
        self.model = AutoModel.from_pretrained(str(self.model_dir), torch_dtype=torch.float32)
        self.model.to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts: list[str], batch_size: int = 8, max_length: int = 512) -> np.ndarray:
        """返回 (n, dim) 的 float32 矩阵，已 L2 归一化（内积即余弦）。"""
        torch = self.torch
        out: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                hidden = self.model(**enc).last_hidden_state          # (b, L, d)
            last = enc["attention_mask"].sum(dim=1) - 1               # 右 padding 下的最后一个真实 token
            vec = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
            vec = torch.nn.functional.normalize(vec.float(), p=2, dim=1)
            out.append(vec.cpu().numpy())
        return np.vstack(out).astype(np.float32)

    def encode_query(self, question: str, instruction: str = QUERY_INSTRUCTION) -> np.ndarray:
        return self.encode([instruction + question])[0]


_SINGLETON: Embedder | None = None


def get_embedder(model_dir: str | Path = DEFAULT_MODEL_DIR) -> Embedder:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = Embedder(model_dir)
    return _SINGLETON
