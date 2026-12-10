# -*- coding: utf-8 -*-
"""
工具 2：12 类语种识别（复用第 3 周自训模型 week03/langid_rnn_v12.pt）。

支持 12 个语种：
  ar(阿拉伯语), en(英语), es(西班牙语), hi(印地语), ja(日语), ko(韩语),
  pt(葡萄牙语), ru(俄语), th(泰语), tr(土耳其语), vi(越南语), zh(中文)
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

LANG_NAMES_ZH = {
    "ar": "阿拉伯语",
    "en": "英语",
    "es": "西班牙语",
    "hi": "印地语",
    "ja": "日语",
    "ko": "韩语",
    "pt": "葡萄牙语",
    "ru": "俄语",
    "th": "泰语",
    "tr": "土耳其语",
    "vi": "越南语",
    "zh": "中文",
}

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "week03" / "langid_rnn_v12.pt"
)


def _normalize(text: str) -> str:
    """与 week03 训练时严格一致：NFKC 归一化 + 小写 + 保留字母(L)与组合标记(M)。"""
    t = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in t if unicodedata.category(c)[0] in ("L", "M"))


def _encode(text: str, vocab: dict[str, int], maxlen: int) -> tuple[list[int], str]:
    norm = _normalize(text)
    ids = [vocab.get(ch, 1) for ch in norm][:maxlen]
    ids += [0] * (maxlen - len(ids))
    return ids, norm


class LangIDClassifier(nn.Module):
    """与 week03/train_langid_cls_v12.py 保持一致的字符级 RNN 分类器。"""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1)
        h, _ = self.rnn(self.embedding(x))
        h = h.masked_fill(~mask, -1e9)
        pooled = h.max(dim=1)[0]
        pooled = self.dropout(self.norm(pooled))
        return self.fc(pooled)


@lru_cache(maxsize=1)
def _load_langid_bundle(model_path_str: str = str(DEFAULT_MODEL_PATH)):
    path = Path(model_path_str)
    if not path.exists():
        raise FileNotFoundError(
            f"未找到第 3 周语种识别模型权重：{path}。请确认 week03/langid_rnn_v12.pt 存在。"
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    vocab = ckpt["vocab"]
    labels = ckpt["labels"]
    maxlen = int(ckpt["maxlen"])

    model = LangIDClassifier(
        vocab_size=len(vocab),
        num_classes=len(labels),
        embed_dim=int(ckpt["embed_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab, labels, maxlen


def detect_language(text: str, top_k: int = 3) -> dict[str, Any]:
    """使用 week03 训练好的 12 语种 RNN 模型识别输入文本的语言。"""
    t0 = time.perf_counter()
    raw = (text or "").strip()
    if not raw:
        return {
            "ok": False,
            "content": (
                "语种识别失败：输入 text 为空。"
                "请传入一段待识别的非空文本，例如 '저는 한국 음식을 아주 좋아합니다.'。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    top_k = max(1, min(int(top_k), 12))

    try:
        model, vocab, labels, maxlen = _load_langid_bundle()
    except Exception as e:
        return {
            "ok": False,
            "content": (
                f"语种识别模型加载失败：{e}。"
                "请告知用户本地 week03/langid_rnn_v12.pt 不可用，不要凭空编造模型置信度。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    ids, norm = _encode(raw, vocab, maxlen)
    if not norm:
        return {
            "ok": False,
            "content": (
                f"无法识别语种：输入 '{raw}' 归一化后不含任何字母或文字字符（可能全是数字、标点或符号）。"
                "请向用户说明无法从纯数字/标点判断语种，或请用户补充包含文字的句子。"
            ),
            "error_type": "empty",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    with torch.no_grad():
        logits = model(torch.tensor([ids], dtype=torch.long))
        probs = torch.softmax(logits, dim=1)[0]
        top_probs, top_indices = probs.topk(min(top_k, len(labels)))

    candidates = []
    for p, idx in zip(top_probs.tolist(), top_indices.tolist()):
        code = labels[idx]
        candidates.append({
            "code": code,
            "name_zh": LANG_NAMES_ZH.get(code, code),
            "prob": round(p, 4),
        })

    best = candidates[0]
    top_str = "，".join(
        f"{c['code']}({c['name_zh']}): {c['prob']:.2%}" for c in candidates
    )
    unk_count = sum(1 for ch in norm[:maxlen] if ch not in vocab)
    unk_note = f"（注：有 {unk_count} 个字符未在训练词表中）" if unk_count else ""

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "ok": True,
        "content": (
            f"语种识别完成（模型：week03/langid_rnn_v12.pt，支持 12 语种）\n"
            f"输入文本：{raw}\n"
            f"预测语种：{best['name_zh']} ({best['code']})，置信度：{best['prob']:.2%}{unk_note}\n"
            f"Top-{len(candidates)} 分布：{top_str}"
        ),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {
            "text": raw,
            "language": best["code"],
            "language_zh": best["name_zh"],
            "confidence": best["prob"],
            "top_k": candidates,
        },
    }
