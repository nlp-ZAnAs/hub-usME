# -*- coding: utf-8 -*-
"""
工具 3：中文字符级语言模型分析（复用第 4 周自训模型 week04/best_model_transformer.pt）。

功能：
  1. 计算中文句子的平均交叉熵与困惑度 PPL（越低代表越符合训练语料的语言习惯 / 越通顺）；
  2. 预测该句末尾之后的下一个字 Top-K 候选及概率。
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "week04" / "best_model_transformer.pt"
)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerLM(nn.Module):
    """与 week04/transformer_lm.py 保持一致的字符级 Transformer 语言模型。"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 256,
        max_len: int = 64,
        dropout: float = 0.3,
        pos: str = "learned",
        norm_first: bool = True,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.tie_weights = tie_weights

        self.embed = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.use_learned_pos = pos == "learned"
        if self.use_learned_pos:
            self.pos_emb = nn.Embedding(max_len, d_model)
        else:
            self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size, bias=False)

        causal = torch.triu(
            torch.full((max_len, max_len), float("-inf")), diagonal=1
        )
        self.register_buffer("causal_mask", causal, persistent=False)

        if tie_weights:
            self.fc.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len = x.shape
        h = self.embed(x)
        if self.use_learned_pos:
            pos_ids = torch.arange(seq_len, device=x.device)
            h = h + self.pos_emb(pos_ids)
        else:
            h = self.pos_enc(h * math.sqrt(self.d_model))
        h = self.drop(h)
        h = self.encoder(h, mask=self.causal_mask[:seq_len, :seq_len])
        return self.fc(self.norm(h))


@lru_cache(maxsize=1)
def _load_lm_bundle(model_path_str: str = str(DEFAULT_MODEL_PATH)):
    path = Path(model_path_str)
    if not path.exists():
        raise FileNotFoundError(
            f"未找到第 4 周语言模型权重：{path}。请确认 week04/best_model_transformer.pt 存在。"
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    char2idx: dict[str, int] = ckpt["char2idx"]
    idx2char: dict[int, str] = {int(k): v for k, v in ckpt["idx2char"].items()}
    cfg = ckpt.get("args", {})

    model = TransformerLM(
        vocab_size=len(char2idx),
        d_model=int(cfg.get("d_model", 128)),
        nhead=int(cfg.get("nhead", 4)),
        num_layers=int(cfg.get("num_layers", 2)),
        dim_ff=int(cfg.get("dim_ff", 256)),
        max_len=int(cfg.get("seq_len", 64)),
        dropout=float(cfg.get("dropout", 0.3)),
        pos=str(cfg.get("pos", "learned")),
        norm_first=bool(cfg.get("norm_first", True)),
        tie_weights=bool(cfg.get("tie_weights", True)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, char2idx, idx2char


def evaluate_chinese_fluency(text: str, top_k: int = 5) -> dict[str, Any]:
    """用 week04 字符级 Transformer 语言模型计算中文文本困惑度(PPL)与下一个字预测。"""
    t0 = time.perf_counter()
    raw = (text or "").strip()
    if not raw:
        return {
            "ok": False,
            "content": (
                "语言模型分析失败：输入 text 为空。"
                "请传入至少 2 个汉字组成的中文句子，例如 '今天天气真不错'。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    top_k = max(1, min(int(top_k), 10))

    try:
        model, char2idx, idx2char = _load_lm_bundle()
    except Exception as e:
        return {
            "ok": False,
            "content": (
                f"语言模型加载失败：{e}。"
                "请告知用户本地 week04/best_model_transformer.pt 不可用，不要编造困惑度数值。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    zh_chars = [c for c in raw if "\u4e00" <= c <= "\u9fff"]
    if len(zh_chars) < 2:
        return {
            "ok": False,
            "content": (
                f"无法计算中文困惑度：输入 '{raw}' 仅包含 {len(zh_chars)} 个汉字（至少需要 2 个汉字）。"
                "该模型仅针对中文语料训练，不适用于纯英文或纯符号文本；请传入中文句子后重试。"
            ),
            "error_type": "empty",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    ids = [char2idx[c] for c in raw if c in char2idx]
    oov_chars = [c for c in raw if c not in char2idx]
    if len(ids) < 2:
        return {
            "ok": False,
            "content": (
                f"无法计算困惑度：输入 '{raw}' 中落在中文模型词表内的有效字符仅 {len(ids)} 个（至少需要 2 个）。"
                "该模型仅针对中文语料训练（词表 4000 字），请传入包含至少 2 个常见汉字的中文文本。"
            ),
            "error_type": "empty",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    # 按 max_len 窗口逐位置计算下一个字的交叉熵，支持任意长度句子
    total_nll = 0.0
    total_pred = 0
    max_len = model.max_len

    with torch.no_grad():
        if len(ids) <= max_len + 1:
            x = torch.tensor([ids[:-1]], dtype=torch.long)
            y = torch.tensor([ids[1:]], dtype=torch.long)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )
            total_nll = float(loss.item())
            total_pred = len(ids) - 1
        else:
            for pos in range(1, len(ids)):
                start = max(0, pos - max_len)
                x = torch.tensor([ids[start:pos]], dtype=torch.long)
                logits = model(x)[0, -1]
                target = torch.tensor(ids[pos], dtype=torch.long)
                total_nll += float(F.cross_entropy(logits, target).item())
                total_pred += 1

        # 预测末尾后的下一个字
        tail = torch.tensor([ids[-max_len:]], dtype=torch.long)
        next_probs = torch.softmax(model(tail)[0, -1], dim=-1)
        top_vals, top_idxs = next_probs.topk(top_k)

    avg_loss = total_nll / total_pred
    ppl = math.exp(avg_loss)

    def _display_char(ch: str) -> str:
        if ch == "\n":
            return "\\n(换行)"
        if ch == "\t":
            return "\\t(制表)"
        if ch == " ":
            return "␣(空格)"
        return ch

    next_chars = [
        {"char": idx2char[int(i)], "prob": round(float(p), 4)}
        for p, i in zip(top_vals, top_idxs)
    ]
    next_str = "，".join(
        f"「{_display_char(c['char'])}」({c['prob']:.2%})" for c in next_chars
    )
    oov_note = f"（忽略词表外字符 {len(oov_chars)} 个）" if oov_chars else ""

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "ok": True,
        "content": (
            f"中文语言模型分析完成（模型：week04/best_model_transformer.pt，字符级 Transformer）\n"
            f"输入文本：{raw}{oov_note}\n"
            f"有效字符数：{len(ids)} | 平均交叉熵：{avg_loss:.4f} | 困惑度 PPL：{ppl:.2f}（越低越通顺/越贴近语料）\n"
            f"预测下一个字 Top-{len(next_chars)}：{next_str}"
        ),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {
            "text": raw,
            "valid_chars": len(ids),
            "oov_count": len(oov_chars),
            "avg_loss": round(avg_loss, 4),
            "ppl": round(ppl, 4),
            "next_chars": next_chars,
        },
    }
