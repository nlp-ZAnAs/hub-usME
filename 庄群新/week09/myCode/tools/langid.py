# -*- coding: utf-8 -*-
"""工具 1 · 12 语种识别（复用 week03 的 langid_rnn_v12.pt）

模型：Embedding → RNN → 掩码 MaxPool → LayerNorm → Dropout → Linear
权重里自带 vocab / labels / 维度，所以这个工具是三个里唯一「零外部依赖」的：
只读一个 .pt 就能独立工作。

能力边界（必须写进工具描述，否则 agent 会当它是权威）：
  常规测试集 acc 0.9533；短文本（2~7 字符）0.845；去重音 0.763；日文去假名 0.26。
  验证集 max-prob 5% 分位 = 0.698，低于它的结果要提示「可能是没见过的语种」。
"""

import time

from agent import messages
from config import CKPT_LANGID, DEVICE
from tools.base import Result, empty, fail, ok, param

LABELS = ["ar", "en", "es", "hi", "ja", "ko", "pt", "ru", "th", "tr", "vi", "zh"]
NAMES = {
    "ar": "阿拉伯语", "en": "英语", "es": "西班牙语", "hi": "印地语",
    "ja": "日语", "ko": "韩语", "pt": "葡萄牙语", "ru": "俄语",
    "th": "泰语", "tr": "土耳其语", "vi": "越南语", "zh": "中文",
}
LOW_CONF = 0.698          # 来自 week03 README：验证集 max-prob 的 5% 分位
MAX_CHARS = 40            # 模型训练时的截断长度

_model = None
_vocab = None
_labels = None
_maxlen = MAX_CHARS


def _normalize(text: str) -> str:
    """必须和训练时完全一致：NFKC → 小写 → 只保留字母与组合符号。"""
    import unicodedata
    t = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(c for c in t if unicodedata.category(c)[0] in ("L", "M"))


def _encode(text: str) -> list[int]:
    ids = [_vocab.get(ch, 1) for ch in _normalize(text)][:_maxlen]
    return ids + [0] * (_maxlen - len(ids))


def _load():
    """懒加载 + 进程内单例：0.9MB 的模型也走同一条规矩，免得以后换成大模型时忘了。"""
    global _model, _vocab, _labels, _maxlen
    if _model is not None:
        return

    import torch
    import torch.nn as nn

    class LangIDClassifier(nn.Module):
        # 结构必须与 week03/train_langid_cls_v12.py 一致，否则 state_dict 对不上
        def __init__(self, vocab_size, num_classes, embed_dim, hidden_dim, dropout):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
            self.norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_dim, num_classes)

        def forward(self, x):
            mask = (x != 0).unsqueeze(-1)
            h, _ = self.rnn(self.embedding(x))
            h = h.masked_fill(~mask, -1e9)
            pooled = h.max(dim=1)[0]
            return self.fc(self.dropout(self.norm(pooled)))

    blob = torch.load(str(CKPT_LANGID), map_location="cpu", weights_only=False)
    _vocab = dict(blob["vocab"])
    _labels = list(blob.get("labels") or LABELS)
    _maxlen = int(blob.get("maxlen") or MAX_CHARS)

    net = LangIDClassifier(
        vocab_size=len(_vocab), num_classes=len(_labels),
        embed_dim=int(blob.get("embed_dim", 64)),
        hidden_dim=int(blob.get("hidden_dim", 64)),
        dropout=float(blob.get("dropout", 0.3)),
    )
    net.load_state_dict(blob["state_dict"])
    net.eval().to(DEVICE)
    _model = net


def detect_language(text: str, topk: int = 3) -> Result:
    t0 = time.perf_counter()
    try:
        if not isinstance(text, str) or not text.strip():
            return param(messages.param_block(
                "detect_language", "text", "非空字符串", text,
                example='text="こんにちは、今日はいい天気ですね"'), t0)

        clean = _normalize(text)
        if not clean:
            return empty(messages.empty_block(
                "语种", "可识别的文字",
                reasons=["文本里只有数字、标点或符号，没有字母/汉字/假名"],
                next_steps=["换一段包含文字的文本再识别", "如果是纯数字，说明它不属于任何语言"],
            ), t0)

        _load()
        import torch
        with torch.no_grad():
            logits = _model(torch.tensor([_encode(text)], dtype=torch.long, device=DEVICE))
            prob = torch.softmax(logits.float(), dim=1)[0].cpu()

        k = max(1, min(int(topk or 3), len(_labels)))
        vals, idxs = prob.topk(k)
        top = [{"label": _labels[int(i)], "name": NAMES.get(_labels[int(i)], "?"),
                "conf": round(float(v), 4)} for v, i in zip(vals, idxs)]
        best = top[0]
        low = best["conf"] < LOW_CONF

        lines = [
            f"最可能：{best['label']}（{best['name']}），置信度 {best['conf']:.3f}",
            "Top{}：".format(k) + "｜".join(f"{x['label']} {x['conf']:.2f}" for x in top),
            f"文本长度：{len(clean)} 个字符（模型只看前 {_maxlen} 个）",
        ]
        if low:
            lines.append(f"置信度低于 {LOW_CONF}：可能是没见过的语种，或文本太短；"
                         "不要把它当成确定结论")
        note = ("字符级 RNN，12 语种；短文本（<8 字符）、去重音文本、纯汉字日文都容易判错。"
                "它只判断「书写系统+字符分布」，不理解语义。")
        content = messages.ok_block("语种", f"{best['label']}（{best['name']}）", lines,
                                    source="week03 langid_rnn_v12.pt", note=note)

        return ok(content, t0, {"label": best["label"], "name": best["name"],
                                "conf": best["conf"], "topk": top, "low_conf": low,
                                "chars": len(clean)})
    except FileNotFoundError:
        return fail(messages.fail_block(
            "语种", f"模型文件不存在：{CKPT_LANGID}",
            ["检查 config.py 里的 CKPT_LANGID", "确认 week03 的权重还在"]), t0)
    except Exception as e:  # 模型加载/前向异常，绝不让 agent 直接崩
        return fail(messages.fail_block(
            "语种", f"{type(e).__name__}: {e}",
            ["如果是首次调用，检查 torch 是否可用", "换一条更长的文本再试一次"]), t0)


SPEC = {
    "name": "detect_language",
    "description": (
        "识别一段文本属于 12 种语言中的哪一种（ar/en/es/hi/ja/ko/pt/ru/th/tr/vi/zh），"
        "返回语种代码、中文名、置信度与 Top3。"
        "适合在「不确定文本是什么语言」时先调用一次；毫秒级、模型只有 0.9MB。"
        "不适合：判断方言、判断语种之外的属性、纯数字/符号文本（会返回暂无结果）。"
        "置信度低于 0.698 时应视为不可靠。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "要识别的文本，建议 8 个字符以上"},
            "topk": {"type": "integer", "description": "返回前几名，默认 3，范围 1-12"},
        },
        "required": ["text"],
    },
}