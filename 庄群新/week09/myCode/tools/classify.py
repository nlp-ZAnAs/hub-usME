# -*- coding: utf-8 -*-
"""工具 2 · TNEWS 15 类新闻分类（复用 week06 的 bert_ckpt.pt）

模型：bert-base-chinese + 池化(cls/mean/max) + 线性头，15 类，类别加权训练。
权重里记了 pool / labels / max_len / model_dir，加载时全部从 ckpt 读，不猜。

能力边界（写进描述）：
  干净验证集 500 条：acc 0.576 / macro-F1 0.577 / 主题组 0.726 / ECE 0.116。
  「证券」与「财经」词面高度重叠，最容易互吃；置信度 < 0.8 时建议进人工复核队列。
"""

import time

from agent import messages
from config import BERT_DIR, CKPT_CLASSIFY, DEVICE
from tools.base import Result, fail, ok, param

# 与 week06/labels.py 保持一致（不从那儿 import：那边会连带 import config，路径不同）
LABELS = ["故事", "文化", "娱乐", "体育", "财经",
          "房产", "汽车", "教育", "科技", "军事",
          "旅游", "国际", "证券", "农业", "电竞"]
GROUP_MAP = {
    "财经": "金融", "证券": "金融", "房产": "金融",
    "科技": "产业", "汽车": "产业", "农业": "产业",
    "国际": "宏观", "军事": "宏观",
    "教育": "噪音", "娱乐": "噪音", "体育": "噪音",
    "电竞": "噪音", "文化": "噪音", "故事": "噪音", "旅游": "噪音",
}
RELEVANT = {"金融", "产业"}
REVIEW_CONF = 0.8          # week06/labels.queue_name 的口径

_model = None
_tok = None
_meta = {}


def _build_net(model_dir, num_labels, pool):
    """与 week06/train_bert.py 的 BertClassifier.build 同构，state_dict 才能对上。"""
    import torch.nn as nn
    from transformers import AutoModel

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = AutoModel.from_pretrained(str(model_dir))
            self.pool = pool
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

        def forward(self, input_ids, attention_mask):
            out = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            hs = out.last_hidden_state
            if self.pool == "cls":
                vec = hs[:, 0]
            else:
                m = attention_mask.unsqueeze(-1).float()
                if self.pool == "mean":
                    vec = (hs * m).sum(1) / m.sum(1).clamp(min=1e-9)
                else:
                    vec = hs.masked_fill(m == 0, -1e9).max(1).values
            return self.classifier(self.dropout(vec))

    return _Net()


def _load():
    global _model, _tok, _meta
    if _model is not None:
        return

    import torch
    from transformers import AutoTokenizer

    blob = torch.load(str(CKPT_CLASSIFY), map_location="cpu", weights_only=False)
    labels = list(blob.get("labels") or LABELS)
    pool = blob.get("pool", "cls")
    max_len = int(blob.get("max_len", 64))
    model_dir = blob.get("model_dir") or str(BERT_DIR)

    _tok = AutoTokenizer.from_pretrained(str(model_dir))
    net = _build_net(model_dir, len(labels), pool)
    net.load_state_dict(blob["state_dict"])
    net.eval().to(DEVICE)

    _model, _meta = net, {"labels": labels, "pool": pool, "max_len": max_len,
                          "val_macro_f1": blob.get("val_macro_f1")}


def classify_topic(text: str, topk: int = 3) -> Result:
    t0 = time.perf_counter()
    try:
        if not isinstance(text, str) or not text.strip():
            return param(messages.param_block(
                "classify_topic", "text", "非空字符串", text,
                example='text="多家车企公布11月交付量创新高"'), t0)

        _load()
        import torch
        labels, max_len = _meta["labels"], _meta["max_len"]

        n_tok = len(_tok(text)["input_ids"])
        truncated = n_tok > max_len
        feats = _tok([text], truncation=True, max_length=max_len,
                     padding="max_length", return_tensors="pt")
        with torch.no_grad():
            logits = _model(feats["input_ids"].to(DEVICE), feats["attention_mask"].to(DEVICE))
            prob = torch.softmax(logits.float(), dim=1)[0].cpu()

        k = max(1, min(int(topk or 3), len(labels)))
        vals, idxs = prob.topk(k)
        top = [{"label": labels[int(i)], "group": GROUP_MAP.get(labels[int(i)], "?"),
                "conf": round(float(v), 4)} for v, i in zip(vals, idxs)]
        best = top[0]
        if best["group"] not in RELEVANT:
            queue = "drop"
        else:
            queue = "research" if best["conf"] >= REVIEW_CONF else "review"

        lines = [
            f"最可能：{best['label']}（{best['group']}组），置信度 {best['conf']:.3f}",
            "Top{}：".format(k) + "｜".join(f"{x['label']} {x['conf']:.2f}" for x in top),
            f"队列动作：{queue}"
            + ("（主题不相关，直接丢弃）" if queue == "drop"
               else "（相关但置信度<0.8，建议人工复核）" if queue == "review"
               else "（相关且高置信，可进下游）"),
            f"文本长度：{n_tok} token" + (f"，已截断到 {max_len}" if truncated else ""),
        ]
        note = ("15 类新闻标题模型，干净验证集 macro-F1 只有 0.577；"
                "「证券」与「财经」词面重叠，最容易互吃；置信度是 softmax 原值（ECE 0.116）。"
                "它是标题分类器，不判断事实真假。")
        content = messages.ok_block("分类", f"{best['label']}／{best['group']}", lines,
                                    source="week06 bert_ckpt.pt", note=note)

        return ok(content, t0, {"label": best["label"], "group": best["group"],
                                "conf": best["conf"], "queue": queue, "topk": top,
                                "truncated": truncated, "tokens": n_tok})
    except FileNotFoundError:
        return fail(messages.fail_block(
            "分类", f"模型文件不存在：{CKPT_CLASSIFY}",
            ["检查 config.py 里的 CKPT_CLASSIFY", "确认 week06/models/bert_ckpt.pt 还在"]), t0)
    except Exception as e:
        return fail(messages.fail_block(
            "分类", f"{type(e).__name__}: {e}",
            ["首次加载较慢（390MB），可以稍等再试",
             "确认 BERT 骨干目录里有 config.json 与权重"]), t0)


SPEC = {
    "name": "classify_topic",
    "description": (
        "把一条中文新闻标题/短文本分到 TNEWS 15 类之一，并给出 4 组主题"
        "（金融/产业/宏观/噪音）与队列动作（research/review/drop）。"
        "适合：判断一条快讯属于哪个领域、是否值得跟进。"
        "不适合：长文正文、事实核查、情感判断；模型整体 macro-F1 约 0.58，"
        "「证券」和「财经」经常分错，置信度低于 0.8 时请当作「待复核」。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "要分类的文本，建议 10-60 字"},
            "topk": {"type": "integer", "description": "返回前几名，默认 3，范围 1-15"},
        },
        "required": ["text"],
    },
}