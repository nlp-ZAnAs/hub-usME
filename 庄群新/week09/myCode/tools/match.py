# -*- coding: utf-8 -*-
"""工具 3 · 句对语义匹配（复用 week08 的 biencoder_cosine_bqmini_best.pt）

模型：4 层 bert-base-chinese + mean 池化 + L2 归一化，余弦相似度判是否同义。
权重里记了 threshold（验证集搜出的 0.63）、pool、num_hidden_layers、max_length，
加载时全部从 ckpt["args"] 读。

和另外两个工具的形状不同：输入是「一段 query + 一组候选」，输出是排序数组。
这正是它在 agent 里的价值——逼模型学会「一次传一批」，而不是逐对调用。

能力边界（写进描述）：
  BQ Corpus test 2000 条：acc 0.7355 / F1 0.7346，阈值 0.63；
  单塔对否定词、数字差异不敏感；换一个领域阈值要重标。
"""

import time

from agent import messages
from config import BERT_DIR, CKPT_MATCH, DEVICE
from tools.base import Result, fail, ok, param

MAX_CANDIDATES = 20
MIN_CANDIDATES = 2

_model = None
_tok = None
_meta = {}


def _build_biencoder(bert_path, pool, num_hidden_layers):
    """与 week08/common/model.py 的 BiEncoder 同构（只保留 encode 需要的部分）。"""
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import BertConfig, BertModel

    class BiEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            cfg = BertConfig.from_pretrained(str(bert_path))
            if num_hidden_layers:
                cfg.num_hidden_layers = int(num_hidden_layers)
            self.bert = BertModel.from_pretrained(str(bert_path), config=cfg)
            self.pool = pool
            self.dropout = nn.Dropout(0.1)

        def encode(self, input_ids, attention_mask, token_type_ids):
            out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids, return_dict=True)
            hs = out.last_hidden_state
            if self.pool == "cls":
                vec = hs[:, 0]
            else:
                m = attention_mask.unsqueeze(-1).float()
                if self.pool == "mean":
                    vec = (hs * m).sum(1) / m.sum(1).clamp(min=1e-9)
                else:
                    vec = hs.masked_fill(m == 0, -1e9).max(1).values
            return F.normalize(self.dropout(vec), p=2, dim=-1)

    return BiEncoder()


def _load():
    global _model, _tok, _meta
    if _model is not None:
        return

    import torch
    from transformers import BertTokenizer

    blob = torch.load(str(CKPT_MATCH), map_location="cpu", weights_only=False)
    args = blob.get("args") or {}
    bert_path = args.get("bert_path") or str(BERT_DIR)
    pool = args.get("pool", "mean")
    layers = args.get("num_hidden_layers", 4)
    max_len = int(args.get("max_length", 64))

    _tok = BertTokenizer.from_pretrained(str(bert_path))
    net = _build_biencoder(bert_path, pool, layers)
    net.load_state_dict(blob["state_dict"])
    net.eval().to(DEVICE)

    _model, _meta = net, {"threshold": float(blob.get("threshold", 0.63)),
                          "max_len": max_len, "pool": pool, "layers": layers,
                          "val_f1": blob.get("val_f1")}


def _encode_batch(texts: list[str]):
    import torch
    feats = _tok(texts, truncation=True, max_length=_meta["max_len"],
                 padding="max_length", return_tensors="pt")
    return (feats["input_ids"].to(DEVICE), feats["attention_mask"].to(DEVICE),
            feats.get("token_type_ids", torch.zeros_like(feats["input_ids"])).to(DEVICE))


def match_questions(query: str, candidates: list, threshold: float | None = None) -> Result:
    t0 = time.perf_counter()
    try:
        if not isinstance(query, str) or not query.strip():
            return param(messages.param_block(
                "match_questions", "query", "非空字符串", query,
                example='query="央行下调存款准备金率"'), t0)

        if not isinstance(candidates, list):
            return param(messages.param_block(
                "match_questions", "candidates", "字符串数组", type(candidates).__name__,
                example='candidates=["央行降准0.5个百分点","车企公布11月交付量"]'), t0)
        cands = [c for c in candidates if isinstance(c, str) and c.strip()]
        if len(cands) < MIN_CANDIDATES:
            return param(messages.param_block(
                "match_questions", "candidates", f"至少 {MIN_CANDIDATES} 条非空字符串",
                len(cands), example='candidates=["句子A","句子B"]'), t0)
        if len(cands) > MAX_CANDIDATES:
            return param(messages.param_block(
                "match_questions", "candidates", f"最多 {MAX_CANDIDATES} 条", len(cands),
                example="分批调用，每批不超过 20 条"), t0)
        if threshold is not None:
            threshold = float(threshold)
            if not 0.0 <= threshold <= 1.0:
                return param(messages.param_block(
                    "match_questions", "threshold", "0 到 1 之间的小数", threshold,
                    example="threshold=0.63"), t0)

        _load()
        import torch
        thr = _meta["threshold"] if threshold is None else threshold
        max_len = _meta["max_len"]
        truncated = [c for c in [query, *cands] if len(_tok.tokenize(c)) > max_len]

        with torch.no_grad():
            q_ids, q_mask, q_tt = _encode_batch([query])
            q_vec = _model.encode(q_ids, q_mask, q_tt)[0]
            scores = []
            for i in range(0, len(cands), 16):
                c_ids, c_mask, c_tt = _encode_batch(cands[i:i + 16])
                c_vec = _model.encode(c_ids, c_mask, c_tt)
                scores += (c_vec @ q_vec).tolist()

        rows = [{"index": i, "text": c, "score": round(float(s), 4),
                 "is_match": bool(s >= thr)} for i, (c, s) in enumerate(zip(cands, scores))]
        ranked = sorted(rows, key=lambda r: -r["score"])

        lines = [f"第 {r['index'] + 1} 条  {r['score']:.3f}  "
                 f"{'≥' if r['is_match'] else '<'}{thr:.2f}  "
                 f"{'判为同一件事' if r['is_match'] else '判为不同'}  ｜ {r['text'][:40]}"
                 for r in ranked]
        if truncated:
            lines.append(f"有 {len(truncated)} 条文本超过 {max_len} token，已截断后比较")
        note = ("单塔向量模型：两句各自编码、最后点积，对否定词和数字差异不敏感；"
                "阈值来自验证集，换领域要重标。相似度高≠事实相同，只代表表述接近。")
        content = messages.ok_block(
            "匹配", f"{len(rows)} 条候选（阈值 {thr:.3f}）", lines,
            source="week08 biencoder_cosine_bqmini_best.pt", note=note)

        return ok(content, t0, {"threshold": thr, "results": rows,
                                "best": ranked[0] if ranked else None,
                                "truncated": len(truncated)})
    except FileNotFoundError:
        return fail(messages.fail_block(
            "匹配", f"模型文件不存在：{CKPT_MATCH}",
            ["检查 config.py 里的 CKPT_MATCH", "确认 week08 exp_bq_mini 的权重还在"]), t0)
    except Exception as e:
        return fail(messages.fail_block(
            "匹配", f"{type(e).__name__}: {e}",
            ["首次加载较慢（178MB / 4 层），可稍等再试",
             "把候选分批，每批不超过 20 条"]), t0)


SPEC = {
    "name": "match_questions",
    "description": (
        "判断一组候选句子与查询句的语义相似度：返回每条候选的分数、排序与是否同义"
        "（默认阈值 0.63，来自验证集）。"
        "适合：判断两条快讯是不是同一件事、从几条标题里找最相关的一条。"
        "不适合：判断事实真伪、判断数字是否一致（单塔对数字差异不敏感）；"
        "候选必须一次传 2-20 条，逐对调用是浪费。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "基准句，比如用户给的第一条快讯"},
            "candidates": {"type": "array", "items": {"type": "string"},
                           "description": "候选句数组，2-20 条"},
            "threshold": {"type": "number",
                          "description": "可选，覆盖默认 0.63；范围 0-1"},
        },
        "required": ["query", "candidates"],
    },
}