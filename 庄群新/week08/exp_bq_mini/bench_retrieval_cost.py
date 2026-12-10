# -*- coding: utf-8 -*-
"""检索场景成本对比：库已建好，来 200 条新 query。

为什么还要单独测这一组：
  上一个 bench 测的是「从零给 2000 对打分」，两种模型都得把句子过一遍 BERT，
  所以看起来一样快（2.17 vs 2.23 ms/对）。但真实业务里库是提前建好的，
  新 query 只占极小部分——这时差距才显现：
    · 表示型：库向量离线算好，线上只编码 1 条 query + 一次矩阵乘法；
    · 交互型：每条 query 都要和全库每句拼一次，过一遍完整 BERT。

口径说明：
  BiEncoder 的库编码、query 编码、点积三步都是**实测**；
  CrossEncoder 的批量耗时由 bench_infer_speed.py 实测的 ms/对 **线性外推**，
  不实际跑（200×3578 对 ≈ 71.6 万次前向，要跑半小时），结果里标注 inferred。
"""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
sys.path.insert(0, str(CODE))

from common.data import load_jsonl  # noqa: E402
from common.model import build_biencoder  # noqa: E402

BERT = HERE / "pretrain_models" / "bert-base-chinese"
CKPT = CODE / "outputs" / "checkpoints" / "biencoder_cosine_bqmini_best.pt"
DATA = HERE / "data" / "test.jsonl"
N_QUERY = 200


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(str(BERT))
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    model = build_biencoder(bert_path=str(BERT), pool=saved.get("pool", "mean"),
                            num_hidden_layers=saved.get("num_hidden_layers", 4)).to(device).eval()

    rows = load_jsonl(DATA)
    corpus = sorted({r["sentence2"] for r in rows})       # 库：全部 sentence2
    queries = [r["sentence1"] for r in rows[:N_QUERY]]    # query：前 200 条 sentence1

    @torch.no_grad()
    def encode(texts, bs=64):
        vecs = []
        for i in range(0, len(texts), bs):
            enc = tokenizer(texts[i:i + bs], padding=True, truncation=True,
                            max_length=64, return_tensors="pt").to(device)
            vecs.append(model.encode(**enc))
        return torch.cat(vecs, 0)

    # warmup
    encode(corpus[:128]); sync()

    t0 = time.time(); emb_c = encode(corpus); sync(); t_corpus = time.time() - t0
    t0 = time.time(); emb_q = encode(queries); sync(); t_query = time.time() - t0
    t0 = time.time(); sim = emb_q @ emb_c.T; _, idx = sim.topk(5, dim=1); sync(); t_dot = time.time() - t0

    # 命中率：top1 是否等于该 query 的正例（正例 label=1）
    gold = {}
    for r in rows[:N_QUERY]:
        if int(r["label"]) == 1:
            gold[r["sentence1"]] = r["sentence2"]
    hit, tot = 0, 0
    for qi, q in enumerate(queries):
        if q in gold:
            tot += 1
            if corpus[idx[qi][0]] == gold[q]:
                hit += 1

    speed = json.loads((HERE / "outputs" / "infer_speed.json").read_text(encoding="utf-8"))
    ms_per_pair = speed["crossencoder"]["ms_per_pair"]
    n_pairs = N_QUERY * len(corpus)
    cross_est_s = n_pairs * ms_per_pair / 1000

    res = {
        "corpus_size": len(corpus),
        "n_query": len(queries),
        "biencoder": {
            "build_corpus_vectors_s": round(t_corpus, 2),
            "encode_queries_s": round(t_query, 3),
            "matmul_s": round(t_dot, 3),
            "incremental_per_query_ms": round((t_query + t_dot) / len(queries) * 1000, 2),
            "note": "库建好之后，每条新 query 的成本 = 编码 1 句 + 1×N 点积",
        },
        "crossencoder_inferred": {
            "n_pairs": n_pairs,
            "estimated_s": round(cross_est_s, 1),
            "per_query_ms": round(cross_est_s / len(queries) * 1000, 1),
            "note": "由实测 ms/对 线性外推，未实跑",
        },
        "retrieval_top1_hit": {"hit": hit, "total": tot, "rate": round(hit / tot, 4) if tot else None,
                               "note": "仅统计 label=1 的 query，看正例是否排第一"},
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "retrieval_cost.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()