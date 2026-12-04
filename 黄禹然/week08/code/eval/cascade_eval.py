"""
级联验证：Bi 召回 + Cross 精排 + 阈值放行（生产两阶段架构）

一句话说清为什么要有级联：
  Cross 精度最高，但每对句子都要完整过一次 BERT —— 1 万篇文档 × 10ms ≈ 100 秒/query，线上不可用。
  Bi 是点积，1 万篇只要几毫秒，但没有 token 级交互，精度差一截。
  级联就是"先用便宜的把人筛出来，再让贵的只看这几个"：
      Bi 全库打分 → Top-K 候选 → Cross 对 K 个候选逐对打分 → 重排 → 阈值三档

  代价账（本项目 CPU 实测口径）：
      纯 Bi       : 1 次编码 + 1 次点积，毫秒级，精度封顶在 Bi 自己
      纯 Cross    : N 次 BERT 前向，N=文档数，慢几百到几千倍
      级联 Bi→Cross: 1 次点积 + K 次 BERT 前向，K 是自己选的（10~200）

  K 是唯一的核心旋钮，它同时决定了"漏检率"和"延迟"：
      K 太小 → 正确答案没进候选，Cross 再强也救不回来（召回决定天花板）
      K 太大 → 延迟线性上涨，接近全量扫描，级联失去意义

关键认知（最容易搞错的一点）：
  **级联是推理架构，不是训练方式。**
  三个模型是各自独立训好、独立评测的（compare_methods.py 同场 PK 是为了选型），
  级联只是把它们在推理时按"快 → 准"串起来。所以这里没有任何反向传播，
  能调的只有 K、以及最后的放行阈值。

双阈值三档放行（对应 service/match_service.py 的 merge）：
      score >= auto_thr     → 自动通过（宁缺毋滥，错一次代价高）
      review_thr <= s < auto_thr → 进人工复核队列
      score <  review_thr   → 直接忽略
  注意：Cross 输出的是 softmax 概率，和 merge 里的余弦相似度**不是同一量纲**，
  0.85 / 0.60 那组数是给余弦用的，概率阈值必须在本数据集上重新标定。

用法：
  PY="E:/AI_ProjectDemo/.venv/Scripts/python.exe"
  "$PY" eval/cascade_eval.py \
    --bi_ckpt    outputs/checkpoints/biencoder_triplet_roberta_lcqmc_best.pt \
    --cross_ckpt outputs/checkpoints/crossencoder_roberta_lcqmc_best.pt \
    --ks 10,50,100,200 --max_queries 300 --tag cascade_triplet

  # 只跑 Bi（当 Cross 还没训好时的对照）
  "$PY" eval/cascade_eval.py --bi_ckpt ... --no_rerank
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import load_jsonl                              # noqa: E402
from common.model import build_biencoder, build_crossencoder    # noqa: E402

ROOT     = PROJECT_ROOT
DATA_DIR = ROOT / "data" / "afqmc"
LOG_DIR  = ROOT / "outputs" / "logs"


# ── 检索任务构造（与 search_eval.py 同一套口径）──────────────────────────────

def build_corpus(val_rows, train_path, mode="val"):
    if mode == "train":
        rows = load_jsonl(train_path)
        seen, corpus = set(), []
        for r in rows:
            for key in ("sentence1", "sentence2"):
                t = r[key]
                if t not in seen:
                    seen.add(t)
                    corpus.append(t)
        return corpus

    seen, corpus = set(), []
    for r in val_rows:
        t = r["sentence2"]
        if t not in seen:
            seen.add(t)
            corpus.append(t)
    return corpus


def build_queries(val_rows, corpus):
    text2idx = {}
    for i, t in enumerate(corpus):
        text2idx.setdefault(t, i)

    pos_map = {}
    for r in val_rows:
        if r["label"] != 1:
            continue
        pos_map.setdefault(r["sentence1"], set()).add(r["sentence2"])

    queries, qrels, self_idx, dropped = [], [], [], 0
    for q, targets in pos_map.items():
        gold = {text2idx[t] for t in targets if t in text2idx}
        if not gold:
            dropped += 1
            continue
        queries.append(q)
        qrels.append(gold)
        self_idx.append(text2idx.get(q))
    if dropped:
        print(f"  [构造] 跳过 {dropped} 个 query（其正确答案不在文档库中）")
    return queries, qrels, self_idx


# ── 编码 / 打分 ───────────────────────────────────────────────────────────

@torch.no_grad()
def encode_texts(model, tokenizer, texts, max_length, batch_size, device):
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, max_length=max_length, truncation=True,
                        padding="max_length", return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        if "token_type_ids" not in enc:
            enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])
        chunks.append(model.encode(**enc).cpu())
    return torch.cat(chunks, dim=0)


def search_all(q_embs, doc_embs, self_idx, max_k, chunk=256, device="cpu"):
    """Bi 召回：分块点积 + 屏蔽自匹配 + Top-K"""
    n_doc = doc_embs.size(0)
    k = min(max_k, n_doc)
    all_idx, all_sim = [], []
    for s in range(0, q_embs.size(0), chunk):
        sims = (q_embs[s:s + chunk].to(device) @ doc_embs.T.to(device)).cpu()
        for r in range(sims.size(0)):
            si = self_idx[s + r]
            if si is not None:
                sims[r, si] = -1e4
        vals, idx = sims.topk(k, dim=-1)
        all_sim.append(vals)
        all_idx.append(idx)
    return torch.cat(all_idx, 0), torch.cat(all_sim, 0)


@torch.no_grad()
def score_pairs(model, tokenizer, pairs, max_length, batch_size, device):
    """
    Cross 精排：对 (query, 候选) 逐对打分，返回正类概率。

    softmax 后取第 1 维 = P(相似)，这就是 Cross 版的"可以搜阈值的连续分"。
    训练时用 argmax 决策（等价于阈值 0.5），但概率本身一直在，改阈值不必重训。
    """
    probs = []
    for i in range(0, len(pairs), batch_size):
        b = pairs[i:i + batch_size]
        a = [x[0] for x in b]
        c = [x[1] for x in b]
        enc = tokenizer(a, c, max_length=max_length, truncation=True,
                        padding="longest", return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        if "token_type_ids" not in enc:
            enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])
        logits = model(**enc)
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return probs


# ── 指标 ──────────────────────────────────────────────────────────────────

def hit_and_mrr(ranked, gold, n_list, mrr_k=10):
    """
    ranked: 一个 query 的候选文档下标（已按分数降序）
    返回 ({n: 0/1 命中}, 首个命中的 1/rank 或 0)
    """
    hits = {}
    for n in n_list:
        hits[n] = 1 if (gold & set(ranked[:n])) else 0
    rr = 0.0
    for rank, doc in enumerate(ranked[:mrr_k], start=1):
        if doc in gold:
            rr = 1.0 / rank
            break
    return hits, rr


# ── 主流程 ────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="级联验证：Bi 召回 + Cross 精排")
    p.add_argument("--bi_ckpt",     required=True,  type=str)
    p.add_argument("--cross_ckpt",  default=None,   type=str)
    p.add_argument("--no_rerank",   action="store_true", help="只跑 Bi 召回，不做 Cross 精排")
    p.add_argument("--data_dir",    default=str(DATA_DIR), type=str)
    p.add_argument("--split",       default="validation", type=str)
    p.add_argument("--corpus",      default="val", choices=["val", "train"])
    p.add_argument("--ks",          default="10,50,100,200", type=str, help="要扫描的 K 值")
    p.add_argument("--topn",        default="1,5,10", type=str, help="重排后报 Recall@n 的 n")
    p.add_argument("--auto_thr",    default=0.90, type=float, help="自动通过阈值（Cross 概率）")
    p.add_argument("--review_thr",  default=0.60, type=float, help="人工复核下限（Cross 概率）")
    p.add_argument("--batch_size",  default=64,  type=int, help="Bi 编码 batch")
    p.add_argument("--rerank_bs",   default=64,  type=int, help="Cross 精排 batch")
    p.add_argument("--max_queries", default=300, type=int,
                   help="默认只跑 300 个 query（Cross 精排在 CPU 上很慢）；0=全部")
    p.add_argument("--seed",        default=42,  type=int)
    p.add_argument("--threads",     default=8,   type=int)
    p.add_argument("--tag",         default="",  type=str)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ks    = [int(x) for x in args.ks.split(",") if x.strip()]
    topns = [int(x) for x in args.topn.split(",") if x.strip()]

    def _abs(pth):
        path = Path(pth)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"checkpoint 不存在: {path}")
        return path

    bi_path = _abs(args.bi_ckpt)
    x_path  = None if args.no_rerank else _abs(args.cross_ckpt or "")

    # ── 载 Bi ─────────────────────────────────────────────────────────────
    bi_ckpt = torch.load(bi_path, map_location="cpu", weights_only=False)
    bi_args = bi_ckpt.get("args", {})
    bi_bert = bi_args.get("bert_path")
    bi_maxlen = int(bi_args.get("max_length", 64))

    print(f"\n[Bi ] {bi_path.name}  loss={bi_args.get('loss')} "
          f"pool={bi_args.get('pool')} layers={bi_args.get('num_hidden_layers')} "
          f"thr={bi_ckpt.get('threshold')}")

    bi_model = build_biencoder(bi_bert, pool=bi_args.get("pool", "mean"),
                              num_hidden_layers=bi_args.get("num_hidden_layers"))
    bi_model.load_state_dict(bi_ckpt["state_dict"])
    bi_model.to(device).eval()

    from transformers import BertTokenizer
    bi_tok = BertTokenizer.from_pretrained(bi_bert)

    # ── 载 Cross（可选）──────────────────────────────────────────────────
    x_model = x_tok = None
    x_maxlen = 128
    if x_path is not None:
        x_ckpt = torch.load(x_path, map_location="cpu", weights_only=False)
        x_args = x_ckpt.get("args", {})
        x_bert = x_args.get("bert_path")
        x_maxlen = int(x_args.get("max_length", 128))
        print(f"[X  ] {x_path.name}  layers={x_args.get('num_hidden_layers')} "
              f"select_metric={x_args.get('select_metric')}")
        x_model = build_crossencoder(x_bert, num_hidden_layers=x_args.get("num_hidden_layers"))
        x_model.load_state_dict(x_ckpt["state_dict"])
        x_model.to(device).eval()
        x_tok = BertTokenizer.from_pretrained(x_bert)

    # ── 造数据 ────────────────────────────────────────────────────────────
    rows = load_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
    corpus = build_corpus(rows, Path(args.data_dir) / "train.jsonl", args.corpus)
    queries, qrels, self_idx = build_queries(rows, corpus)

    if args.max_queries and args.max_queries < len(queries):
        import random
        rng = random.Random(args.seed)
        picked = sorted(rng.sample(range(len(queries)), args.max_queries))
        queries  = [queries[i] for i in picked]
        qrels    = [qrels[i] for i in picked]
        self_idx = [self_idx[i] for i in picked]

    M = len(queries)
    kmax = max(ks)
    print(f"\n文档库 {len(corpus):,} 篇 | query {M:,} 个 | K 扫描 {ks}")

    # ── Stage 1：Bi 召回 ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    doc_embs = encode_texts(bi_model, bi_tok, corpus, bi_maxlen, args.batch_size, device)
    q_embs   = encode_texts(bi_model, bi_tok, queries, bi_maxlen, args.batch_size, device)
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    topk_idx, topk_sim = search_all(q_embs, doc_embs, self_idx, kmax, device=device)
    t_recall = time.perf_counter() - t0
    recall_ms = t_recall / max(M, 1) * 1000

    # ── Stage 2：Cross 精排（只对 Top-Kmax 的候选打分，一次算完供所有 K 复用）──
    # 为什么能复用：pair 的分数与"候选集合"无关，只与 (query, doc) 两句话有关。
    # 所以 K=10 的候选就是 K=200 候选的前缀，分数直接取用，不必重算。
    scores_flat = None
    t_rerank = 0.0
    if x_model is not None:
        pairs, owner = [], []
        for i in range(M):
            for j in topk_idx[i].tolist():
                pairs.append((queries[i], corpus[j]))
                owner.append(i)
        print(f"精排规模 {len(pairs):,} 对（{M} query × K={kmax}）")
        t0 = time.perf_counter()
        scores_flat = score_pairs(x_model, x_tok, pairs, x_maxlen, args.rerank_bs, device)
        t_rerank = time.perf_counter() - t0
        print(f"精排耗时 {t_rerank:.1f}s（{t_rerank / max(len(pairs), 1) * 1000:.2f} ms/对）")

    # ── Stage 3：按 K 扫描，算指标 + 双阈值分档 ──────────────────────────
    report = {"bi_ckpt": bi_path.name, "cross_ckpt": x_path.name if x_path else None,
              "corpus_size": len(corpus), "n_queries": M, "k_scan": ks,
              "timing": {"encode_s": round(t_enc, 2),
                         "bi_recall_s": round(t_recall, 2),
                         "bi_recall_ms_per_q": round(recall_ms, 3),
                         "cross_rerank_s": round(t_rerank, 2),
                         "cross_ms_per_pair": round(t_rerank / max(M * kmax, 1) * 1000, 3)},
              "rows": []}

    for K in ks:
        if K > topk_idx.size(1):
            continue
        bi_hits  = {n: 0 for n in topns}
        cas_hits = {n: 0 for n in topns}
        bi_mrr = cas_mrr = 0.0
        cand_hit = 0                     # 答案有没有进候选（级联天花板）
        auto_tot = auto_hit = 0          # 自动通过档的量与准头
        review_tot = ignore_tot = 0

        # 无 offset：flat 数组按 query 顺序、每 query 恰好 kmax 条平铺，
        # 所以第 i 个 query 的第 m 个候选就是 scores_flat[i * kmax + m]。
        # K<kmax 时候选是 kmax 的前缀，下标照样对得上，不用重算。
        for i in range(M):
            gold = qrels[i]
            cand = topk_idx[i, :K].tolist()

            # 纯 Bi 的排序（直接按余弦）
            h, rr = hit_and_mrr(cand, gold, topns)
            for n in topns:
                bi_hits[n] += h[n]
            bi_mrr += rr
            if gold & set(cand):
                cand_hit += 1

            # 级联的排序（按 Cross 概率重排）
            scored = []
            for m, j in enumerate(cand):
                sc = scores_flat[i * kmax + m] if scores_flat is not None else float(topk_sim[i, m])
                scored.append((j, sc))
            scored.sort(key=lambda x: -x[1])
            ranked = [j for j, _ in scored]
            h2, rr2 = hit_and_mrr(ranked, gold, topns)
            for n in topns:
                cas_hits[n] += h2[n]
            cas_mrr += rr2

            # 双阈值三档（按 Cross 概率；没精排时退化成用余弦）
            for j, sc in scored:
                if sc >= args.auto_thr:
                    auto_tot += 1
                    if j in gold:
                        auto_hit += 1
                elif sc >= args.review_thr:
                    review_tot += 1
                else:
                    ignore_tot += 1

        row = {
            "K": K,
            "bi":   {f"recall@{n}": round(bi_hits[n] / M, 4) for n in topns},
            "bi_mrr@10": round(bi_mrr / M, 4),
            "cascade": {f"recall@{n}": round(cas_hits[n] / M, 4) for n in topns},
            "cascade_mrr@10": round(cas_mrr / M, 4),
            "candidate_recall": round(cand_hit / M, 4),
            "threshold": {
                "auto_docs": auto_tot,
                "auto_precision": round(auto_hit / auto_tot, 4) if auto_tot else None,
                "review_docs": review_tot,
                "ignore_docs": ignore_tot,
            },
        }
        report["rows"].append(row)

    # ── 打印 ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 96)
    print(f"{'K':>5} | {'Bi R@10':>8} {'级联 R@10':>9} {'候选命中':>9} {'Bi MRR':>7} {'级联 MRR':>8} "
          f"| {'自动通过':>9} {'准头':>6} {'复核':>7}")
    print("-" * 96)
    for r in report["rows"]:
        n10 = 10 if 10 in topns else max(topns)
        ap = r["threshold"]["auto_precision"]
        print(f"{r['K']:>5} | {r['bi'][f'recall@{n10}']:>8.4f} "
              f"{r['cascade'][f'recall@{n10}']:>9.4f} "
              f"{r['candidate_recall']:>9.4f} "
              f"{r['bi_mrr@10']:>7.4f} {r['cascade_mrr@10']:>8.4f} "
              f"| {r['threshold']['auto_docs']:>9,} "
              f"{('%.3f' % ap) if ap is not None else '  -  ':>6} "
              f"{r['threshold']['review_docs']:>7,}")
    print("=" * 96)

    tm = report["timing"]
    print(f"\n成本：编码 {tm['encode_s']}s（一次，离线可预计算） | "
          f"Bi 召回 {tm['bi_recall_ms_per_q']} ms/query | "
          f"Cross 精排 {tm['cross_ms_per_pair']} ms/对")
    print(f"对照：纯 Cross 全量扫描 ≈ {tm['cross_ms_per_pair'] * len(corpus) / 1000:.1f} s/query"
          f"（{len(corpus):,} 篇 × {tm['cross_ms_per_pair']} ms），"
          f"级联 K={kmax} 只需 {tm['cross_ms_per_pair'] * kmax / 1000:.2f} s/query")

    # ── 落盘 ──────────────────────────────────────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = LOG_DIR / f"cascade_eval{suffix}.json"
    report["thresholds"] = {"auto": args.auto_thr, "review": args.review_thr}
    report["args"] = vars(args)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存 → {out_path}")

    print("\n怎么读这张表：")
    print("  1. 级联 Recall@n 永远 <= 候选命中 —— 召回决定天花板，Cross 只能在候选里挑顺序。")
    print("  2. 级联 R@10 > Bi R@10 说明 Cross 把对的往前挪了；两者相等说明 K 已经够大、再大没用。")
    print("  3. 自动通过档的“准头”才是线上真正的精度，比任何 F1 都实在。")
    print("  4. K 的拐点看两件事：候选命中不再涨、延迟开始难看 —— 取拐点前一个值最划算。")


if __name__ == "__main__":
    main()
