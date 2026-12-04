"""
检索效果评测：Recall@K / MRR@K（search 的真实考场）

为什么需要这个脚本（教学重点）：
  判定评测（biencoder/evaluate.py）回答的是"给定一对句子，它们相似吗"，
  指标是 Acc / F1 —— 这**不能**代表 search 效果。
  search 回答的是"从 N 篇文档里把相关的挑出来"，指标必须是 Recall@K / MRR：
     Recall@K = 相关文档有没有进前 K 名（只要有一个进就算命中）
     MRR@K    = 第一个命中的排名倒数的平均（衡量"排得多靠前"）

  两者会背离：一个 F1(w)=0.66 的模型，Recall@10 可能只有 0.5，
  因为 F1 是按"整集最优阈值"算的，而检索看的是排序，没有阈值可调。

检索任务怎么从 AFQMC validation 造出来（不引入新数据）：
  query  = 去重后的 sentence1（只取出现在 label=1 对里的，否则它没有正确答案）
  文档库 = 去重后的 sentence2（正例对的目标句 + 负例对的目标句混在一起，制造干扰项）
  相关文档 = 该 query 在 label=1 对里对应的所有 sentence2
  → 平均每个 query 只有 1 个正确答案，语料规模约 3.8k，比真实场景小，
    但"一个 query 对全部文档打分"的检索结构是完整的。

  注意自匹配陷阱：某个 query 的原文可能正好作为别人的 sentence2 出现在文档库里，
  余弦相似度=1.0 必然排第一，白送一个假命中。脚本里用 -inf 把它屏蔽掉了。

用法：
  PY="E:/AI_ProjectDemo/.venv/Scripts/python.exe"
  "$PY" eval/search_eval.py --ckpt outputs/checkpoints/biencoder_triplet_roberta_lcqmc_best.pt --tag bi_triplet

  # 换更大的语料池（用 AFQMC train 的全部句子，更接近真实检索规模，也更难）
  "$PY" eval/search_eval.py --ckpt ... --tag bi_triplet --corpus train

输出：
  终端表格 + outputs/logs/search_eval_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# ── 把项目根加进 sys.path，才能 `import common.*` ────────────────────────────
# 本文件在 <项目根>/eval/search_eval.py，parents[1] = 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import load_jsonl                      # noqa: E402
from common.model import build_biencoder                # noqa: E402

ROOT     = PROJECT_ROOT
DATA_DIR = ROOT / "data" / "afqmc"
LOG_DIR  = ROOT / "outputs" / "logs"


# ── 一、构造检索任务 ──────────────────────────────────────────────────────

def build_corpus(val_rows, train_path, mode="val"):
    """
    返回文档库文本列表（已去重，顺序稳定）。

    mode="val"   : 用 validation 里所有 sentence2（约 3.8k，评测快，难度低）
    mode="train" : 用 train 里所有句子（约 6 万，更接近真实检索，Cross 精排会明显变慢）
    """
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
    """
    返回 (queries, qrels, self_idx)：
      queries[i]  : query 文本
      qrels[i]    : 该 query 的相关文档下标集合（可能有多个）
      self_idx[i] : 该 query 原文在文档库里的下标（没有则 None）——用来屏蔽自匹配

    只保留 label=1 的句子对作为"标准答案"；label=0 的对不构成 qrels
    （它们只是"不相似"，不等于"要检索的目标"）。
    """
    text2idx = {}
    for i, t in enumerate(corpus):
        text2idx.setdefault(t, i)

    pos_map = {}
    for r in val_rows:
        if r["label"] != 1:
            continue
        pos_map.setdefault(r["sentence1"], set()).add(r["sentence2"])

    queries, qrels, self_idx = [], [], []
    dropped = 0
    for q, targets in pos_map.items():
        gold = {text2idx[t] for t in targets if t in text2idx}
        if not gold:
            dropped += 1                          # 目标句都不在语料池（如 q == d 被跳过）
            continue
        queries.append(q)
        qrels.append(gold)
        self_idx.append(text2idx.get(q))

    if dropped:
        print(f"  [构造] 跳过 {dropped} 个 query（其正确答案不在文档库中）")
    return queries, qrels, self_idx


# ── 二、编码 ──────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_texts(model, tokenizer, texts, max_length, batch_size, device):
    """
    批量编码成 L2 归一化句向量。

    encode() 内部已做 F.normalize，所以之后 cos(u,v) == u·v，可以直接矩阵乘。
    padding 用 max_length（与训练一致），避免长度分布偏移带来的打分漂移。
    """
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        if "token_type_ids" not in enc:
            enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])
        chunks.append(model.encode(**enc).cpu())
    return torch.cat(chunks, dim=0)          # [N, H]


# ── 三、检索 ──────────────────────────────────────────────────────────────

def search_all(q_embs, doc_embs, self_idx, max_k, chunk=256, device="cpu"):
    """
    对每个 query 打分全库，取 Top-max_k。

    分块处理：q_embs[chunk] @ doc_embs.T 的形状是 [chunk, N]，
    一次算全部 query 会把内存撑爆（3k × 60k × 4B ≈ 720MB）。
    """
    n_doc = doc_embs.size(0)
    k = min(max_k, n_doc)
    all_idx, all_sim = [], []

    for s in range(0, q_embs.size(0), chunk):
        sims = (q_embs[s:s + chunk].to(device) @ doc_embs.T.to(device)).cpu()  # [c, N]
        # 屏蔽自匹配：query 原文若也在文档库里，相似度必然是 1.0，白送一个假命中
        for r in range(sims.size(0)):
            si = self_idx[s + r]
            if si is not None:
                sims[r, si] = -1e4
        vals, idx = sims.topk(k, dim=-1)
        all_sim.append(vals)
        all_idx.append(idx)

    return torch.cat(all_idx, 0), torch.cat(all_sim, 0)


# ── 四、指标 ──────────────────────────────────────────────────────────────

def compute_metrics(topk_idx, qrels, ks):
    """
    Recall@K / MRR@K —— 两个都是"越高越好"，取值 [0, 1]。

    Recall@K：分母是 query 数，分子是"至少命中一个相关文档"的 query 数。
              注意这是 hit-rate 口径（每个 query 通常只有 1 个正确答案，
              所以和严格 recall 等价；若一个 query 有多个正确答案，
              严格 recall 会要求全部召回，这里不采用）。
    MRR@K   ：对每个 query 取"第一个命中的排名 r"，累加 1/r，再除以 query 数。
              排名越靠前贡献越大，第 1 名得 1.0，第 5 名只有 0.2。
    """
    n = len(qrels)
    max_k = topk_idx.size(1)
    result = {}

    for k in ks:
        if k > max_k:
            continue
        hit = 0
        for i, gold in enumerate(qrels):
            if gold & set(topk_idx[i, :k].tolist()):
                hit += 1
        result[f"recall@{k}"] = hit / n if n else 0.0

    # MRR 统一在 max(ks) 内算，通常报 MRR@10
    mrr_k = min(10, max_k)
    mrr = 0.0
    for i, gold in enumerate(qrels):
        for rank, doc in enumerate(topk_idx[i, :mrr_k].tolist(), start=1):
            if doc in gold:
                mrr += 1.0 / rank
                break
    result[f"mrr@{mrr_k}"] = mrr / n if n else 0.0
    return result


# ── 五、主流程 ────────────────────────────────────────────────────────────

def parse_ks(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description="检索效果评测（Recall@K / MRR）")
    p.add_argument("--ckpt",       required=True, type=str, help="BiEncoder checkpoint 路径")
    p.add_argument("--data_dir",   default=str(DATA_DIR), type=str)
    p.add_argument("--split",      default="validation", type=str)
    p.add_argument("--bert_path",  default=None, type=str,
                   help="默认从 ckpt['args']['bert_path'] 读，一般不用传")
    p.add_argument("--corpus",     default="val", choices=["val", "train"],
                   help="文档库来源：val=validation 的 sentence2 池（快）；train=AFQMC train 全部句子（难）")
    p.add_argument("--ks",         default="1,5,10,20,50", type=str)
    p.add_argument("--batch_size", default=64,  type=int)
    p.add_argument("--max_queries", default=0,  type=int, help="0=全部；调试时可设 200")
    p.add_argument("--seed",       default=42,  type=int)
    p.add_argument("--threads",    default=8,   type=int, help="CPU 线程数，建议=物理核数")
    p.add_argument("--tag",        default="",  type=str, help="输出文件名后缀，建议写方法名")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}\n先跑 Step 2 训练")

    # ── 载模型 ────────────────────────────────────────────────────────────
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_args = ckpt.get("args", {})
    bert_path = args.bert_path or m_args.get("bert_path")
    max_length = int(m_args.get("max_length", 64))

    print(f"\ncheckpoint : {ckpt_path.name}")
    print(f"训练信息   : epoch={ckpt.get('epoch')} loss={m_args.get('loss')} "
          f"pool={m_args.get('pool')} layers={m_args.get('num_hidden_layers')}")
    print(f"训练集阈值 : {ckpt.get('threshold')}  (检索不使用阈值，仅记录)")

    model = build_biencoder(
        bert_path,
        pool=m_args.get("pool", "mean"),
        num_hidden_layers=m_args.get("num_hidden_layers"),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(bert_path)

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

    avg_gold = sum(len(g) for g in qrels) / max(len(qrels), 1)
    print(f"\n文档库     : {len(corpus):,} 篇（来源={args.corpus}）")
    print(f"query 数   : {len(queries):,}（平均每 query {avg_gold:.2f} 个正确答案）")

    # ── 编码 ──────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    doc_embs = encode_texts(model, tokenizer, corpus, max_length, args.batch_size, device)
    t_doc = time.perf_counter() - t0

    t0 = time.perf_counter()
    q_embs = encode_texts(model, tokenizer, queries, max_length, args.batch_size, device)
    t_q = time.perf_counter() - t0
    print(f"编码耗时   : 文档 {t_doc:.1f}s + query {t_q:.1f}s = {t_doc + t_q:.1f}s")

    # ── 检索 ──────────────────────────────────────────────────────────────
    ks = parse_ks(args.ks)
    t0 = time.perf_counter()
    topk_idx, topk_sim = search_all(q_embs, doc_embs, self_idx, max(ks), device=device)
    t_s = time.perf_counter() - t0
    per_q_ms = t_s / max(len(queries), 1) * 1000

    metrics = compute_metrics(topk_idx, qrels, ks)

    # ── 打印 ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("检索指标（越大越好）")
    print("=" * 62)
    for k in ks:
        key = f"recall@{k}"
        if key in metrics:
            rand = k / len(corpus)
            print(f"  {key:<12} {metrics[key]:.4f}     随机基线≈{rand:.4f}")
    for key, v in metrics.items():
        if key.startswith("mrr"):
            print(f"  {key:<12} {v:.4f}")
    print(f"\n检索耗时   : {t_s:.1f}s（{per_q_ms:.2f} ms/query，纯点积，已排除编码）")
    print(f"每 query 平均命中文档 cos：{topk_sim[:, 0].mean().item():.4f}（Top-1 分数均值，"
          f"绝对值不校准，别当概率看）")

    # ── 落盘 ──────────────────────────────────────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = LOG_DIR / f"search_eval{suffix}.json"
    payload = {
        "ckpt": str(ckpt_path),
        "loss": m_args.get("loss"),
        "bert_path": bert_path,
        "corpus_mode": args.corpus,
        "corpus_size": len(corpus),
        "n_queries": len(queries),
        "avg_gold_per_query": round(avg_gold, 3),
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "timing": {
            "encode_doc_s": round(t_doc, 2),
            "encode_query_s": round(t_q, 2),
            "search_s": round(t_s, 2),
            "ms_per_query": round(per_q_ms, 3),
        },
        "args": vars(args),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存 → {out_path}")

    print("\n怎么读这组数：")
    print("  1. Recall@10 才是 search 的及格线，F1 高不代表这个高。")
    print("  2. 与随机基线比：随机 ≈ K/|语料|，差距越大说明向量真的学出了语义。")
    print("  3. Bi-Triplet 通常比 Bi-Cosine 的 Recall 更好（相对目标 + 难负例利于排序），")
    print("     但它的余弦值不校准，所以判定任务的 F1(w) 反而可能更低——不矛盾。")


if __name__ == "__main__":
    main()
