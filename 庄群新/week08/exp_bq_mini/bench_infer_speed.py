# -*- coding: utf-8 -*-
"""推理成本对比：表示型（BiEncoder）vs 交互型（CrossEncoder）。

为什么单独测这个：
  两种范式的准确率差距往往只有 1~2 个点，但工程成本差一个量级。
  表示型可以把每个句子编码成向量预先入库，线上只做一次点积；
  交互型必须把两句拼起来现场过一遍 BERT，句子数一多就线性爆炸。
  这个脚本用同一套 test 集（2000 对）把差距量化出来。

测什么：
  1. 两种模型在 test 2000 对上的打分总耗时（含 warmup，CUDA 同步计时）；
  2. 折算成「单对毫秒」和「每秒可打分对数」；
  3. BiEncoder 额外报「去重后需编码的句子数」，说明可复用的部分有多大。
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
sys.path.insert(0, str(CODE))

from common.data import CrossEncoderDataset, PairDataset  # noqa: E402
from common.model import build_biencoder, build_crossencoder  # noqa: E402

DATA = HERE / "data" / "test.jsonl"
CKPT_DIR = CODE / "outputs" / "checkpoints"
BERT = HERE / "pretrain_models" / "bert-base-chinese"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def time_biencoder(ckpt_path, tokenizer, device, batch_size=64):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    model = build_biencoder(
        bert_path=str(BERT),
        pool=saved.get("pool", "mean"),
        num_hidden_layers=saved.get("num_hidden_layers", 4),
    ).to(device).eval()

    ds = PairDataset(DATA, tokenizer, 64)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    # 去重句子数：表示型真正需要编码的只有这些
    uniq = len({s for r in ds.rows for s in (r["sentence1"], r["sentence2"])})

    # warmup
    for i, b in enumerate(loader):
        if i >= 2:
            break
        emb_a, emb_b = model(
            {"input_ids": b["input_ids_a"].to(device),
             "attention_mask": b["attention_mask_a"].to(device),
             "token_type_ids": b["token_type_ids_a"].to(device)},
            {"input_ids": b["input_ids_b"].to(device),
             "attention_mask": b["attention_mask_b"].to(device),
             "token_type_ids": b["token_type_ids_b"].to(device)},
        )
    sync()

    t0 = time.time()
    for b in loader:
        emb_a, emb_b = model(
            {"input_ids": b["input_ids_a"].to(device),
             "attention_mask": b["attention_mask_a"].to(device),
             "token_type_ids": b["token_type_ids_a"].to(device)},
            {"input_ids": b["input_ids_b"].to(device),
             "attention_mask": b["attention_mask_b"].to(device),
             "token_type_ids": b["token_type_ids_b"].to(device)},
        )
        _ = (emb_a * emb_b).sum(-1)
    sync()
    el = time.time() - t0
    return {"ckpt": Path(ckpt_path).name, "n_pairs": len(ds), "uniq_sentences": uniq,
            "total_s": round(el, 3), "ms_per_pair": round(el / len(ds) * 1000, 3),
            "pairs_per_s": round(len(ds) / el, 1)}


@torch.no_grad()
def time_crossencoder(ckpt_path, tokenizer, device, batch_size=64):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    model = build_crossencoder(
        bert_path=str(BERT),
        num_hidden_layers=saved.get("num_hidden_layers", 4),
    ).to(device).eval()

    ds = CrossEncoderDataset(DATA, tokenizer, 128)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    for i, b in enumerate(loader):
        if i >= 2:
            break
        _ = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                  b["token_type_ids"].to(device))
    sync()

    t0 = time.time()
    for b in loader:
        _ = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                  b["token_type_ids"].to(device))
    sync()
    el = time.time() - t0
    return {"ckpt": Path(ckpt_path).name, "n_pairs": len(ds), "uniq_sentences": None,
            "total_s": round(el, 3), "ms_per_pair": round(el / len(ds) * 1000, 3),
            "pairs_per_s": round(len(ds) / el, 1)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(str(BERT))
    print(f"设备: {device}")

    res = {
        "biencoder": time_biencoder(CKPT_DIR / "biencoder_cosine_bqmini_best.pt", tokenizer, device),
        "crossencoder": time_crossencoder(CKPT_DIR / "crossencoder_bqmini_best.pt", tokenizer, device),
    }
    for k, v in res.items():
        print(f"{k:14s} {v['n_pairs']} 对 / {v['total_s']}s  "
              f"{v['ms_per_pair']} ms/对  {v['pairs_per_s']}/s"
              + (f"  唯一句子 {v['uniq_sentences']}" if v.get("uniq_sentences") else ""))
    out = HERE / "outputs" / "infer_speed.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出: {out}")


if __name__ == "__main__":
    main()