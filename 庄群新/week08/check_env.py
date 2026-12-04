# -*- coding: utf-8 -*-
"""
week08 · 本地环境自检（不训练、不写产物，只验证「跑得起来」）

检查四件事：
  1. 解释器与依赖版本（torch / transformers / sklearn / matplotlib）
  2. 本地 BERT 权重能否被 common.model_paths 找到（课程要求离线可用）
  3. 数据文件是否齐全（AFQMC / LCQMC / BQ）
  4. 两种模型能否真正建起来并完成一次前向（BiEncoder / CrossEncoder，4 层，8 条句对）

用法（不需要 cd，路径全部相对本文件解析）：
  C:\\Users\\Corey1016\\.conda\\envs\\py312\\python.exe check_env.py
"""

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
sys.path.insert(0, str(CODE))

DATA = CODE / "data"


def sec(title):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


def main():
    ok = True

    sec("1. 解释器与依赖")
    print(f"python      : {sys.version.split()[0]}  ({sys.executable})")
    print(f"project     : {HERE}")
    for name in ("torch", "transformers", "sklearn", "numpy", "pandas", "matplotlib"):
        try:
            mod = __import__(name)
            print(f"{name:<12}: {getattr(mod, '__version__', '?')}")
        except Exception as e:
            ok = False
            print(f"{name:<12}: 缺失 ({type(e).__name__})")
    import torch
    print(f"cuda        : {torch.cuda.is_available()}"
          + (f"  ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    try:
        import faiss  # noqa: F401
        print("faiss       : 已装（service.search 走真实 ANN）")
    except Exception:
        print("faiss       : 未装（service.search 会退回 numpy 点积，慢但不报错）")
    try:
        import openai  # noqa: F401
        print("openai      : 已装（llm_api_zero_shot 可用）")
    except Exception:
        print("openai      : 未装（只影响 llm_api_zero_shot，主链路不需要）")

    sec("2. 本地预训练模型")
    from common.model_paths import BERT_MODEL_DIR, resolve_model_path
    try:
        bert_path = resolve_model_path(BERT_MODEL_DIR)
        weight = bert_path / "pytorch_model.bin"
        print(f"命中路径    : {bert_path}")
        print(f"权重大小    : {weight.stat().st_size / 1024**2:.0f} MB")
    except Exception as e:
        ok = False
        print(f"[FAIL] {type(e).__name__}: {e}")
        bert_path = None

    sec("3. 数据文件")
    expect = {
        "afqmc/train.jsonl": 34334,
        "afqmc/validation.jsonl": 4316,
        "afqmc/test.jsonl": 3861,
        "lcqmc/train_sample_30k.jsonl": 30000,
        "bq_corpus/train_sample_10k.jsonl": 10000,
    }
    for rel, want in expect.items():
        p = DATA / rel
        if not p.exists():
            ok = False
            print(f"[FAIL] 缺少 {rel}")
            continue
        with open(p, encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        flag = "OK " if n == want else "?? "
        print(f"{flag}{rel:<32} {n:>6} 行（预期 {want}）")

    if bert_path is None:
        print("\n模型缺失，跳过前向自检。")
        return 0 if ok else 1

    sec("4. 前向自检（8 条句对，4 层 BERT，不训练）")
    from transformers import BertTokenizer
    from common.model import build_biencoder, build_crossencoder
    from common.data import load_jsonl

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BertTokenizer.from_pretrained(str(bert_path))
    rows = load_jsonl(DATA / "afqmc" / "validation.jsonl")[:8]

    def enc(texts, max_len):
        e = tok(texts, max_length=max_len, truncation=True,
                padding="max_length", return_tensors="pt")
        return {k: v.to(device) for k, v in e.items() if k in
                ("input_ids", "attention_mask", "token_type_ids")}

    a = enc([r["sentence1"] for r in rows], 64)
    b = enc([r["sentence2"] for r in rows], 64)
    labels = [r["label"] for r in rows]

    t0 = time.time()
    bi = build_biencoder(str(bert_path), num_hidden_layers=4).to(device).eval()
    with torch.no_grad():
        u, v = bi(a, b)
        sims = (u * v).sum(-1)
    print(f"BiEncoder    : u{u.shape} v{v.shape}  cos={[round(x, 3) for x in sims.tolist()]}")
    print(f"               label={labels}")
    print(f"               耗时 {time.time() - t0:.1f}s")

    t0 = time.time()
    cross = build_crossencoder(str(bert_path), num_hidden_layers=4).to(device).eval()
    pair = tok([r["sentence1"] for r in rows], [r["sentence2"] for r in rows],
               max_length=128, truncation=True, padding="max_length", return_tensors="pt")
    pair = {k: v.to(device) for k, v in pair.items() if k in
            ("input_ids", "attention_mask", "token_type_ids")}
    with torch.no_grad():
        logits = cross(**pair)
    print(f"CrossEncoder : logits{tuple(logits.shape)}  耗时 {time.time() - t0:.1f}s")

    if torch.cuda.is_available():
        print(f"峰值显存      : {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB")

    print("\n结论：环境可用，可以开始跑基线 / 训练。" if ok else "\n结论：有检查项失败，先按上面提示修。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
