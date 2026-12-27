# -*- coding: utf-8 -*-
"""
周作业 · 本地环境自检（不训练、不写产物）

放在 weekNN/ 根目录运行；代码在 weekNN/code/。
检查：解释器与依赖 → 本地 BERT 路径 → 数据条数 → 两个模型各一次前向（8 条句对）。

用法：
  C:\\Users\\Corey1016\\.conda\\envs\\py312\\python.exe -X utf8 check_env.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
sys.path.insert(0, str(CODE))
DATA = CODE / "data"


def sec(t):
    print("\n" + "=" * 66 + f"\n{t}\n" + "=" * 66)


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
    for opt in ("faiss", "openai"):
        try:
            __import__(opt)
            print(f"{opt:<12}: 已装")
        except Exception:
            print(f"{opt:<12}: 未装（可选，主链路不依赖）")

    sec("2. 本地预训练模型")
    from common.model_paths import BERT_MODEL_DIR, resolve_model_path
    try:
        bert_path = resolve_model_path(BERT_MODEL_DIR)
        print(f"命中路径    : {bert_path}")
        print(f"权重大小    : {(bert_path / 'pytorch_model.bin').stat().st_size / 1024**2:.0f} MB")
    except Exception as e:
        ok = False
        print(f"[FAIL] {type(e).__name__}: {e}")
        bert_path = None

    sec("3. 数据文件")
    files = sorted(DATA.rglob("*.jsonl")) if DATA.exists() else []
    if not files:
        ok = False
        print("[FAIL] code/data 下没有 jsonl")
    for p in files:
        with open(p, encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        print(f"{p.relative_to(DATA)!s:<34} {n:>7} 行")

    if bert_path is None:
        print("\n模型缺失，跳过前向自检。")
        return 0 if ok else 1

    sec("4. 前向自检（8 条句对，4 层 BERT，不训练）")
    import json
    from transformers import BertTokenizer
    from common.model import build_biencoder, build_crossencoder

    pair_file = next((p for p in files if p.name.startswith("validation")), files[0])
    rows = []
    with open(pair_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= 8:
                break
    print(f"样本来源    : {pair_file.relative_to(DATA)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BertTokenizer.from_pretrained(str(bert_path))
    s1 = [r["sentence1"] for r in rows]
    s2 = [r["sentence2"] for r in rows]

    def enc(texts, max_len):
        e = tok(texts, max_length=max_len, truncation=True,
                padding="max_length", return_tensors="pt")
        return {k: v.to(device) for k, v in e.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")}

    a, b = enc(s1, 64), enc(s2, 64)
    bi = build_biencoder(str(bert_path), num_hidden_layers=4).to(device).eval()
    with torch.no_grad():
        u, v = bi(a, b)
        sims = (u * v).sum(-1)
    print(f"BiEncoder   : u{tuple(u.shape)} v{tuple(v.shape)}  cos={[round(x, 3) for x in sims.tolist()]}")

    pair = tok(s1, s2, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
    pair = {k: v.to(device) for k, v in pair.items()
            if k in ("input_ids", "attention_mask", "token_type_ids")}
    cross = build_crossencoder(str(bert_path), num_hidden_layers=4).to(device).eval()
    with torch.no_grad():
        logits = cross(**pair)
    print(f"CrossEncoder: logits{tuple(logits.shape)}")
    if torch.cuda.is_available():
        print(f"峰值显存     : {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB")

    print("\n结论：环境可用。" if ok else "\n结论：有检查项失败。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
