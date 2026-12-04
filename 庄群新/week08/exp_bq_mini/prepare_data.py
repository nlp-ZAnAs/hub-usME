# -*- coding: utf-8 -*-
"""从 BQ Corpus（银行客服领域，与 AFQMC 不同域）切出一套小型数据集。

为什么选它：
  - 课件 code/data/bq_corpus 已有现成文件，无需联网下载；
  - train_sample_10k 只有 1 万条，正负各半（0.499），适合 4GB 显存快速跑完；
  - 领域与 AFQMC（金融问答）不同，可观察"换域后同方法掉多少"。

做了什么：
  1. 按字符截断到 MAX_CHARS（p99≈39，128 足够），顺手修掉 validation/test 里
     两三行 2 万~4 万字符的异常拼接；
  2. 按 label 分层抽样：train 6000 / val 1500 / test 2000，seed=42 可复现；
  3. 写出 data/ 下三个 jsonl + stats.json（记录来源、抽样量、截断次数）。
"""
import json
import random
from pathlib import Path

SEED = 42
MAX_CHARS = 128
SPLIT = {"train": 6000, "validation": 1500, "test": 2000}

SRC = Path(r"D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新\week08\code\data\bq_corpus")
DST = Path(__file__).resolve().parent / "data"
SRC_FILES = {
    "train": "train_sample_10k.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}


def load(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def truncate(text, n=MAX_CHARS):
    return text[:n]


def main():
    random.seed(SEED)
    DST.mkdir(parents=True, exist_ok=True)
    stats = {"source": str(SRC), "seed": SEED, "max_chars": MAX_CHARS, "splits": {}}

    for split, fname in SRC_FILES.items():
        rows = load(SRC / fname)
        n_trunc = 0
        for r in rows:
            for k in ("sentence1", "sentence2"):
                if len(r[k]) > MAX_CHARS:
                    n_trunc += 1
                r[k] = truncate(r[k])
        # 分层抽样，正负各取一半配额
        pos = [r for r in rows if int(r["label"]) == 1]
        neg = [r for r in rows if int(r["label"]) == 0]
        want = SPLIT[split]
        n_pos = min(len(pos), want // 2)
        n_neg = min(len(neg), want - n_pos)
        picked = random.sample(pos, n_pos) + random.sample(neg, n_neg)
        random.shuffle(picked)

        out = DST / f"{split}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in picked:
                f.write(json.dumps({"sentence1": r["sentence1"],
                                    "sentence2": r["sentence2"],
                                    "label": int(r["label"])}, ensure_ascii=False) + "\n")
        pos_rate = sum(int(r["label"]) for r in picked) / len(picked)
        stats["splits"][split] = {
            "file": out.name,
            "n": len(picked),
            "pos_rate": round(pos_rate, 4),
            "truncated_sentences": n_trunc,
            "source_rows": len(rows),
        }
        print(f"{split:11s} {len(picked):5d} 条  正例率 {pos_rate:.3f}  截断 {n_trunc} 句  <- {fname} ({len(rows)} 条)")

    (DST / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出目录：{DST}")


if __name__ == "__main__":
    main()