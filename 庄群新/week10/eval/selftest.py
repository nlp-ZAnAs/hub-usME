# -*- coding: utf-8 -*-
"""离线自检：不花一分钱、不联网，把「检索层」和「工具层」都量一遍。

三块：
  1. 检索指标：Hit@1 / Hit@3 / MRR（题在 eval/questions.json）
  2. 阈值体检：负样本（词库里没有的问题）会不会被硬塞进上下文
  3. 工具边界：dispatch 永不抛异常；联网工具在没有 Key 时返回 fail 而不是崩

跑法（不需要任何环境变量）：
    python eval/selftest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from knowledge.retrieve import DEFAULT_MIN_SCORE, get_retriever   # noqa: E402


def retrieval_report(retriever, data: dict, top_k: int = 4) -> dict:
    hits1 = hits3 = 0
    mrr = 0.0
    misses = []
    top_scores = []
    for item in data["positives"]:
        results = retriever.search(item["q"], top_k=top_k)
        terms = [r["term"] for r in results]
        top_scores.append(results[0]["score"] if results else 0.0)
        rank = next((i + 1 for i, t in enumerate(terms) if t in item["gold"]), None)
        if rank:
            hits1 += rank == 1
            hits3 += rank <= 3
            mrr += 1.0 / rank
        else:
            misses.append({"q": item["q"], "top3": terms[:3]})
    n = len(data["positives"])

    false_hits = []
    for q in data["negatives"]:
        results = retriever.search(q, top_k=top_k)
        kept = [r for r in results if r["score"] >= DEFAULT_MIN_SCORE]
        if kept:
            false_hits.append({"q": q, "kept": [(r["term"], r["score"]) for r in kept]})

    return {
        "n_positive": n,
        "hit@1": round(hits1 / n, 3),
        "hit@3": round(hits3 / n, 3),
        "mrr": round(mrr / n, 3),
        "miss": misses,
        "positive_top1_min": round(min(top_scores), 3),
        "positive_top1_max": round(max(top_scores), 3),
        "min_score_threshold": DEFAULT_MIN_SCORE,
        "negative_false_hits": false_hits,
        "negative_false_hit_rate": round(len(false_hits) / len(data["negatives"]), 3),
    }


def tool_report() -> dict:
    from tools import registry
    out = {}
    # 1) 不存在的工具名不能抛异常
    r = registry.dispatch("no_such_tool", {})
    out["unknown_tool_ok"] = (not r.ok) and r.error_type == "exec_error"

    # 2) 参数缺失要返回参数错误，而不是崩
    r = registry.dispatch("search_local_knowledge", {})
    out["missing_param_ok"] = (not r.ok) and r.error_type == "param"

    # 3) 本地检索工具正常返回
    r = registry.dispatch("search_local_knowledge", {"query": "余弦相似度和内积什么关系", "top_k": 3})
    out["local_ok"] = r.ok and any("余弦" in str(h.get("term", "")) for h in r.data.get("hits", []))

    # 4) 没有 Key 时联网工具要 fail（demo 模式），不能抛异常
    from tools import web_search
    r = web_search.search_web("DeepSeek 网页搜索", count=2, api_key="")
    out["web_no_key_fail"] = (not r.ok) and r.error_type == "exec_error"

    # 5) 模式过滤：本地模式只能看到本地工具
    out["local_mode_tools"] = registry.names("local")
    out["web_mode_tools"] = registry.names("web")
    return out


def main() -> int:
    data = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    retriever = get_retriever()

    rep = retrieval_report(retriever, data)
    print("== 检索层 ==")
    print(f"题量 {rep['n_positive']}    Hit@1 {rep['hit@1']:.2f}   Hit@3 {rep['hit@3']:.2f}   MRR {rep['mrr']:.3f}")
    print(f"正样本 top1 分数区间：{rep['positive_top1_min']} ~ {rep['positive_top1_max']}"
          f"（阈值 {rep['min_score_threshold']}）")
    print(f"负样本误召率：{rep['negative_false_hit_rate']:.2f}"
          f"（{len(rep['negative_false_hits'])}/{len(data['negatives'])}）")
    for m in rep["miss"]:
        print("  MISS", m["q"], "→ 实际 top3", m["top3"])
    for f in rep["negative_false_hits"]:
        print("  FALSE HIT", f["q"], "→", f["kept"])

    print("\n== 工具层 ==")
    for k, v in tool_report().items():
        print(f"  {'OK ' if v else 'BAD'}  {k}: {v}")

    ok = (rep["hit@3"] >= 0.8 and rep["negative_false_hit_rate"] <= 0.2
          and all(tool_report().values()))
    print("\n结论：", "通过" if ok else "未达标，看上面 BAD/MISS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
