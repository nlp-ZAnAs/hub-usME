"""
评测运行器：题集 + 快照池 → 逐题跑 agent → 判分 → 汇总

关键：用 mode="snapshot"（不联网搜索），分数可复现。
生成层每题调 DeepSeek（这是唯一消耗 API 的地方）。
"""

import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(EVAL_DIR))

import orchestrator
import judge
import snapshot_builder as sb
import config


def run(limit: int | None = None) -> dict:
    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))["questions"]
    if limit:
        questions = questions[:limit]

    rows = []
    for q in questions:
        print(f"\n[{q['id']}] {q['question']}")
        # 缺失快照就跳过（no_2030/no_realtime 这类拒答题快照可能为空）
        try:
            snapshot = sb.load_snapshot(q.get("snapshot", ""))
        except FileNotFoundError:
            snapshot = {"pages": []}

        t0 = time.time()
        result = orchestrator.answer(q["question"], mode="snapshot", snapshot=snapshot)
        dt = time.time() - t0

        checks = judge.judge_one(q, result)
        rows.append({
            "id": q["id"], "class": q["class"], "question": q["question"],
            "answer": result.get("answer", ""),
            "grounded": result.get("grounded"),
            "checks": checks, "seconds": round(dt, 2),
        })
        flag = "✅" if checks["final"] else "❌"
        print(f"  {flag} {checks} | {result.get('answer','')[:60]}")

    # 汇总
    total = len(rows)
    passed = sum(1 for r in rows if r["checks"]["final"])
    by_class = {}
    for qc in "ABCDE":
        cr = [r for r in rows if r["class"] == qc]
        if cr:
            by_class[qc] = f"{sum(1 for r in cr if r['checks']['final'])}/{len(cr)}"

    summary = {
        "total": total, "passed": passed,
        "accuracy": round(passed / total, 4) if total else 0,
        "by_class": by_class,
        "avg_seconds": round(sum(r["seconds"] for r in rows) / total, 2) if total else 0,
    }
    print("\n=== 汇总 ===", json.dumps(summary, ensure_ascii=False, indent=2))

    out = ROOT / "data" / "eval_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("结果已存：", out)
    return summary


if __name__ == "__main__":
    if config.check(need_llm=True, need_search=False):
        print("LLM key 未配置")
        raise SystemExit(1)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run(limit)
