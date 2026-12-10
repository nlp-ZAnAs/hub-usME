"""第九周作业：跑一组工具调用样例并落盘。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import ToolAgent  # noqa: E402

OUT = ROOT / "outputs"
CASES = [
    {
        "id": "match_dup",
        "query": "请判断这两句是不是同一个意思：「花呗怎么提额」和「如何提高花呗额度」",
    },
    {
        "id": "faq",
        "query": "花呗提额有什么办法？请先查 FAQ 再回答。",
    },
    {
        "id": "calc",
        "query": "帮我算一下 (1200-350)*1.05 等于多少",
    },
    {
        "id": "time",
        "query": "现在几点了？",
    },
    {
        "id": "match_diff",
        "query": "比较一下：「借呗可以先息后本吗」和「今天深圳下雨吗」，相不相似？",
    },
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "xpu"
    print(f"loading Qwen3-0.6B on {device} ...", flush=True)
    agent = ToolAgent(device=device, max_new_tokens=256)

    summary = []
    for case in CASES:
        print(f"\n===== {case['id']} =====", flush=True)
        print("Q:", case["query"], flush=True)
        log = agent.run(case["query"], max_rounds=3)
        for s in log.steps:
            print(f"-- round {s['round']} tool_calls={s.get('tool_calls')}", flush=True)
            if s.get("tool_results"):
                print("   results:", json.dumps(s["tool_results"], ensure_ascii=False)[:300], flush=True)
        print("A:", log.final[:500], flush=True)
        payload = {
            "id": case["id"],
            "query": case["query"],
            "steps": log.steps,
            "final": log.final,
        }
        path = OUT / f"case_{case['id']}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append(
            {
                "id": case["id"],
                "query": case["query"],
                "n_rounds": len(log.steps),
                "tools": [c["name"] for s in log.steps for c in s.get("tool_calls", [])],
                "final": log.final,
            }
        )

    (OUT / "results_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nDONE ->", OUT / "results_summary.json", flush=True)


if __name__ == "__main__":
    main()
