"""按课包重做：联网 search_news + 自选工具演示。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import ToolAgent  # noqa: E402
from hw_tools import tool_search_news, tool_search_report  # noqa: E402

OUT = ROOT / "outputs"
CASES = [
    {
        "id": "news_hik",
        "query": "海康威视最近有什么新闻？请先联网搜索再回答。",
    },
    {
        "id": "news_ezviz",
        "query": "萤石网络最近有什么公开报道？请联网查一下。",
    },
    {
        "id": "report_rag",
        "query": "请在年报里查：萤石网络2024年的营业收入大概是多少？",
    },
    {
        "id": "calc",
        "query": "帮我算一下 128*7+36",
    },
    {
        "id": "time",
        "query": "请用工具查询：现在几点了？",
    },
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    smoke = tool_search_news("海康威视", limit=3)
    (OUT / "search_news_smoke.json").write_text(
        json.dumps(smoke, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("search_news smoke ok=", smoke.get("ok"), "ms=", smoke.get("latency_ms"), flush=True)

    rag = tool_search_report("营业收入", company="萤石网络", year="2024", top_k=2)
    (OUT / "search_report_smoke.json").write_text(
        json.dumps(rag, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("search_report smoke ok=", rag.get("ok"), "err=", rag.get("error_type"), flush=True)

    print("loading Qwen3-0.6B ...", flush=True)
    agent = ToolAgent(device="xpu", max_new_tokens=384)
    summary = []
    for case in CASES:
        print(f"\n===== {case['id']} =====", flush=True)
        print("Q:", case["query"], flush=True)
        log = agent.run(case["query"], max_rounds=4)
        tools = [c["name"] for s in log.steps for c in s.get("tool_calls", [])]
        print("tools:", tools, flush=True)
        print("A:", (log.final or "")[:280], flush=True)
        payload = {
            "id": case["id"],
            "query": case["query"],
            "steps": log.steps,
            "final": log.final,
        }
        (OUT / f"case_{case['id']}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary.append(
            {
                "id": case["id"],
                "query": case["query"],
                "tools": tools,
                "final": log.final,
            }
        )

    (OUT / "results_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nDONE", OUT / "results_summary.json", flush=True)


if __name__ == "__main__":
    main()