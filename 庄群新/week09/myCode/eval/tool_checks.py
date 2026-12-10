# -*- coding: utf-8 -*-
"""模型工具 + 循环的回归检查（不需要 API Key）。

两层：
  A. 工具层 —— 7 条固定输入，断言输出字段。模型换了、路径变了、预处理改了，这里会先红。
  B. 循环层 —— 用 eval/mock_plan.json 跑一遍完整循环，断言步数、工具顺序、无失败步。

    python eval/tool_checks.py
"""

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tools import registry          # noqa: E402

CASES = [
    # (说明, 工具, 参数, 断言函数)
    ("日语混汉字 → ja",
     "detect_language", {"text": "日経平均は一時4万円を突破した"},
     lambda r: r.ok and r.data["label"] == "ja" and r.data["conf"] > 0.9),

    ("中文 → zh",
     "detect_language", {"text": "央行宣布下调存款准备金率0.5个百分点"},
     lambda r: r.ok and r.data["label"] == "zh"),

    ("纯数字 → 无结果，不瞎猜",
     "detect_language", {"text": "12345 67890 !!!"},
     lambda r: not r.ok and r.error_type in ("empty", "exec_error")),

    ("央行降准 → 金融组",
     "classify_topic", {"text": "央行宣布下调存款准备金率0.5个百分点"},
     lambda r: r.ok and r.data["group"] == "金融" and r.data["conf"] > 0.8),

    ("车企交付 → 汽车",
     "classify_topic", {"text": "多家车企公布11月交付量创新高"},
     lambda r: r.ok and r.data["label"] == "汽车" and r.data["queue"] == "review"),

    ("同义对 ≥ 阈值，异义对 < 阈值",
     "match_questions", {"query": "央行宣布下调存款准备金率0.5个百分点",
                         "candidates": ["日経平均は一時4万円を突破した",
                                        "央行降准0.5个百分点，释放长期资金约1万亿元"]},
     lambda r: r.ok and r.data["results"][1]["is_match"] and not r.data["results"][0]["is_match"]),

    ("候选只有 1 条 → 参数错误",
     "match_questions", {"query": "x", "candidates": ["只有一条"]},
     lambda r: (not r.ok) and r.error_type == "exec_error" and "参数错误" in r.content),
]


def run_tool_cases() -> int:
    print("== A. 工具层 ==")
    failed = 0
    for desc, tool, args, check in CASES:
        t = time.perf_counter()
        r = registry.dispatch(tool, args)
        ms = (time.perf_counter() - t) * 1000
        try:
            passed = bool(check(r))
        except Exception as e:
            passed = False
            desc += f"（断言抛异常：{e}）"
        print(f"  {'PASS' if passed else 'FAIL'}  {tool:16s} {ms:7.0f}ms  {desc}")
        if not passed:
            failed += 1
            print(f"        content={r.content[:160]!r} data={r.data}")
    return failed


def run_loop_case() -> int:
    print("== B. 循环层（mock 剧本）==")
    from agent.llm import MockLLM
    from agent.loop import run

    plan = HERE / "mock_plan.json"
    llm = MockLLM(plan)
    events = []
    traj = run(llm.question, llm, emit=events.append, max_steps=8)

    tools_seq = [s["tool"] for s in traj["steps"]]
    expect = ["detect_language", "classify_topic", "classify_topic",
              "classify_topic", "match_questions"]
    checks = [
        ("5 次工具调用", len(traj["steps"]) == 5),
        ("顺序正确", tools_seq == expect),
        ("没有失败步", all(s["ok"] for s in traj["steps"])),
        ("有最终回答", len(traj["final_answer"]) > 20 and not traj["final_answer"].startswith("（")),
        ("事件流成对", events[0]["type"] == "start" and events[-1]["type"] == "end"),
        ("有 overview", any(e["type"] == "overview" for e in events)),
    ]
    failed = 0
    for desc, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {desc}")
        failed += 0 if ok else 1
    print(f"  轨迹：{len(traj['steps'])} 步｜{traj['total_ms']}ms｜工具序列 {tools_seq}")
    return failed


def main() -> int:
    failed = run_tool_cases() + run_loop_case()
    print(f"\n{'全部通过' if failed == 0 else f'{failed} 项失败'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())