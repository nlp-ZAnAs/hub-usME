# -*- coding: utf-8 -*-
"""
Week09 作业入口：自定义工具 + 大模型 Function Calling（ReAct 循环）。

用法示例：
  # 1. 本地离线自检（不联网、不消耗 API，验证 3 个工具与异常边界）
  python main.py --selftest

  # 2. 运行预设 5 组演示用例（含无工具对照组），并保存轨迹到 results/demo_trajectories.json
  python main.py --demo

  # 3. 单题问答（可加 --no-tools 看无工具对照）
  python main.py "请计算 (2026**2 - 1998*1735) / sqrt(144)，结果保留 4 位小数"
  python main.py "请计算 (2026**2 - 1998*1735) / sqrt(144)，结果保留 4 位小数" --no-tools

  # 4. 交互式命令行问答
  python main.py --interactive
"""

import argparse
import json
import sys
from pathlib import Path

WEEK_ROOT = Path(__file__).resolve().parent
if str(WEEK_ROOT) not in sys.path:
    sys.path.insert(0, str(WEEK_ROOT))

from common import llm_client  # noqa: E402
from common.trajectory import Trajectory  # noqa: E402
from harness.react import FunctionCallProvider, NoToolProvider, run_agent  # noqa: E402
from tools import registry  # noqa: E402

DEMO_CASES = [
    {
        "id": "case1_calculator",
        "title": "单工具精确计算（含无工具对照）",
        "compare_no_tools": True,
        "question": (
            "请精确计算 (2026**2 - 1998*1735) / sqrt(144) + log10(202600)，"
            "最后结果保留 4 位小数。"
        ),
    },
    {
        "id": "case2_langid_multi",
        "title": "复用 week03 语种识别模型（多语种批量识别）",
        "compare_no_tools": False,
        "question": (
            "请用我第 3 周训练的本地语种识别模型，分别识别下面三句话的语种并给出置信度：\n"
            "1) 저는 한국 음식을 아주 좋아합니다.\n"
            "2) ฉันชอบอ่านหนังสือทุกวัน\n"
            "3) Tôi thích uống cà phê vào buổi sáng."
        ),
    },
    {
        "id": "case3_chain_lm_and_calc",
        "title": "多工具串联（week04 语言模型 PPL + 计算器算比值）",
        "compare_no_tools": True,
        "question": (
            "请用我第 4 周训练的中文语言模型分别计算下面两句话的困惑度 PPL：\n"
            "句子 A：今天天气真好，我们一起去公园散步吧。\n"
            "句子 B：散步去公园一起天真好天气今天吧我们。\n"
            "然后再用计算器精确算出句子 B 的 PPL 是句子 A 的多少倍（保留 2 位小数），"
            "并给出句子 A 末尾最可能的下一个字。"
        ),
    },
    {
        "id": "case4_boundary_handling",
        "title": "异常/边界处理（纯符号输入与除零算式）",
        "compare_no_tools": False,
        "question": (
            "请帮我完成两件事：\n"
            "1) 用本地语种识别模型识别文本 '123456 !!! ???' 是什么语言；\n"
            "2) 用计算器算一下 100 / (5 - 5)。\n"
            "如果工具无法完成，请如实说明原因。"
        ),
    },
    {
        "id": "case5_no_tool_needed",
        "title": "克制不调用工具（普通概念问答）",
        "compare_no_tools": False,
        "question": "用两三句话简明解释一下什么是大模型 Agent 里的 Function Calling？",
    },
]


def print_trajectory(traj: Trajectory) -> None:
    print(f"\n[{traj.mode}] 问题：{traj.question}")
    print("-" * 72)
    if not traj.steps:
        print("（未调用任何工具，模型直接作答）")
    for s in traj.steps:
        status = "OK" if s.ok else f"FAIL({s.error_type})"
        args_str = json.dumps(s.args, ensure_ascii=False)
        print(f"Step {s.step} | {s.tool}({args_str}) -> {status} [{s.latency_ms} ms]")
        for line in s.observation.splitlines():
            print(f"    | {line}")
    print("-" * 72)
    print(f"最终回答：\n{traj.final_answer}")
    print(
        f"\n统计：步数={traj.step_count}，失败={traj.error_count}，"
        f"总耗时={traj.total_ms} ms，Tokens={traj.total_tokens}"
    )


def run_selftest() -> int:
    """不联网、不依赖 API Key，快速验证三个工具与错误处理逻辑。"""
    print("=== Week09 本地工具离线自检 ===")
    checks: list[tuple[str, str, dict, bool]] = [
        ("计算器-正常表达式", "calculate", {"expression": "(2026**2 - 1998*1735) / sqrt(144)"}, True),
        ("计算器-除零报错", "calculate", {"expression": "100 / (5 - 5)"}, False),
        ("计算器-拒绝危险注入", "calculate", {"expression": "__import__('os').system('echo hi')"}, False),
        ("计算器-乘方符号提示", "calculate", {"expression": "2^10"}, False),
        ("语种模型-韩语", "detect_language", {"text": "저는 한국 음식을 아주 좋아합니다."}, True),
        ("语种模型-泰语", "detect_language", {"text": "ฉันชอบอ่านหนังสือทุกวัน"}, True),
        ("语种模型-纯标点边界", "detect_language", {"text": "123456 !!! ???"}, False),
        ("语言模型-正常中文", "evaluate_chinese_fluency", {"text": "今天天气真好，我们一起去公园散步吧。"}, True),
        ("语言模型-乱序中文", "evaluate_chinese_fluency", {"text": "散步去公园一起天真好天气今天吧我们。"}, True),
        ("语言模型-非中文边界", "evaluate_chinese_fluency", {"text": "hello world"}, False),
        ("注册表-未知工具名", "unknown_tool", {}, False),
    ]

    passed = 0
    for label, tool_name, args, expect_ok in checks:
        res = registry.dispatch(tool_name, args)
        ok_match = res["ok"] is expect_ok
        passed += int(ok_match)
        flag = "PASS" if ok_match else "FAIL"
        first_line = res["content"].splitlines()[0] if res["content"] else ""
        print(f"[{flag}] {label:<16} -> ok={res['ok']} ({res['latency_ms']}ms) | {first_line}")

    # 额外断言：正常中文 PPL 应明显低于乱序中文
    ppl_good = registry.dispatch(
        "evaluate_chinese_fluency", {"text": "今天天气真好，我们一起去公园散步吧。"}
    )["data"]["ppl"]
    ppl_bad = registry.dispatch(
        "evaluate_chinese_fluency", {"text": "散步去公园一起天真好天气今天吧我们。"}
    )["data"]["ppl"]
    order_ok = ppl_good < ppl_bad
    print(
        f"[{'PASS' if order_ok else 'FAIL'}] 语言模型困惑度区分度 -> "
        f"正常句 PPL={ppl_good:.2f} < 乱序句 PPL={ppl_bad:.2f}"
    )

    total = len(checks) + 1
    passed += int(order_ok)
    print(f"\n自检结果：{passed}/{total} 项通过")
    return 0 if passed == total else 1


def run_demo(max_steps: int, output_path: Path) -> int:
    """运行预设 5 组演示用例并保存完整轨迹 JSON。"""
    model_name = llm_client.get_model()
    print(f"=== Week09 大模型工具调用演示（模型：{model_name}）===")

    fc_provider = FunctionCallProvider()
    no_tool_provider = NoToolProvider()
    records = []

    for case in DEMO_CASES:
        print(f"\n{'=' * 72}")
        print(f"用例 [{case['id']}]：{case['title']}")
        print(f"{'=' * 72}")

        item: dict = {
            "id": case["id"],
            "title": case["title"],
            "model": model_name,
            "question": case["question"],
        }

        if case.get("compare_no_tools"):
            no_traj = run_agent(case["question"], no_tool_provider, max_steps=max_steps)
            print_trajectory(no_traj)
            item["no_tools"] = no_traj.to_dict()

        fc_traj = run_agent(case["question"], fc_provider, max_steps=max_steps)
        print_trajectory(fc_traj)
        item["function_call"] = fc_traj.to_dict()
        records.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n完整轨迹已保存到：{output_path}")
    return 0


def run_interactive(max_steps: int, no_tools: bool) -> int:
    provider = NoToolProvider() if no_tools else FunctionCallProvider()
    print(
        f"进入交互模式（mode={provider.name}, model={llm_client.get_model()}），"
        "输入 exit/quit 退出。"
    )
    while True:
        try:
            q = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            return 0
        traj = run_agent(q, provider, max_steps=max_steps)
        print_trajectory(traj)


def main() -> int:
    parser = argparse.ArgumentParser(description="Week09 作业：大模型工具调用 Agent")
    parser.add_argument("question", nargs="?", help="单次提问内容")
    parser.add_argument("--selftest", action="store_true", help="离线自检所有本地工具")
    parser.add_argument("--demo", action="store_true", help="运行预设 5 组演示用例并保存结果")
    parser.add_argument("--interactive", action="store_true", help="进入交互问答模式")
    parser.add_argument("--no-tools", action="store_true", help="关闭工具（对照组）")
    parser.add_argument("--max-steps", type=int, default=8, help="最大工具调用步数")
    parser.add_argument(
        "--output",
        default=str(WEEK_ROOT / "results" / "demo_trajectories.json"),
        help="--demo 模式下轨迹保存路径",
    )
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()

    try:
        if args.demo:
            return run_demo(args.max_steps, Path(args.output))
        if args.interactive:
            return run_interactive(args.max_steps, args.no_tools)
        if args.question:
            provider = NoToolProvider() if args.no_tools else FunctionCallProvider()
            traj = run_agent(args.question, provider, max_steps=args.max_steps)
            print_trajectory(traj)
            return 0
    except llm_client.LLMConfigError as e:
        print(f"\n[配置提示] {e}", file=sys.stderr)
        return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
