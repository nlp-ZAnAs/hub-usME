# -*- coding: utf-8 -*-
"""命令行入口：看清每一步，比什么都重要。

    python cli.py "你的问题"                 # 真实模型
    python cli.py --mock-llm                 # 剧本模式（默认用 eval/mock_plan.json）
    python cli.py --tools                   # 只列工具清单，不跑循环
    python cli.py "问题" --json              # 轨迹输出成 JSON
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config                                   # noqa: E402
from agent.loop import run                      # noqa: E402
from tools import registry                      # noqa: E402

C_DIM, C_OK, C_ERR, C_TOOL, C_END = "\033[2m", "\033[32m", "\033[31m", "\033[36m", "\033[0m"


def make_printer(use_color: bool = True):
    def p(e: dict) -> None:
        t = e.get("type")
        if t == "start":
            print(f"{C_TOOL}▶ 模式 {e['mode']}｜工具 {len(e['tools'])} 个："
                  f"{', '.join(e['tools'])}｜上限 {e['max_steps']} 步{C_END}")
        elif t == "thinking":
            print(f"{C_DIM}  思考：{e['content'][:120]}{C_END}")
        elif t == "tool_start":
            args = json.dumps(e["args"], ensure_ascii=False)
            print(f"{C_TOOL}  → 第{e['step']}步 {e['tool']}({args[:160]}){C_END}")
        elif t == "step":
            s = e["step"]
            flag = f"{C_OK}OK{C_END}" if s["ok"] else f"{C_ERR}ERR {s['error_type']}{C_END}"
            print(f"    {flag} {s['latency_ms']}ms｜{s['observation'].splitlines()[0][:120]}")
        elif t == "final":
            tag = "（步数用尽，强制收尾）" if e.get("forced") else ""
            print(f"\n{C_OK}■ 最终回答{tag}{C_END}\n{e['answer']}\n")
        elif t == "overview":
            print(f"{C_DIM}[统计] 步数 {e['steps']}｜失败 {e['errors']}｜"
                  f"总耗时 {e['total_ms']}ms｜tokens {e['tokens']}{C_END}")
        elif t == "error":
            print(f"{C_ERR}✗ {e['message']}{C_END}")
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="", help="问题；--mock-llm 时可省略")
    ap.add_argument("--mock-llm", nargs="?", const=str(HERE / "eval" / "mock_plan.json"),
                    default="", help="剧本模式，可指定 plan.json 路径")
    ap.add_argument("--max-steps", type=int, default=config.DEFAULT_MAX_STEPS)
    ap.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    ap.add_argument("--tools", action="store_true", help="列出工具 schema 后退出")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    missing = config.check_model_files()
    if missing:
        print("缺少模型文件：", *missing, sep="\n  ")
        return 2

    if args.tools:
        print(json.dumps(registry.specs(), ensure_ascii=False, indent=2))
        return 0

    question = args.question
    if args.mock_llm:
        from agent.llm import MockLLM
        plan_path = Path(args.mock_llm)
        if not plan_path.is_file():
            print(f"找不到剧本：{plan_path}")
            return 2
        llm = MockLLM(plan_path)
        question = question or llm.question
    else:
        from agent.llm import ChatLLM, LLMError
        try:
            llm = ChatLLM()
        except LLMError as e:
            print(f"{e}\n提示：先跑 --mock-llm 看循环，再配 Key 跑真实模型。")
            return 3

    emit = (lambda _e: None) if args.json else make_printer(not args.no_color)
    try:
        traj = run(question, llm, emit=emit, max_steps=args.max_steps)
    except Exception as e:
        print(f"运行失败：{type(e).__name__}: {e}")
        return 4

    if args.json:
        print(json.dumps(traj, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())