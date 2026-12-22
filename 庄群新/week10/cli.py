# -*- coding: utf-8 -*-
"""命令行入口：不打开网页也能跑同一个循环。

    python cli.py "BiEncoder 和 CrossEncoder 有什么区别" --mode local
    python cli.py "DeepSeek 网页搜索怎么收费" --mode web
    python cli.py "langchain 最新版本更新了什么" --mode auto
    python cli.py --retrieve "余弦相似度"      # 只跑检索，不花 token
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config
from agent.loop import run
from tools import registry


def _printer(event: dict) -> None:
    t = event.get("type")
    if t == "start":
        print(f"[start] 模式={event['mode']} 模型={event['model']} 工具={event['tools']}")
    elif t == "thinking":
        print(f"[think] {event['content']}")
    elif t == "tool_start":
        print(f"[tool ] #{event['step']} {event['tool']} {event['args']}")
    elif t == "step":
        s = event["step"]
        head = "OK " if s["ok"] else f"BAD({s['error_type']})"
        print(f"[{head}] {s['latency_ms']}ms  返回 {len(s['observation'])} 字")
        if s["data"].get("hits"):
            print("        命中：", "、".join(f"{h['term']}({h['score']:.2f})" for h in s["data"]["hits"]))
        if s["data"].get("items"):
            print("        网页：", "、".join((i.get("title") or "")[:24] for i in s["data"]["items"][:5]))
    elif t == "final":
        print("\n" + "=" * 60 + "\n" + event["answer"] + "\n" + "=" * 60)
    elif t == "overview":
        print(f"[done ] {event['total_ms']}ms  工具 {event['steps']} 次  "
              f"失败 {event['errors']} 次  tokens {event['tokens']}")
    elif t == "error":
        print("[error]", event["message"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="")
    ap.add_argument("--mode", default="local", choices=list(config.MODES))
    ap.add_argument("--max-steps", type=int, default=config.DEFAULT_MAX_STEPS)
    ap.add_argument("--retrieve", action="store_true", help="只跑本地检索，不调模型")
    args = ap.parse_args()

    if args.retrieve:
        from knowledge.retrieve import get_retriever
        q = args.question or "BiEncoder 和 CrossEncoder 有什么区别"
        for h in get_retriever().search(q, top_k=5):
            flag = "  低" if h["low_confidence"] else ""
            print(f'{h["score"]:.4f}  {h["term"]}{flag}\n           {h["plain"][:70]}')
        return 0

    if not args.question:
        ap.print_help()
        return 1

    from agent.llm import ChatLLM, LLMError
    try:
        llm = ChatLLM()
    except LLMError as e:
        print("启动失败：", e)
        return 2

    run(args.question, llm, emit=_printer, max_steps=args.max_steps, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
