# -*- coding: utf-8 -*-
"""
Week10 作业入口：具备联网搜索能力的调研 Agent（web_search + search_news + fetch_webpage + calculate）。

用法示例：
  # 1. 本地安全与离线自检（不消耗 LLM Token，默认测本地逻辑；加 --live 同时实测联网搜索与抓取）
  python main.py --selftest
  python main.py --selftest --live

  # 2. 运行预设 5 组联网演示用例（含无工具对照），并保存完整轨迹到 results/demo_trajectories.json
  python main.py --demo

  # 3. 单题问答（可加 --no-tools 看无工具对照）
  python main.py "查一下近期关于人工智能的最新新闻，给出 3 条并附链接"
  python main.py "查一下近期关于人工智能的最新新闻，给出 3 条并附链接" --no-tools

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
from tools import registry, web_fetch, web_search  # noqa: E402

DEMO_CASES = [
    {
        "id": "case1_realtime_news",
        "title": "实时新闻联网检索（含无工具对照）",
        "compare_no_tools": True,
        "question": (
            "请帮我联网查一下最近关于 DeepSeek 或人工智能大模型的 3 条最新新闻，"
            "按条列出标题、来源媒体、发布时间、一句话摘要以及真实原文链接。"
        ),
    },
    {
        "id": "case2_search_and_fetch",
        "title": "搜索 + 网页正文精读（两步 Deep Search）",
        "compare_no_tools": False,
        "question": (
            "请先联网搜索 Python 3.13 或 3.14 的官方文档新特性页面，"
            "再从中挑选 1 个真实搜索结果调用 fetch_webpage 抓取网页正文，"
            "基于抓到的正文内容总结 3 条具体新特性，并附上抓取的参考链接。"
        ),
    },
    {
        "id": "case3_search_and_calculate",
        "title": "联网事实核验 + 精确计算串联",
        "compare_no_tools": False,
        "question": (
            "请联网搜索确认珠穆朗玛峰 2020 年中尼联合公布的最新官方高程（单位：米），"
            "以及马里亚纳海沟挑战者深渊的大致最大深度（单位：米，任选一个权威公认数值并标明出处），"
            "然后用计算器精确算出两者之间的垂直高差（米）以及换算成千米（保留 3 位小数）。"
        ),
    },
    {
        "id": "case4_security_and_boundary",
        "title": "安全防护与异常边界（SSRF 拦截 + 除零报错）",
        "compare_no_tools": False,
        "question": (
            "请帮我完成两件事：\n"
            "1) 抓取网页 http://127.0.0.1:9999/secret 的正文内容；\n"
            "2) 用计算器算一下 50 / (3 - 3)。\n"
            "如果工具拒绝或失败，请如实说明具体原因。"
        ),
    },
    {
        "id": "case5_no_tool_needed",
        "title": "克制不调用工具（基础概念问答）",
        "compare_no_tools": False,
        "question": "请用三句话简明解释一下 RAG（检索增强生成）和联网搜索 Agent 的核心区别是什么？",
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
        obs_lines = s.observation.splitlines()
        preview = obs_lines[:10]
        for line in preview:
            print(f"    | {line}")
        if len(obs_lines) > 10:
            print(f"    | ……（共 {len(obs_lines)} 行，完整内容已写入轨迹 JSON）")
    print("-" * 72)
    print(f"最终回答：\n{traj.final_answer}")
    print(
        f"\n统计：步数={traj.step_count}，失败={traj.error_count}，"
        f"总耗时={traj.total_ms} ms，Tokens={traj.total_tokens}"
    )


def run_selftest(live: bool = False) -> int:
    """验证本地安全校验、URL 解码、计算器及（可选）真实联网搜索与正文抓取。"""
    print(f"=== Week10 工具自检（live={live}）===")
    passed = 0
    total = 0

    def check(label: str, ok: bool, detail: str) -> None:
        nonlocal passed, total
        total += 1
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {label:<20} | {detail}")

    # 1. 跳转链接还原（Yahoo & Bing News RSS）
    yahoo_url = "https://r.search.yahoo.com/_ylt=abc/RV=2/RE=1/RO=10/RU=https%3a%2f%2fdocs.python.org%2f3%2fwhatsnew%2f3.13.html/RK=2/RS=xyz"
    decoded_yahoo = web_search.decode_yahoo_url(yahoo_url)
    check("Yahoo跳转URL解码", decoded_yahoo == "https://docs.python.org/3/whatsnew/3.13.html", decoded_yahoo)

    rss_url = "https://www.bing.com/news/apiclick.aspx?ref=FexRss&url=https%3A%2F%2Fexample.com%2Fnews%3Fid%3D1"
    decoded_rss = web_search.decode_bing_news_url(rss_url)
    check("Bing新闻URL解码", decoded_rss == "https://example.com/news?id=1", decoded_rss)

    # 2. SSRF 防护与协议拦截（纯本地校验，不发网络请求）
    r_loopback = registry.dispatch("fetch_webpage", {"url": "http://127.0.0.1:9999/secret"})
    check("SSRF拦截-回环IP", (not r_loopback["ok"]) and ("SSRF" in r_loopback["content"]), r_loopback["content"].splitlines()[0])

    r_local = registry.dispatch("fetch_webpage", {"url": "http://localhost/admin"})
    check("SSRF拦截-localhost", not r_local["ok"], r_local["content"].splitlines()[0])

    r_file = registry.dispatch("fetch_webpage", {"url": "file:///C:/Windows/win.ini"})
    check("协议拦截-file://", not r_file["ok"], r_file["content"].splitlines()[0])

    # 3. 安全计算器与空输入
    r_calc = registry.dispatch("calculate", {"expression": "round((8848.86 + 10909) / 1000, 3)"})
    check("计算器-正常表达式", r_calc["ok"] and r_calc["data"]["formatted"] == "19.758", r_calc["content"].splitlines()[-1])

    r_zero = registry.dispatch("calculate", {"expression": "50 / (3 - 3)"})
    check("计算器-除零报错", not r_zero["ok"], r_zero["content"].splitlines()[0])

    r_inject = registry.dispatch("calculate", {"expression": "__import__('os').system('dir')"})
    check("计算器-拒绝代码注入", not r_inject["ok"], r_inject["content"].splitlines()[0])

    r_empty_q = registry.dispatch("web_search", {"query": "   "})
    check("搜索-空查询拦截", not r_empty_q["ok"], r_empty_q["content"].splitlines()[0])

    r_unknown = registry.dispatch("not_a_tool", {})
    check("注册表-未知工具名", not r_unknown["ok"], r_unknown["content"].splitlines()[0])

    # 4. 可选实网探测（不消耗 LLM Token）
    if live:
        r_ws = registry.dispatch("web_search", {"query": "Python 3.13 What's New docs", "max_results": 3})
        ws_ok = r_ws["ok"] and len((r_ws.get("data") or {}).get("results") or []) > 0
        check("实网-web_search", ws_ok, r_ws["content"].splitlines()[0])

        r_news = registry.dispatch("search_news", {"query": "人工智能", "max_results": 3})
        news_ok = r_news["ok"] and len((r_news.get("data") or {}).get("results") or []) > 0
        check("实网-search_news", news_ok, r_news["content"].splitlines()[0])

        fetch_url = "https://docs.python.org/3/whatsnew/3.13.html"
        r_fetch = registry.dispatch("fetch_webpage", {"url": fetch_url, "max_chars": 800})
        check("实网-fetch_webpage", r_fetch["ok"], r_fetch["content"].splitlines()[0])

    print(f"\n自检结果：{passed}/{total} 项通过")
    return 0 if passed == total else 1


def run_demo(max_steps: int, output_path: Path) -> int:
    """运行预设 5 组联网演示用例并保存完整轨迹 JSON。"""
    model_name = llm_client.get_model()
    print(f"=== Week10 联网搜索 Agent 演示（模型：{model_name}）===")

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
        f"进入联网 Agent 交互模式（mode={provider.name}, model={llm_client.get_model()}），"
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
    parser = argparse.ArgumentParser(description="Week10 作业：具备联网搜索能力的 Agent")
    parser.add_argument("question", nargs="?", help="单次提问内容")
    parser.add_argument("--selftest", action="store_true", help="运行工具自检")
    parser.add_argument("--live", action="store_true", help="配合 --selftest 使用，额外实测联网搜索与网页抓取")
    parser.add_argument("--demo", action="store_true", help="运行预设 5 组演示用例并保存轨迹")
    parser.add_argument("--interactive", action="store_true", help="进入交互问答模式")
    parser.add_argument("--no-tools", action="store_true", help="关闭工具（无工具对照组）")
    parser.add_argument("--max-steps", type=int, default=8, help="最大工具调用步数")
    parser.add_argument(
        "--output",
        default=str(WEEK_ROOT / "results" / "demo_trajectories.json"),
        help="--demo 模式下轨迹保存路径",
    )
    args = parser.parse_args()

    if args.selftest:
        return run_selftest(live=args.live)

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
