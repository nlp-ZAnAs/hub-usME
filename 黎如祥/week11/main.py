# -*- coding: utf-8 -*-
"""
Week11 作业入口：自制实用 Skill（homework_reviewer）+ 渐进式披露 Harness。

用法示例：
  # 1. 查看已注册 Skill 的三层渐进式披露 token 账单（无需 API Key）
  python main.py --inspect-skills

  # 2. 离线自检（不消耗 LLM Token，测试 Skill 解析、规则触发、脚本红线拦截、安全防越界与合法压缩）
  python main.py --selftest

  # 3. 运行 4 组完整演示（含 with_skill vs no_skill 对照、泛化触发、跨周审查、克制不加载）
  python main.py --demo

  # 4. 单题问答（默认启用 Skill Harness，加 --no-skill 看无 Skill 对照）
  python main.py "帮我做一次 week10 作业的提交前自检和代码复盘导读"
  python main.py "帮我做一次 week10 作业的提交前自检和代码复盘导读" --no-skill

  # 5. 交互式体验
  python main.py --interactive
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

WEEK_ROOT = Path(__file__).resolve().parent
if str(WEEK_ROOT) not in sys.path:
    sys.path.insert(0, str(WEEK_ROOT))

from common import llm_client  # noqa: E402
from common.trajectory import Trajectory  # noqa: E402
from harness.context import ContextManager  # noqa: E402
from harness.react import NoSkillProvider, SkillHarnessProvider, run_agent  # noqa: E402
from skills import registry as skill_registry  # noqa: E402
from tools import registry as tool_registry  # noqa: E402

DEMO_CASES = [
    {
        "id": "case1_review_week10_compare",
        "title": "核心对照（no_skill vs with_skill）：规则命中自动加载 Skill 审查 week10",
        "compare_no_skill": True,
        "question": "帮我做一次 week10 作业的提交前自检和代码复盘导读，判断能不能直接提交 PR。",
    },
    {
        "id": "case2_semantic_load_skill",
        "title": "泛化触发（不命中触发词）：模型读 Level 1 索引自主调用 load_skill 审查 week09",
        "compare_no_skill": False,
        "question": "我刚整理好 week09，准备 push 到 GitHub 给老师看，顺便想自己把核心实现再理一遍，帮我把把关。",
    },
    {
        "id": "case3_review_week03_classic",
        "title": "跨周泛化：使用同一 Skill 审查早期单脚本风格的 week03 作业",
        "compare_no_skill": False,
        "question": "帮我做一次 week03 的作业审查和代码导读，看看有没有仓库规范风险。",
    },
    {
        "id": "case4_irrelevant_question",
        "title": "克制不加载（无关概念题）：仅付 Level 1 索引开销，不展开 Skill 正文",
        "compare_no_skill": False,
        "question": "用三句话简明解释一下，为什么 Agent 的 Skill 要采用“索引常驻、正文按需、引用延后”的三层渐进式披露？",
    },
]


def print_skill_report() -> None:
    report = skill_registry.token_report()
    print("=== Week11 Skill 三层渐进式披露 Token 账单（估算）===")
    print(f"Level 1 常驻索引总开销：{report['index_tokens']} tokens")
    print(f"Level 2 正文按需总开销：{report['body_tokens']} tokens")
    print(f"Level 3 引用按需总开销：{report['references_tokens']} tokens")
    print(
        f"全量硬塞总开销：{report['full_tokens']} tokens "
        f"（无关任务时渐进式披露可节省约 {report['idle_saving_pct']}% 的技能上下文开销）"
    )
    print("\n已注册技能详情：")
    for s in report["skills"]:
        refs = ", ".join(f"{k}({v}tok)" for k, v in s["references_tokens"].items()) or "无"
        scripts = ", ".join(s["scripts"]) or "无"
        print(f"  - {s['name']} (v{s['version']})")
        print(f"      触发词：{', '.join(s['triggers'])}")
        print(f"      正文：{s['body_tokens']} tokens | references：{refs} | scripts：{scripts}")
    print("\n--- 常驻索引预览（Level 1）---")
    print(skill_registry.index_block())


def print_trajectory(traj: Trajectory) -> None:
    print(f"\n[{traj.mode}] 问题：{traj.question}")
    print("-" * 76)
    if traj.skill_events:
        print("技能披露轨迹：")
        for ev in traj.skill_events:
            print(f"  * {ev}")
    if traj.context_rounds:
        first = traj.context_rounds[0]
        last = traj.context_rounds[-1]
        print(
            f"上下文账本（首轮→末轮，估算 token）："
            f"system={first['system_tokens']}, tools={first['tools_tokens']}, "
            f"skill_idx={first['skill_index_tokens']}, skill_body={first['skill_body_tokens']}, "
            f"history={first['history_tokens']}→{last['history_tokens']}, "
            f"total={first['total_tokens']}→{last['total_tokens']} ({last['utilization_pct']}%)"
        )
    print("-" * 76)
    if not traj.steps:
        print("（未调用任何工具，模型直接作答）")
    for s in traj.steps:
        status = "OK" if s.ok else f"FAIL({s.error_type})"
        args_str = json.dumps(s.args, ensure_ascii=False)
        print(f"Step {s.step} | {s.tool}({args_str}) -> {status} [{s.latency_ms} ms]")
        obs_lines = s.observation.splitlines()
        for line in obs_lines[:8]:
            print(f"    | {line}")
        if len(obs_lines) > 8:
            print(f"    | ……（共 {len(obs_lines)} 行，完整观察已写入轨迹 JSON）")
    print("-" * 76)
    print(f"最终回答：\n{traj.final_answer}")
    print(
        f"\n统计：步数={traj.step_count}，失败={traj.error_count}，"
        f"总耗时={traj.total_ms} ms，API Tokens={traj.total_tokens}"
    )


def run_selftest() -> int:
    """离线自检（不消耗 LLM Token）：验证三层 Skill 注册表、脚本违规拦截、安全防越界与合法压缩。"""
    print("=== Week11 Skill 与 Harness 离线自检 ===")
    passed = 0
    total = 0

    def check(label: str, ok: bool, detail: str) -> None:
        nonlocal passed, total
        total += 1
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {label:<22} | {detail}")

    # 1. Skill 扫描与三层结构
    skills = skill_registry.list_skills()
    names = [s["name"] for s in skills]
    check("Skill扫描发现", "homework_reviewer" in names, f"已发现：{names}")

    rep = skill_registry.token_report()
    check(
        "渐进式披露省Token",
        rep["index_tokens"] < rep["body_tokens"] and rep["idle_saving_pct"] > 80,
        f"L1={rep['index_tokens']}tok, L2={rep['body_tokens']}tok, L3={rep['references_tokens']}tok, 省{rep['idle_saving_pct']}%",
    )

    # 2. 规则匹配命中与不命中
    hit_yes = skill_registry.match("帮我做一次 week10 作业的提交前自检")
    check("规则触发-应命中", bool(hit_yes and hit_yes[0]["name"] == "homework_reviewer"), str(hit_yes))

    hit_no = skill_registry.match("我刚整理好 week09，准备 push 给老师看，帮我把把关")
    check("规则触发-泛化留给模型", len(hit_no) == 0, "未命中关键词，将走 Level 1 索引 + load_skill 兜底")

    # 3. 工具层三层读取与安全拦截
    r_l2 = tool_registry.dispatch("load_skill", {"skill_name": "homework_reviewer"})
    check("L2工具-load_skill", r_l2["ok"] and "固定四步流程" in r_l2["content"], r_l2["content"].splitlines()[0])

    r_l3_ref = tool_registry.dispatch(
        "read_skill_reference",
        {"skill_name": "homework_reviewer", "filename": "repo_rules.md"},
    )
    check("L3工具-read_reference", r_l3_ref["ok"] and "阻断（BLOCK）" in r_l3_ref["content"], r_l3_ref["content"].splitlines()[0])

    r_l3_trav = tool_registry.dispatch(
        "read_skill_reference",
        {"skill_name": "homework_reviewer", "filename": "../SKILL.md"},
    )
    check("安全拦截-引用路径穿越", not r_l3_trav["ok"], r_l3_trav["content"])

    r_l3_script = tool_registry.dispatch(
        "run_skill_script",
        {"skill_name": "homework_reviewer", "script_name": "audit_homework.py", "args": ["week10"]},
    )
    check("L3工具-审计week10", r_l3_script["ok"] and "初判结论：通过" in r_l3_script["content"], r_l3_script["content"].splitlines()[1])

    r_env_block = tool_registry.dispatch("read_homework_file", {"week": "week09", "rel_path": ".env"})
    check("安全拦截-禁止读.env", not r_env_block["ok"], r_env_block["content"])

    # 4. 在临时目录构造违规样例，验证 audit_homework.py 能真正拦截密钥与空格命名
    ok_sc, script_path = skill_registry.resolve_script("homework_reviewer", "audit_homework.py")
    assert ok_sc and isinstance(script_path, Path)
    with tempfile.TemporaryDirectory() as tmp:
        bad_dir = Path(tmp) / "week99"
        bad_dir.mkdir()
        fake_key = "sk-" + "0123456789abcdef" * 2
        (bad_dir / "bad file name.py").write_text(
            f"API_KEY = '{fake_key}'\n",
            encoding="utf-8",
        )
        (bad_dir / ".env").write_text("LLM_API_KEY=secret\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script_path), "--target-dir", str(bad_dir), "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        audit_res = json.loads(proc.stdout)
        detected = (
            audit_res["verdict"] == "阻断"
            and len(audit_res["naming_issues"]) >= 1
            and len(audit_res["secret_hits"]) >= 1
            and any(".env" in b for b in audit_res["blockers"])
        )
        check(
            "审计脚本-违规红线阻断",
            detected,
            f"verdict={audit_res['verdict']}, blockers={len(audit_res['blockers'])}",
        )

    # 5. 验证 ContextManager 超预算压缩保持消息原子块合法（不拆散 assistant+tool）
    cm = ContextManager(budget=400, compact_ratio=0.8)
    fake_hist = [
        {"role": "user", "content": "请检查 week10"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t1", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "很长的旧观察 " * 80},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "t2", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "最新观察"},
    ]
    msgs, ledger = cm.build(
        round_no=3, system_base="sys", tools=[], skill_index="idx", skill_body="", history=fake_hist
    )
    roles = [m["role"] for m in msgs]
    valid_seq = ledger.compacted and roles == ["system", "user", "assistant", "tool"] and msgs[-1]["tool_call_id"] == "c2"
    check("上下文压缩-消息序列合法", valid_seq, f"roles={roles}, actions={ledger.actions}")

    print(f"\n自检结果：{passed}/{total} 项通过")
    return 0 if passed == total else 1


def run_demo(max_steps: int, output_path: Path) -> int:
    model_name = llm_client.get_model()
    print(f"=== Week11 Skill + Harness 实测演示（模型：{model_name}）===")
    print_skill_report()

    with_skill = SkillHarnessProvider()
    no_skill = NoSkillProvider()
    records = []

    for case in DEMO_CASES:
        print(f"\n{'=' * 76}")
        print(f"用例 [{case['id']}]：{case['title']}")
        print(f"{'=' * 76}")

        item: dict = {
            "id": case["id"],
            "title": case["title"],
            "model": model_name,
            "question": case["question"],
        }

        if case.get("compare_no_skill"):
            base_traj = run_agent(case["question"], no_skill, max_steps=max_steps)
            print_trajectory(base_traj)
            item["no_skill"] = base_traj.to_dict()

        sk_traj = run_agent(case["question"], with_skill, max_steps=max_steps)
        print_trajectory(sk_traj)
        item["with_skill"] = sk_traj.to_dict()
        records.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n完整轨迹已保存到：{output_path}")
    return 0


def run_interactive(max_steps: int, use_skill: bool) -> int:
    provider = SkillHarnessProvider() if use_skill else NoSkillProvider()
    print(
        f"进入 Skill Harness 交互模式（mode={provider.name}, model={llm_client.get_model()}），"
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
    parser = argparse.ArgumentParser(description="Week11 作业：自制 Skill + 渐进式披露 Harness")
    parser.add_argument("question", nargs="?", help="单次提问内容")
    parser.add_argument("--inspect-skills", action="store_true", help="查看 Skill 三层 token 账单")
    parser.add_argument("--selftest", action="store_true", help="运行离线自检（不消耗 API Token）")
    parser.add_argument("--demo", action="store_true", help="运行 4 组实测演示并保存轨迹 JSON")
    parser.add_argument("--interactive", action="store_true", help="进入交互问答模式")
    parser.add_argument("--no-skill", action="store_true", help="关闭 Skill（对照组）")
    parser.add_argument("--max-steps", type=int, default=10, help="最大工具调用步数")
    parser.add_argument(
        "--output",
        default=str(WEEK_ROOT / "results" / "demo_trajectories.json"),
        help="--demo 模式下轨迹保存路径",
    )
    args = parser.parse_args()

    if args.inspect_skills:
        print_skill_report()
        return 0

    if args.selftest:
        return run_selftest()

    try:
        if args.demo:
            return run_demo(args.max_steps, Path(args.output))
        if args.interactive:
            return run_interactive(args.max_steps, use_skill=not args.no_skill)
        if args.question:
            provider = NoSkillProvider() if args.no_skill else SkillHarnessProvider()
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
