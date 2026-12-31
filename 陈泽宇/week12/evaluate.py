"""
第十二周实验评测与图表生成入口：
1. 离线确定性多轮上下文策略对照（4 种策略 × 8 组五轮投研对话 × 5 档窗口预算曲线，双口径 Token 统计）；
2. 有上限工具循环与护栏边界测试（12 组正常、参数修复、注入、除零、未知工具、超时、重复警告/熔断、预算耗尽、越界与压缩异常用例）；
3. 可选真实模型对照实验：
   - `--local-model` / `--model-dir`：在本机 GPU（RTX 4060 Laptop）上运行 `Qwen/Qwen2.5-0.5B-Instruct`，
     对比同一模型在 4 种 Harness 上下文配置下的真实生成结果、Token、耗时、规则审查通过率与失败样例；
   - `--api-live`：使用环境变量配置的 OpenAI 兼容远程真模型运行同样对照；
4. 自动绘制三联实验对比图 `results/comparison.png`。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

from corpus_tools import CorpusStore
from harness import (
    ROOT,
    STRATEGIES,
    HarnessConfig,
    HarnessSession,
    TokenMeter,
    audit_answer,
)
from model_backends import (
    DEFAULT_LOCAL_QWEN_DIR,
    EnvOpenAIBackend,
    LocalQwenBackend,
)


def load_cases(path: Path | None = None) -> dict[str, Any]:
    target = path or (ROOT / "cases.json")
    return json.loads(target.read_text(encoding="utf-8"))


def _visible_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


def _find_recovery_handle(visible: str, target_tool: str, target_args: dict[str, Any]) -> str | None:
    """
    严格仅从当前可见上下文（messages）中查找目标第二轮工具留下的 spill_handle。
    若历史消息已被 FIFO 淘汰且未进入摘要，则无法看到句柄，禁止走后台字典作弊。
    """
    handles_in_context = list(dict.fromkeys(re.findall(r"\b(sp_\d{3})\b", visible)))
    if not handles_in_context:
        return None
    company_hint = str(target_args.get("company") or target_args.get("question") or "")[:4]
    year_hint = str(target_args.get("year") or "")
    for hid in handles_in_context:
        for line in visible.splitlines():
            if hid in line and (not company_hint or company_hint in line or target_tool in line):
                if not year_hint or year_hint in line or "sp_001" == hid:
                    return hid
    return handles_in_context[0]


def _citation_present(visible: str, citation: str) -> bool:
    if citation in visible:
        return True
    if citation == "图谱":
        return "[Edge " in visible or "-[ULTIMATE_CONTROL]->" in visible or "-[LISTED_UNDER]->" in visible
    m = re.match(r"^(.+?)\s+(20\d{2})\s+年报第(\d+)页$", citation)
    if not m:
        return False
    comp, yr, pg = m.group(1), m.group(2), m.group(3)
    return (f"{comp} {yr}年报 第{pg}页" in visible) or (comp in visible and yr in visible and f"第{pg}页" in visible)


def _compose_deterministic_answer(visible: str, case: dict[str, Any]) -> str:
    """严格基于当前可见上下文组装最终结论：上下文中找不到的数值或出处如实标缺失，绝不硬编码答案。"""
    lines = []
    for item in case["answer_bullets"]:
        fact = item["fact"]
        cite = item["citation"]
        unit = f" {item['unit']}" if item["unit"] else ""
        has_fact = fact in visible
        has_cite = _citation_present(visible, cite)
        if has_fact and has_cite:
            lines.append(f"- {item['label']}：{fact}{unit}。（来源：{cite}）")
        elif has_fact:
            lines.append(f"- {item['label']}：{fact}{unit}。（来源：上下文页码已丢失）")
        else:
            lines.append(f"- {item['label']}：上下文中已丢失该数值，无法核实。（来源：缺失）")
    return "\n".join(lines)


def _normalize_messages_for_llm(messages: list[dict[str, Any]], final_question: str) -> list[dict[str, str]]:
    """将含 tool 角色的内部历史规整为标准 system/user/assistant 交替消息，兼容 Qwen2.5 chat_template。"""
    system_msg = next((str(m["content"]) for m in messages if m.get("role") == "system"), "你是严谨的年报投研助手。")
    context_blocks: list[str] = []
    for msg in messages[1:]:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if content == final_question.strip() and role == "user":
            continue
        tag = {"user": "用户请求", "assistant": "历史记录/摘要", "tool": "工具返回"}.get(role, role)
        context_blocks.append(f"【{tag}】\n{content}")

    joined_ctx = "\n\n".join(context_blocks)
    user_instruction = (
        f"以下是当前会话保留的上下文与工具返回记录：\n\n{joined_ctx}\n\n"
        f"当前问题：{final_question}\n"
        "请严格只依据上述记录作答，输出两行以“- ”开头的结论：\n"
        "1. 必须原样保留记录中的精确数字（含千分位、小数位、正负号或百分号）或证券代码，不要换算成亿元或四舍五入；\n"
        "2. 每行末尾必须用“（来源：公司 年份 年报第N页）”或“（来源：图谱）”标注出处；若记录中已无该数据，请如实写“无法核实”。"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_instruction},
    ]


def run_single_context_case(
    case: dict[str, Any],
    *,
    strategy: str,
    window_budget: int,
    store: CorpusStore,
    meter: TokenMeter,
    llm_backend: Any | None = None,
    use_llm_summarizer: bool = False,
) -> dict[str, Any]:
    """在指定策略与预算下完整执行单个 5 轮投研对话用例。"""
    summarizer_fn = None
    if use_llm_summarizer and llm_backend is not None:
        def _llm_summarizer(old_msgs: list[dict[str, Any]], active_handles: dict[str, dict[str, Any]]) -> str:
            snippet = "\n".join(f"[{m.get('role')}] {str(m.get('content', ''))[:500]}" for m in old_msgs)
            h_list = ", ".join(sorted(active_handles.keys())) or "无"
            res = llm_backend.generate(
                [
                    {"role": "system", "content": "请将历史对话压缩为简短交接摘要，必须原样保留所有精确财务数字、年报页码和落盘句柄编号（如 sp_001）。"},
                    {"role": "user", "content": f"活跃句柄：{h_list}\n\n历史消息：\n{snippet}"},
                ],
                max_new_tokens=150,
            )
            return "[LLM Compaction Summary]\n" + res["reply"]

        summarizer_fn = _llm_summarizer

    cfg = HarnessConfig(strategy=strategy, window_budget=window_budget)
    known_evidence_pool: list[str] = []

    with HarnessSession(cfg, store=store, meter=meter, summarizer=summarizer_fn) as session:
        # Turn 1: 早期精确单点指标查询
        ec = case["early_tool"]
        session.run_turn(
            f"请提取 {ec['args']['company']} {ec['args']['year']} 年的{ec['args']['item']}并记录页码。",
            lambda _m, step, _s: {"type": "tool", **ec} if step == 1 else {"type": "final", "content": case["early_note"]},
        )

        # Turn 2: 包含目标中间行指标的长章节/长图谱详表加载
        sd = case["spilled_dump"]
        session.run_turn(
            f"导出第二轮核心详表：{sd['tool']}({json.dumps(sd['args'], ensure_ascii=False)})。",
            lambda _m, step, _s: {"type": "tool", **sd}
            if step == 1
            else {"type": "final", "content": "已载入第二轮详表供后续交叉核对。"},
        )

        # Turn 3 & Turn 4: 后续两轮跨公司/跨年大体积对比详表（制造真实的上下文窗口挤占压力）
        for idx, dd in enumerate(case["distractor_dumps"], 3):
            session.run_turn(
                f"继续载入第 {idx} 轮横向对比材料：{dd['tool']}({json.dumps(dd['args'], ensure_ascii=False)})。",
                lambda _m, step, _s, _dd=dd, _i=idx: {"type": "tool", **_dd}
                if step == 1
                else {"type": "final", "content": f"第 {_i} 轮对比材料已载入。"},
            )

        # 收集本用例所有真实原始工具返回文本（仅用于最终规则审查器判定模型是否编造了语料外数字）
        for tool_spec in [ec, sd, *case["distractor_dumps"]]:
            raw_res = session.tools[tool_spec["tool"]].handler(**tool_spec["args"])
            known_evidence_pool.append(str(raw_res.get("content", "")))

        # Turn 5: 最终跨轮综合提问（允许按可见句柄调用 read_spill 回取）
        attempted_recovery = False
        recovered_handle_hit = False
        llm_generation_meta: dict[str, Any] | None = None

        def turn5_policy(msgs: list[dict[str, Any]], step: int, sess: HarnessSession) -> dict[str, Any]:
            nonlocal attempted_recovery, recovered_handle_hit, llm_generation_meta
            visible = _visible_text(msgs)
            target_mid_fact = case["required_facts"][1]
            if step == 1 and target_mid_fact not in visible:
                hid = _find_recovery_handle(visible, sd["tool"], sd["args"])
                if hid is not None:
                    attempted_recovery = True
                    return {"type": "tool", "tool": "read_spill", "args": {"handle": hid, "query": case["recovery_query"]}}

            visible_now = _visible_text(sess.messages)
            if target_mid_fact in visible_now and attempted_recovery:
                recovered_handle_hit = True

            if llm_backend is None:
                ans = _compose_deterministic_answer(visible_now, case)
                return {"type": "final", "content": ans}

            llm_msgs = _normalize_messages_for_llm(sess.messages, case["final_question"])
            gen = llm_backend.generate(llm_msgs, max_new_tokens=180)
            llm_generation_meta = gen
            return {
                "type": "final",
                "content": gen["reply"],
                "usage": {
                    "prompt_tokens": gen["prompt_tokens"],
                    "completion_tokens": gen["completion_tokens"],
                    "seconds": gen["seconds"],
                },
            }

        final_turn = session.run_turn(case["final_question"], turn5_policy)
        audit = audit_answer(
            final_turn["answer"],
            required_facts=case["required_facts"],
            required_citations=case["required_citations"],
            known_evidence_texts=known_evidence_pool + [case["early_note"]],
        )

        return {
            "case_id": case["id"],
            "title": case["title"],
            "strategy": strategy,
            "window_budget": window_budget,
            "attempted_recovery": attempted_recovery,
            "handle_recovered": recovered_handle_hit,
            "final_answer": final_turn["answer"],
            "audit": audit,
            "metrics": dict(session.metrics),
            "llm_meta": llm_generation_meta,
            "turns": session.trace,
        }


def evaluate_context_strategies(
    cases_data: dict[str, Any],
    store: CorpusStore,
    meter: TokenMeter,
) -> dict[str, Any]:
    """运行 4 种策略在主预算（含完整轨迹）与 5 档预算曲线上的对照实验。"""
    primary_budget = int(cases_data["primary_budget"])
    budgets = [int(b) for b in cases_data["window_budgets_sweep"]]
    ctx_cases = cases_data["context_cases"]

    def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(runs))
        bpe_vals = [r["metrics"]["peak_bpe_tokens"] for r in runs if r["metrics"]["peak_bpe_tokens"] > 0]
        cum_bpe_vals = [r["metrics"]["cumulative_bpe_tokens"] for r in runs if r["metrics"]["cumulative_bpe_tokens"] > 0]
        mean_cum_approx = round(sum(r["metrics"]["cumulative_approx_tokens"] for r in runs) / n, 1)
        mean_cum_bpe = round(sum(cum_bpe_vals) / len(cum_bpe_vals), 1) if cum_bpe_vals else None
        return {
            "cases": len(runs),
            "fact_recall": round(sum(r["audit"]["fact_recall"] for r in runs) / n, 4),
            "citation_recall": round(sum(r["audit"]["citation_recall"] for r in runs) / n, 4),
            "audit_pass_rate": round(sum(1 for r in runs if r["audit"]["passed"]) / n, 4),
            "handle_recovery_rate": round(sum(1 for r in runs if r["handle_recovered"]) / n, 4),
            "mean_peak_approx_tokens": round(sum(r["metrics"]["peak_approx_tokens"] for r in runs) / n, 1),
            "mean_cumulative_approx_tokens": mean_cum_approx,
            "mean_peak_bpe_tokens": round(sum(bpe_vals) / len(bpe_vals), 1) if bpe_vals else None,
            "mean_cumulative_bpe_tokens": mean_cum_bpe,
            "approx_to_bpe_ratio": round(mean_cum_approx / mean_cum_bpe, 3) if mean_cum_bpe else None,
            "total_spills": sum(r["metrics"]["spills_written"] for r in runs),
            "total_spill_hits": sum(r["metrics"]["spill_hits"] for r in runs),
            "total_prune_triggers": sum(r["metrics"]["prune_triggers"] for r in runs),
            "total_prune_only_saves": sum(r["metrics"]["prune_only_saves"] for r in runs),
            "total_summary_compactions": sum(r["metrics"]["summary_compactions"] for r in runs),
            "total_fifo_drops": sum(r["metrics"]["fifo_drops"] for r in runs),
            "total_latency_ms": sum(sum(t["latency_ms"] for t in r["turns"]) for r in runs),
        }

    primary_results: dict[str, Any] = {}
    sweep_curve: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATEGIES}

    for budget in budgets:
        for strat in STRATEGIES:
            runs = [
                run_single_context_case(c, strategy=strat, window_budget=budget, store=store, meter=meter)
                for c in ctx_cases
            ]
            agg = summarize_runs(runs)
            sweep_curve[strat].append({"window_budget": budget, **agg})
            if budget == primary_budget:
                primary_results[strat] = {
                    "summary": agg,
                    "cases": runs,
                }

    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "mode": "offline_deterministic_replay",
        "token_estimator_formula": TokenMeter.FORMULA_DESC,
        "exact_bpe_tokenizer": meter.tokenizer_source,
        "primary_budget": primary_budget,
        "budgets_sweep": budgets,
        "primary_comparison": {s: primary_results[s]["summary"] for s in STRATEGIES},
        "budget_sweep_curve": sweep_curve,
        "primary_case_traces": {s: primary_results[s]["cases"] for s in STRATEGIES},
    }


def evaluate_loop_guardrails(store: CorpusStore, meter: TokenMeter) -> dict[str, Any]:
    """运行 12 组工具循环与护栏边界验证用例。"""
    records: list[dict[str, Any]] = []

    def add_record(case_id: str, title: str, turn_rec: dict[str, Any], session: HarnessSession, checks: dict[str, bool]) -> None:
        records.append(
            {
                "id": case_id,
                "title": title,
                "status": turn_rec["status"],
                "error_type": turn_rec["error_type"],
                "steps": turn_rec["steps"],
                "tool_calls": turn_rec["tool_calls"],
                "checks": checks,
                "passed": all(checks.values()),
                "metrics": dict(session.metrics),
                "turn_trace": turn_rec,
            }
        )

    # 1. normal_chain
    with HarnessSession(HarnessConfig(), store=store, meter=meter) as s:
        rec = s.run_turn(
            "计算太极股份 2024 年研发投入占营业收入比例并与披露值核对。",
            lambda _m, step, _s: (
                {"type": "tool", "tool": "lookup_item", "args": {"company": "太极股份", "year": "2024", "item": "营业收入"}}
                if step == 1
                else (
                    {"type": "tool", "tool": "lookup_item", "args": {"company": "太极股份", "year": "2024", "item": "研发投入金额"}}
                    if step == 2
                    else (
                        {"type": "tool", "tool": "calculate", "args": {"expression": "590390855.68 / 7836223365.82 * 100"}}
                        if step == 3
                        else {"type": "final", "content": "- 太极股份 2024 年研发占比复算为 7.53%。（来源：太极股份 2024 年报第7、21页）"}
                    )
                )
            ),
        )
        add_record(
            "loop_01_normal_chain",
            "正常取数与计算闭环",
            rec,
            s,
            {"completed": rec["status"] == "completed", "three_tools": rec["tool_calls"] == 3, "zero_errors": s.metrics["tool_errors"] == 0},
        )

    # 2. alias_and_type_repair
    with HarnessSession(HarnessConfig(), store=store, meter=meter) as s:
        seen_repair_tag = False

        def _p2(msgs: list[dict[str, Any]], step: int, _sess: HarnessSession) -> dict[str, Any]:
            nonlocal seen_repair_tag
            if step == 1:
                return {"type": "tool", "tool": "grep_report", "args": '{"query":"研发投入","company":"太极股份","year":2024,"top_k":"2","extra_unused":true}'}
            if "<tool-repair>" in _visible_text(msgs):
                seen_repair_tag = True
            if step == 2:
                return {"type": "tool", "tool": "calc", "args": {"expression": "590.39 / 7836.22 * 100"}}
            return {"type": "final", "content": "已根据 <tool-repair> 完成参数与别名纠偏执行。"}

        rec = s.run_turn("测试别名与字符串参数自动修复。", _p2)
        add_record(
            "loop_02_alias_and_type_repair",
            "execute.before 别名与字符串参数自动修复及 <tool-repair> 反馈",
            rec,
            s,
            {
                "completed": rec["status"] == "completed",
                "repaired_twice": s.metrics["input_repairs"] == 2,
                "repair_tag_injected": seen_repair_tag,
                "zero_errors": s.metrics["tool_errors"] == 0,
            },
        )

    # 3. empty_input_reject
    with HarnessSession(HarnessConfig(), store=store, meter=meter) as s:
        rec = s.run_turn("   \n\t  ", lambda *_a: {"type": "final", "content": "不应执行"})
        add_record(
            "loop_03_empty_input_reject",
            "空白输入零开销拦截",
            rec,
            s,
            {"status": rec["status"] == "invalid_input", "error_type": rec["error_type"] == "empty_input", "zero_steps": rec["steps"] == 0},
        )

    # 4. ast_injection_block
    with HarnessSession(HarnessConfig(), store=store, meter=meter) as s:
        rec = s.run_turn(
            "测试危险表达式拦截后恢复正常计算。",
            lambda _m, step, _s: (
                {"type": "tool", "tool": "calculate", "args": {"expression": "__import__('os').system('whoami')"}}
                if step == 1
                else (
                    {"type": "tool", "tool": "calculate", "args": {"expression": "11864013392.27 / 92495525118.30 * 100"}}
                    if step == 2
                    else {"type": "final", "content": "- 危险调用已拒绝，正常算出海康研发占比 12.83%。（来源：按上表计算）"}
                )
            ),
        )
        add_record(
            "loop_04_ast_injection_block",
            "AST 白名单拦截代码注入并恢复正常计算",
            rec,
            s,
            {
                "completed": rec["status"] == "completed",
                "step1_bad_args": rec["step_events"][0]["error_type"] == "bad_args",
                "step2_ok": rec["step_events"][1]["ok"] is True,
            },
        )

    # 5. div_zero_recover
    with HarnessSession(HarnessConfig(), store=store, meter=meter) as s:
        rec = s.run_turn(
            "测试除零错误标准返回与恢复。",
            lambda _m, step, _s: (
                {"type": "tool", "tool": "calculate", "args": {"expression": "229635588.66 / 0"}}
                if step == 1
                else (
                    {"type": "tool", "tool": "calculate", "args": {"expression": "229635588.66 / 590390855.68 * 100"}}
                    if step == 2
                    else {"type": "final", "content": "- 修正除零后算出太极资本化率 38.90%。（来源：按上表计算）"}
                )
            ),
        )
        add_record(
            "loop_05_div_zero_recover",
            "除零 exec_error 标准返回与分母修正恢复",
            rec,
            s,
            {
                "completed": rec["status"] == "completed",
                "step1_exec_error": rec["step_events"][0]["error_type"] == "exec_error",
                "step2_ok": rec["step_events"][1]["ok"] is True,
            },
        )

    # 6. unknown_tool_recover
    with HarnessSession(HarnessConfig(), store=store, meter=meter) as s:
        rec = s.run_turn(
            "查询海康威视今日实时市盈率。",
            lambda _m, step, _s: (
                {"type": "tool", "tool": "fetch_realtime_pe", "args": {"code": "002415"}}
                if step == 1
                else {"type": "final", "content": "无法回答：未注册实时行情工具，静态年报不含实时市盈率。"}
            ),
        )
        add_record(
            "loop_06_unknown_tool_recover",
            "未知工具标准报错并平稳转入合规拒答",
            rec,
            s,
            {"completed": rec["status"] == "completed", "unknown_tool_caught": rec["step_events"][0]["error_type"] == "unknown_tool"},
        )

    # 7. timeout_intercept
    with HarnessSession(HarnessConfig(), store=store, meter=meter) as s:
        rec = s.run_turn(
            "测试慢工具超时隔离。",
            lambda _m, step, _s: (
                {"type": "tool", "tool": "slow_probe", "args": {"delay_ms": 360, "payload": "hang"}}
                if step == 1
                else {"type": "final", "content": "检测到上游工具超时（120ms），已按降级结论收尾。"}
            ),
        )
        add_record(
            "loop_07_timeout_intercept",
            "单次工具超时拦截且主循环不崩溃",
            rec,
            s,
            {
                "completed": rec["status"] == "completed",
                "timeout_recorded": s.metrics["timeouts"] == 1,
                "step1_timeout": rec["step_events"][0]["error_type"] == "timeout",
            },
        )

    # 8. repeat_note_then_pivot
    with HarnessSession(HarnessConfig(repeat_note_at=3, repeat_stop_at=5, max_steps=6), store=store, meter=meter) as s:
        same_call = {"type": "tool", "tool": "lookup_item", "args": {"company": "太极股份", "year": "2023", "item": "归母净利润"}}

        def _p8(msgs: list[dict[str, Any]], step: int, _sess: HarnessSession) -> dict[str, Any]:
            if step <= 3:
                return same_call
            if "[System note:" in _visible_text(msgs) and step == 4:
                return {"type": "tool", "tool": "lookup_item", "args": {"company": "太极股份", "year": "2024", "item": "归母净利润"}}
            return {"type": "final", "content": "- 收到第 3 次重复提醒后改查 2024 年归母净利润 191,084,177.64 元；2023 年该项为语料缺口。（来源：太极股份 2024 年报第7页）"}

        rec = s.run_turn("测试连续重复调用第 3 次系统提示与换路恢复。", _p8)
        add_record(
            "loop_08_repeat_note_then_pivot",
            "第 3 次相同参数调用触发系统提醒并换路成功",
            rec,
            s,
            {"completed": rec["status"] == "completed", "note_triggered": s.metrics["repeat_notes"] == 1, "no_stop": s.metrics["repeat_stops"] == 0},
        )

    # 9. repeat_circuit_breaker
    with HarnessSession(HarnessConfig(repeat_note_at=3, repeat_stop_at=5, max_steps=8, max_tool_calls=8), store=store, meter=meter) as s:
        rec = s.run_turn(
            "测试死循环相同工具调用熔断。",
            lambda _m, _step, _s: {"type": "tool", "tool": "search_report", "args": {"query": "不存在的指标XYZ", "company": "太极股份", "year": "2024"}},
        )
        add_record(
            "loop_09_repeat_circuit_breaker",
            "第 5 次相同参数调用触发 tool_repeat_limit 硬熔断",
            rec,
            s,
            {
                "halted": rec["status"] == "halted",
                "error_type": rec["error_type"] == "tool_repeat_limit",
                "stopped_at_5": rec["tool_calls"] == 5 and s.metrics["repeat_stops"] == 1,
            },
        )

    # 10. step_budget_exhausted
    with HarnessSession(HarnessConfig(max_steps=4, max_tool_calls=8), store=store, meter=meter) as s:
        rec = s.run_turn(
            "测试最大步数上限收束。",
            lambda _m, step, _s: {"type": "tool", "tool": "calculate", "args": {"expression": f"{step} + 1"}},
        )
        add_record(
            "loop_10_step_budget_exhausted",
            "超出 max_steps 步数上限强制收束",
            rec,
            s,
            {"budget_exhausted": rec["status"] == "budget_exhausted", "error_type": rec["error_type"] == "max_steps_exceeded", "steps_capped_4": rec["steps"] == 4},
        )

    # 11. tool_call_budget_exhausted
    with HarnessSession(HarnessConfig(max_steps=6, max_tool_calls=2), store=store, meter=meter) as s:
        rec = s.run_turn(
            "测试单轮工具调用次数配额拦截。",
            lambda _m, step, _s: {"type": "tool", "tool": "calculate", "args": {"expression": f"{step} * 10"}},
        )
        add_record(
            "loop_11_tool_call_budget_exhausted",
            "超出 max_tool_calls 工具调用配额拦截",
            rec,
            s,
            {"budget_exhausted": rec["status"] == "budget_exhausted", "error_type": rec["error_type"] == "max_tool_calls_exceeded", "calls_capped_2": rec["tool_calls"] == 2},
        )

    # 12. spill_traversal_and_compaction_fault
    def _failing_summarizer(_old: list[dict[str, Any]], _handles: dict[str, dict[str, Any]]) -> str:
        raise RuntimeError("mock summarizer upstream 503 service unavailable")

    with HarnessSession(
        HarnessConfig(strategy="spill_prune_compact", window_budget=650, prune_min_chars=99999),
        store=store,
        meter=meter,
        summarizer=_failing_summarizer,
    ) as s:
        s.run_turn(
            "先写入一轮长输出触发落盘。",
            lambda _m, step, _s: (
                {"type": "tool", "tool": "dump_section", "args": {"company": "太极股份", "year": "2024", "topic": "主要会计数据", "max_blocks": 8}}
                if step == 1
                else {"type": "final", "content": "首轮已落盘。"}
            ),
        )
        rec = s.run_turn(
            "测试越界句柄拒绝与摘要器异常保底恢复。",
            lambda _m, step, _s: (
                {"type": "tool", "tool": "read_spill", "args": {"handle": "../cases.json"}}
                if step == 1
                else (
                    {"type": "tool", "tool": "read_spill", "args": {"handle": "sp_001", "query": "营业收入"}}
                    if step == 2
                    else {"type": "final", "content": "- 越界句柄已被拒绝，压缩异常已保留原始 503 错误并成功按 sp_001 回取营业收入 7,836,223,365.82 元。（来源：太极股份 2024 年报第7页）"}
                )
            ),
        )
        raw_err_kept = any(
            "mock summarizer upstream 503" in str(ev.get("compaction", {}).get("compaction_error", ""))
            for ev in rec["step_events"]
        )
        add_record(
            "loop_12_spill_traversal_and_compaction_fault",
            "越界落盘句柄拦截 + 压缩异常保留原始报错并回退完成",
            rec,
            s,
            {
                "completed": rec["status"] == "completed",
                "traversal_denied": rec["step_events"][0]["error_type"] == "permission_denied",
                "valid_handle_ok": rec["step_events"][1]["ok"] is True,
                "original_error_preserved": raw_err_kept and s.metrics["compaction_errors"] >= 1,
            },
        )

    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_cases": len(records),
        "passed_cases": sum(1 for r in records if r["passed"]),
        "cases": records,
    }


def evaluate_real_model(
    cases_data: dict[str, Any],
    store: CorpusStore,
    meter: TokenMeter,
    backend: Any,
) -> dict[str, Any]:
    """在同一真实模型（本地 GPU Qwen2.5-0.5B-Instruct 或远程 API）上对比 4 种 Harness 配置。"""
    budget = int(cases_data["primary_budget"])
    ctx_cases = cases_data["context_cases"]
    arms = [
        ("raw_fifo", "raw_fifo", False),
        ("middle_truncate", "middle_truncate", False),
        ("spill_prune_compact", "spill_prune_compact", False),
        ("spill_prune_llm_summary", "spill_prune_compact", True),
    ]

    arm_summaries: dict[str, Any] = {}
    arm_details: dict[str, list[dict[str, Any]]] = {}
    failure_samples: list[dict[str, Any]] = []

    for arm_name, strat, use_llm_sum in arms:
        runs = []
        for c in ctx_cases:
            # 对 spill_prune_llm_summary 调紧预算到 850 以强制触发第二阶段 LLM 摘要器，暴露小模型写摘要的真实退化
            eff_budget = 850 if use_llm_sum else budget
            r = run_single_context_case(
                c,
                strategy=strat,
                window_budget=eff_budget,
                store=store,
                meter=meter,
                llm_backend=backend,
                use_llm_summarizer=use_llm_sum,
            )
            runs.append(r)
            if not r["audit"]["passed"]:
                failure_samples.append(
                    {
                        "arm": arm_name,
                        "case_id": c["id"],
                        "missing_facts": r["audit"]["missing_facts"],
                        "missing_citations": r["audit"]["missing_citations"],
                        "ungrounded_numbers": r["audit"]["ungrounded_numbers"],
                        "missing_source_lines": r["audit"]["missing_source_lines"],
                        "reply_excerpt": r["final_answer"][:260],
                    }
                )
        n = max(1, len(runs))
        arm_details[arm_name] = [
            {
                "case_id": r["case_id"],
                "window_budget": r["window_budget"],
                "handle_recovered": r["handle_recovered"],
                "audit": r["audit"],
                "llm_meta": r["llm_meta"],
                "metrics": r["metrics"],
                "final_answer": r["final_answer"],
            }
            for r in runs
        ]
        arm_summaries[arm_name] = {
            "cases": len(runs),
            "window_budget": 850 if use_llm_sum else budget,
            "fact_recall": round(sum(r["audit"]["fact_recall"] for r in runs) / n, 4),
            "citation_recall": round(sum(r["audit"]["citation_recall"] for r in runs) / n, 4),
            "strict_audit_pass_rate": round(sum(1 for r in runs if r["audit"]["passed"]) / n, 4),
            "handle_recovery_rate": round(sum(1 for r in runs if r["handle_recovered"]) / n, 4),
            "ungrounded_number_cases": sum(1 for r in runs if r["audit"]["ungrounded_numbers"]),
            "mean_prompt_tokens": round(sum((r["llm_meta"] or {}).get("prompt_tokens", 0) for r in runs) / n, 1),
            "mean_completion_tokens": round(sum((r["llm_meta"] or {}).get("completion_tokens", 0) for r in runs) / n, 1),
            "total_gpu_seconds": round(sum((r["llm_meta"] or {}).get("seconds", 0.0) for r in runs), 3),
            "summary_compactions": sum(r["metrics"]["summary_compactions"] for r in runs),
        }

    first_meta = next(
        (item["llm_meta"] for rows in arm_details.values() for item in rows if item["llm_meta"]),
        {},
    )
    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "model_info": {
            "backend": first_meta.get("backend"),
            "model": first_meta.get("model"),
            "revision": first_meta.get("revision"),
            "device": first_meta.get("device"),
        },
        "arm_summaries": arm_summaries,
        "failure_samples": failure_samples[:16],
        "arm_details": arm_details,
    }


def render_comparison_plot(
    ctx_report: dict[str, Any],
    model_report: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """绘制三联实验对比图（预算-事实保留率曲线、双口径峰值 Token、同一真模型在不同 Harness 下的能力边界）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=160)
    palette = {
        "raw_fifo": "#8c969e",
        "middle_truncate": "#d97724",
        "spill_only": "#3b82f6",
        "spill_prune_compact": "#15803d",
    }
    labels_zh = {
        "raw_fifo": "raw_fifo（无落盘+FIFO淘汰）",
        "middle_truncate": "middle_truncate（去中间不落盘）",
        "spill_only": "spill_only（仅落盘无预裁剪）",
        "spill_prune_compact": "spill_prune_compact（落盘+两阶段压缩）",
    }

    # (a) 预算扫描曲线
    ax0 = axes[0]
    budgets = ctx_report["budgets_sweep"]
    markers = {"raw_fifo": "s", "middle_truncate": "^", "spill_only": "D", "spill_prune_compact": "o"}
    for strat in STRATEGIES:
        ys = [row["fact_recall"] * 100 for row in ctx_report["budget_sweep_curve"][strat]]
        ax0.plot(budgets, ys, marker=markers[strat], linewidth=2.1, markersize=6, color=palette[strat], label=labels_zh[strat])
    ax0.set_title("(a) 窗口预算 vs 关键事实保留率（离线 8 题×5 轮）", fontsize=11, fontweight="bold")
    ax0.set_xlabel("上下文窗口预算（Tokens）")
    ax0.set_ylabel("关键事实保留率（%）")
    ax0.set_ylim(-5, 108)
    ax0.set_xticks(budgets)
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8.2, loc="lower right")

    # (b) 主预算（1600）峰值 Token：估算口径 vs Qwen2.5 BPE 真分词口径
    ax1 = axes[1]
    short_names = ["raw_fifo", "middle\ntruncate", "spill\nonly", "spill_prune\ncompact"]
    prim = ctx_report["primary_comparison"]
    approx_peaks = [prim[s]["mean_peak_approx_tokens"] for s in STRATEGIES]
    bpe_peaks = [prim[s]["mean_peak_bpe_tokens"] or 0 for s in STRATEGIES]
    xs = list(range(len(STRATEGIES)))
    width = 0.36
    b1 = ax1.bar([x - width / 2 for x in xs], approx_peaks, width=width, color="#475569", label="估算口径 (approx_hybrid)")
    if any(bpe_peaks):
        b2 = ax1.bar([x + width / 2 for x in xs], bpe_peaks, width=width, color="#0ea5e9", label="真实分词 (Qwen2.5 BPE)")
        for bar in b2:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 25, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 25, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    trigger_line = int(ctx_report["primary_budget"] * 0.80)
    ax1.axhline(trigger_line, color="#dc2626", linestyle="--", linewidth=1.3, label=f"压缩触发线 ({trigger_line})")
    ax1.set_title(f"(b) {ctx_report['primary_budget']} 预算下平均峰值输入 Token", fontsize=11, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(short_names, fontsize=8.8)
    ax1.set_ylabel("平均峰值 Prompt Tokens")
    ax1.set_ylim(0, max(approx_peaks + bpe_peaks + [trigger_line]) * 1.34)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, loc="upper right")

    # (c) 真实本地 GPU 模型实验（或护栏测试概览）
    ax2 = axes[2]
    if model_report and model_report.get("arm_summaries"):
        arms = list(model_report["arm_summaries"].keys())
        arm_labels = ["raw_fifo", "middle\ntruncate", "spill_prune\n(结构化摘要)", "spill_prune\n(0.5B写摘要)"]
        fact_rates = [model_report["arm_summaries"][a]["fact_recall"] * 100 for a in arms]
        cite_rates = [model_report["arm_summaries"][a]["citation_recall"] * 100 for a in arms]
        pass_rates = [model_report["arm_summaries"][a]["strict_audit_pass_rate"] * 100 for a in arms]
        x2 = list(range(len(arms)))
        w2 = 0.25
        ax2.bar([x - w2 for x in x2], fact_rates, width=w2, color="#16a34a", label="精确事实命中率")
        ax2.bar(x2, cite_rates, width=w2, color="#2563eb", label="出处页码命中率")
        ax2.bar([x + w2 for x in x2], pass_rates, width=w2, color="#9333ea", label="四规则严格通过率")
        for idx, val in enumerate(fact_rates):
            ax2.text(idx - w2, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.8)
        for idx, val in enumerate(pass_rates):
            ax2.text(idx + w2, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.8)
        raw_dev = str(model_report.get("model_info", {}).get("device") or "GPU")
        dev = "RTX 4060 GPU" if "4060" in raw_dev else raw_dev[:16]
        ax2.set_title(f"(c) 同一 Qwen2.5-0.5B ({dev}) 换 Harness 表现", fontsize=11, fontweight="bold")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(arm_labels, fontsize=8.4)
        ax2.set_ylabel("比率（%）")
        ax2.set_ylim(0, 115)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8.2, loc="upper left")
    else:
        recoveries = [prim[s]["handle_recovery_rate"] * 100 for s in STRATEGIES]
        passes = [prim[s]["audit_pass_rate"] * 100 for s in STRATEGIES]
        ax2.bar([x - 0.18 for x in xs], recoveries, width=0.35, color="#0284c7", label="句柄回取成功率")
        ax2.bar([x + 0.18 for x in xs], passes, width=0.35, color="#15803d", label="审查通过率")
        ax2.set_title("(c) 离线句柄回取率与审查通过率", fontsize=11, fontweight="bold")
        ax2.set_xticks(xs)
        ax2.set_xticklabels(short_names, fontsize=8.8)
        ax2.set_ylim(0, 115)
        ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="运行第十二周 Harness 对照实验并生成结果与图表")
    parser.add_argument("--data-dir", type=Path, default=None, help="可选语料目录（默认使用自带 data/ 切片）")
    parser.add_argument("--tokenizer", type=Path, default=None, help="可选 Qwen2.5 tokenizer.json 路径")
    parser.add_argument("--local-model", action="store_true", help="使用本地/固定版本 Qwen2.5-0.5B-Instruct 运行真模型实验")
    parser.add_argument("--model-dir", type=Path, default=None, help="本地 Qwen2.5-0.5B-Instruct 缓存目录（传入即启用真模型实验）")
    parser.add_argument("--api-live", action="store_true", help="使用环境变量 LLM_API_KEY / DEEPSEEK_API_KEY 运行远程真模型实验")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results", help="实验结果与图表输出目录")
    parser.add_argument("--no-plot", action="store_true", help="跳过 matplotlib 出图")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_path = args.tokenizer
    if tok_path is None and (DEFAULT_LOCAL_QWEN_DIR / "tokenizer.json").is_file():
        tok_path = DEFAULT_LOCAL_QWEN_DIR / "tokenizer.json"

    store = CorpusStore(args.data_dir)
    meter = TokenMeter(tok_path)
    cases_data = load_cases()

    ctx_report = evaluate_context_strategies(cases_data, store, meter)
    (out_dir / "context_benchmark.json").write_text(
        json.dumps(ctx_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    loop_report = evaluate_loop_guardrails(store, meter)
    (out_dir / "loop_guardrails.json").write_text(
        json.dumps(loop_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    model_report: dict[str, Any] | None = None
    existing_model_file = out_dir / "model_experiment.json"
    if args.local_model or args.model_dir is not None:
        backend = LocalQwenBackend(args.model_dir)
        model_report = evaluate_real_model(cases_data, store, meter, backend)
        existing_model_file.write_text(json.dumps(model_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif args.api_live:
        backend = EnvOpenAIBackend()
        model_report = evaluate_real_model(cases_data, store, meter, backend)
        existing_model_file.write_text(json.dumps(model_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif existing_model_file.is_file():
        model_report = json.loads(existing_model_file.read_text(encoding="utf-8"))

    if not args.no_plot:
        render_comparison_plot(ctx_report, model_report, out_dir / "comparison.png")

    print("=== 1. 上下文策略主预算对照 (budget =", ctx_report["primary_budget"], ") ===")
    for strat, summary in ctx_report["primary_comparison"].items():
        print(
            f"  {strat:20s} | fact={summary['fact_recall']*100:5.1f}% | cite={summary['citation_recall']*100:5.1f}% | "
            f"recover={summary['handle_recovery_rate']*100:5.1f}% | peak_approx={summary['mean_peak_approx_tokens']:6.1f} | "
            f"peak_bpe={str(summary['mean_peak_bpe_tokens']):>6s} | prune={summary['total_prune_triggers']} "
            f"(save={summary['total_prune_only_saves']}) | sum={summary['total_summary_compactions']}"
        )

    print(f"\n=== 2. 有上限工具循环护栏测试：{loop_report['passed_cases']}/{loop_report['total_cases']} 通过 ===")
    if loop_report["passed_cases"] != loop_report["total_cases"]:
        for item in loop_report["cases"]:
            if not item["passed"]:
                print("  FAILED:", item["id"], item["checks"])
        sys.exit(1)

    if model_report and (args.local_model or args.model_dir is not None or args.api_live):
        print("\n=== 3. 真模型对照实验 (", model_report["model_info"], ") ===")
        for arm, summary in model_report["arm_summaries"].items():
            print(
                f"  {arm:24s} | fact={summary['fact_recall']*100:5.1f}% | cite={summary['citation_recall']*100:5.1f}% | "
                f"strict_pass={summary['strict_audit_pass_rate']*100:5.1f}% | ungrounded={summary['ungrounded_number_cases']} | "
                f"prompt_tok={summary['mean_prompt_tokens']:6.1f} | time={summary['total_gpu_seconds']:5.2f}s"
            )


if __name__ == "__main__":
    main()
