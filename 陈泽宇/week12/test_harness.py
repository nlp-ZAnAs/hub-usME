"""
单元测试套件：覆盖大输出落盘回取、二次落盘豁免、两阶段上下文压缩、工具参数修复钩子、
连续重复调用警告与熔断、超时隔离、预算封顶、空输入、环境变量模型客户端错误路径及源码证据表完整性。
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from corpus_tools import CorpusStore, safe_calculate
from evaluate import evaluate_loop_guardrails, load_cases, run_single_context_case
from harness import (
    ROOT,
    HarnessConfig,
    HarnessSession,
    TokenMeter,
    audit_answer,
)
from model_backends import EnvOpenAIBackend, LLMConfigError


class HarnessMechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = CorpusStore()
        cls.meter = TokenMeter()
        cls.cases = load_cases()

    def test_empty_input_and_invalid_strategy(self) -> None:
        with self.assertRaises(ValueError):
            HarnessConfig(strategy="unknown_mode")
        with HarnessSession(HarnessConfig(), store=self.store, meter=self.meter) as session:
            out = session.run_turn("  \t\n ", lambda *_a: {"type": "final", "content": "x"})
            self.assertEqual(out["status"], "invalid_input")
            self.assertEqual(out["error_type"], "empty_input")
            self.assertEqual(len(session.messages), 1)

    def test_spill_handle_recovery_and_read_spill_exemption(self) -> None:
        """超长输出落盘后可跨行检索回取，且 read_spill 自身结果不会再次落盘造成死循环。"""
        cfg = HarnessConfig(strategy="spill_prune_compact", max_inline_chars=600, preview_chars=300)
        with HarnessSession(cfg, store=self.store, meter=self.meter) as session:
            res = session.execute_tool(
                "dump_section", {"company": "太极股份", "year": "2024", "topic": "主要会计数据 现金流量", "max_blocks": 10}
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["spill_handle"], "sp_001")
            self.assertEqual(session.metrics["spills_written"], 1)

            rec = session.execute_tool("read_spill", {"handle": "sp_001", "query": "经营活动产生的现金流量净额", "limit": 40})
            self.assertTrue(rec["ok"])
            self.assertIsNone(rec["spill_handle"])
            self.assertEqual(session.metrics["spills_written"], 1)
            self.assertIn("-207,207,629.40", rec["content"])
            self.assertIn("第7页", rec["content"])

    def test_spill_security_blocks_traversal_and_foreign_handle(self) -> None:
        with HarnessSession(HarnessConfig(), store=self.store, meter=self.meter) as session:
            bad = session.execute_tool("read_spill", {"handle": "../README.md"})
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["error_type"], "permission_denied")

            missing = session.execute_tool("read_spill", {"handle": "sp_999"})
            self.assertFalse(missing["ok"])
            self.assertEqual(missing["error_type"], "handle_not_found")

    def test_stage1_pruning_skips_stage2_summary_when_sufficient(self) -> None:
        """当第一阶段免模型旧工具输出降级已把上下文压回触发线内时，应跳过第二阶段摘要调用。"""
        summarizer_called = False

        def _spy_summarizer(_msgs: list[dict], _handles: dict) -> str:
            nonlocal summarizer_called
            summarizer_called = True
            return "[Summary]"

        cfg = HarnessConfig(strategy="spill_prune_compact", window_budget=900)
        with HarnessSession(cfg, store=self.store, meter=self.meter, summarizer=_spy_summarizer) as session:
            for comp, yr in (("太极股份", "2024"), ("海康威视", "2024"), ("海康威视", "2023")):
                session.run_turn(
                    f"导出{comp}{yr}详表",
                    lambda _m, step, _s, c=comp, y=yr: (
                        {"type": "tool", "tool": "dump_section", "args": {"company": c, "year": y, "max_blocks": 8}}
                        if step == 1
                        else {"type": "final", "content": "已载入"}
                    ),
                )
            self.assertGreaterEqual(session.metrics["prune_triggers"], 1)
            self.assertGreaterEqual(session.metrics["prune_only_saves"], 1)
            self.assertEqual(session.metrics["summary_compactions"], 0)
            self.assertFalse(summarizer_called)

    def test_compaction_failure_preserves_original_error(self) -> None:
        def _boom(_msgs: list[dict], _handles: dict) -> str:
            raise ConnectionError("upstream compaction endpoint reset")

        cfg = HarnessConfig(strategy="middle_truncate", window_budget=600)
        with HarnessSession(cfg, store=self.store, meter=self.meter, summarizer=_boom) as session:
            session.run_turn(
                "第一轮长文本",
                lambda _m, step, _s: (
                    {"type": "tool", "tool": "dump_section", "args": {"company": "太极股份", "year": "2024", "max_blocks": 6}}
                    if step == 1
                    else {"type": "final", "content": "完成首轮"}
                ),
            )
            turn2 = session.run_turn("第二轮触发压缩异常恢复", lambda *_a: {"type": "final", "content": "回退后正常回答"})
            self.assertEqual(turn2["status"], "completed")
            self.assertEqual(session.metrics["compaction_errors"], 1)
            err_msg = turn2["step_events"][0]["compaction"].get("compaction_error", "")
            self.assertIn("ConnectionError: upstream compaction endpoint reset", err_msg)

    def test_input_repair_repeat_guard_timeout_and_budgets(self) -> None:
        report = evaluate_loop_guardrails(self.store, self.meter)
        self.assertEqual(report["passed_cases"], report["total_cases"])
        self.assertEqual(report["total_cases"], 12)

    def test_spill_prune_compact_outperforms_middle_truncate_on_case01(self) -> None:
        case = self.cases["context_cases"][0]
        r_trunc = run_single_context_case(
            case, strategy="middle_truncate", window_budget=1600, store=self.store, meter=self.meter
        )
        r_spill = run_single_context_case(
            case, strategy="spill_prune_compact", window_budget=1600, store=self.store, meter=self.meter
        )
        self.assertTrue(r_spill["audit"]["passed"])
        self.assertTrue(r_spill["handle_recovered"])
        self.assertLess(r_trunc["audit"]["fact_recall"], r_spill["audit"]["fact_recall"])

    def test_safe_calculator_and_answer_auditor(self) -> None:
        self.assertFalse(safe_calculate("open('README.md')")["ok"])
        self.assertEqual(safe_calculate("1 / 0")["error_type"], "exec_error")
        self.assertAlmostEqual(safe_calculate("(590390855.68 / 7836223365.82) * 100")["value"], 7.534125, places=4)

        bad_audit = audit_answer(
            "- 太极股份明年预计营业收入增长 30.00%。（无出处）",
            required_facts=["7.53%"],
            required_citations=["太极股份 2024 年报第21页"],
            known_evidence_texts=["研发投入占营业收入比例：7.53%"],
        )
        self.assertFalse(bad_audit["passed"])
        self.assertIn("30.00%", bad_audit["ungrounded_numbers"])
        self.assertTrue(bad_audit["missing_source_lines"])
        self.assertIn("明年", bad_audit["forward_hits"])

    def test_env_openai_backend_reads_only_env_and_validates(self) -> None:
        with patch.dict(os.environ, {"LLM_API_KEY": "", "DEEPSEEK_API_KEY": ""}, clear=False):
            os.environ.pop("LLM_API_KEY", None)
            os.environ.pop("DEEPSEEK_API_KEY", None)
            with self.assertRaises(LLMConfigError):
                EnvOpenAIBackend()
        with patch.dict(os.environ, {"LLM_API_KEY": "dummy-test", "LLM_EXTRA_HEADERS": "{bad-json"}, clear=False):
            with self.assertRaises(LLMConfigError):
                EnvOpenAIBackend()

    def test_source_evidence_integrity(self) -> None:
        evidence_path = ROOT / "results" / "source_evidence.json"
        self.assertTrue(evidence_path.is_file())
        data = json.loads(evidence_path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["repositories"]), 5)
        expected_shorts = {"dbcbf8d", "14e8e9b", "0fc835b", "22bf939", "9e7a095"}
        self.assertEqual({r["short_sha"] for r in data["repositories"]}, expected_shorts)
        for repo in data["repositories"]:
            self.assertEqual(len(repo["full_sha"]), 40)
            self.assertTrue(repo["full_sha"].startswith(repo["short_sha"]))

        self.assertEqual(len(data["dimension_order"]), 11)
        covered_dims = {e["dimension"] for e in data["entries"]}
        self.assertEqual(covered_dims, set(data["dimension_order"]))
        for entry in data["entries"]:
            self.assertTrue(entry["permalink"].startswith("https://github.com/"))
            self.assertIn(entry["full_sha"], entry["permalink"])
            self.assertLessEqual(entry["line_start"], entry["line_end"])
        self.assertGreaterEqual(len(data["unverified"]), 1)


if __name__ == "__main__":
    unittest.main()
