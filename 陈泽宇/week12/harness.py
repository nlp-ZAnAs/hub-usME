"""
第十二周实验核心：带大输出落盘回取、两阶段上下文压缩与有上限护栏的轻量 Python Harness。

机制来源与源码对应（详见 SOURCE_EVIDENCE.md）：
1. 超长工具结果落盘留句柄（Spill-to-Disk）：参考 Hermes Agent `tools/results.py:57-70,221`（头 40% + 尾 60% 预览，
   读取工具豁免二次落盘）、OpenCode `tool-output.ts:13-16` 与 DeepSeek Harness `spill-policy/src/index.ts`。
2. 先免模型预裁剪、再按需摘要（Prune-before-Summary）：参考 DeepSeek Harness `compaction-tool-result-pruner`
   + `compaction-basic`（触发线 0.8W，剪完够用即跳过摘要调用）与 Hermes `context_compressor_tail.py`（旧工具输出降级为单行存根）。
3. 工具执行前参数/别名修复钩子（execute.before / execute.after）：参考 OpenCode `plugin/tool-input-repair.ts:25-95`。
4. 连续重复调用警告与熔断（RepeatGuard）：参考 OpenClaw `tool-repeat-guard.ts:6-127`。
5. 单次超时、步数/调用预算上限与压缩失败保留原始报错：参考课件第 7、38–39 页设计清单。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from corpus_tools import LINE_ITEMS, CorpusStore, ToolSpec, build_toolset, err, ok

ROOT = Path(__file__).resolve().parent
STRATEGIES = ("raw_fifo", "middle_truncate", "spill_only", "spill_prune_compact")

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_NUMBER_RE = re.compile(r"-?\d[\d,]*\.\d+%?")
_HANDLE_ID_RE = re.compile(r"^sp_\d{3}$")
FORWARD_WORDS = ("预计", "预测", "明年", "未来", "将会", "有望")


class TokenMeter:
    """
    双口径 Token 计量器：
    - 默认估算口径 `approx_hybrid`：单条消息固定开销 4 token；汉字按 0.65 token/字，非汉字按 UTF-8 字节 0.25 token/byte 向上取整。
      相比纯 `len(bytes)/4`（DSH / Codex 英文启发式），修正了中文双字词在 Qwen2.5 BPE 下的真实编码密度。
    - 可选精确口径 `qwen_bpe`：加载本地 `Qwen2.5-0.5B-Instruct/tokenizer.json` 同步计算真实 BPE token 数。
    """

    FORMULA_DESC = "per_message=4 + ceil(0.65 * CJK_chars + 0.25 * non_CJK_utf8_bytes), request_priming=+2"

    def __init__(self, tokenizer_path: Path | str | None = None) -> None:
        self._bpe = None
        self.tokenizer_source: str | None = None
        if tokenizer_path and Path(tokenizer_path).is_file():
            from tokenizers import Tokenizer

            self._bpe = Tokenizer.from_file(str(tokenizer_path))
            self.tokenizer_source = str(Path(tokenizer_path))

    @staticmethod
    def estimate_text(text: str) -> int:
        if not text:
            return 0
        cjk_count = len(_CJK_RE.findall(text))
        non_cjk = _CJK_RE.sub("", text)
        non_cjk_bytes = len(non_cjk.encode("utf-8"))
        return max(1, math.ceil(0.65 * cjk_count + 0.25 * non_cjk_bytes))

    def estimate_messages(self, messages: list[dict[str, Any]]) -> int:
        total = 2
        for msg in messages:
            total += 4 + self.estimate_text(str(msg.get("role", ""))) + self.estimate_text(str(msg.get("content", "")))
        return total

    def count_bpe_messages(self, messages: list[dict[str, Any]]) -> int | None:
        if self._bpe is None:
            return None
        total = 2
        for msg in messages:
            body = f"<|im_start|>{msg.get('role', '')}\n{msg.get('content', '')}<|im_end|>\n"
            total += len(self._bpe.encode(body, add_special_tokens=False).ids)
        return total


@dataclass
class HarnessConfig:
    strategy: str = "spill_prune_compact"
    window_budget: int = 1_600
    trigger_ratio: float = 0.80
    max_inline_chars: int = 1_100
    preview_chars: int = 520
    head_ratio: float = 0.40
    prune_min_chars: int = 180
    protect_recent_turns: int = 1
    max_steps: int = 6
    max_tool_calls: int = 8
    max_bad_args: int = 3
    repeat_note_at: int = 3
    repeat_stop_at: int = 5
    default_timeout_ms: int = 2_000
    enable_input_repair: bool = True

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"未知上下文策略 {self.strategy!r}；可选：{STRATEGIES}")
        if self.window_budget < 200:
            raise ValueError("window_budget 至少为 200 tokens")

    @property
    def trigger_tokens(self) -> int:
        return int(math.floor(self.window_budget * self.trigger_ratio))


@dataclass
class RepeatGuard:
    """OpenClaw 风格连续相同参数工具调用守卫（note_at 提醒，stop_at 熔断）。"""

    note_at: int = 3
    stop_at: int = 5
    last_key: str | None = None
    streak: int = 0

    def observe(self, tool_name: str, args: dict[str, Any], repeatable: bool = False) -> str | None:
        if repeatable:
            self.reset()
            return None
        canonical = f"{tool_name}\0{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
        if canonical == self.last_key:
            self.streak += 1
        else:
            self.last_key = canonical
            self.streak = 1
        if self.streak >= self.stop_at:
            return "stop"
        if self.streak == self.note_at:
            return "note"
        return None

    def reset(self) -> None:
        self.last_key = None
        self.streak = 0


def truncate_middle_inline(text: str, max_chars: int, head_ratio: float = 0.50, marker_tpl: str | None = None) -> str:
    """Codex 风格首尾保留、中间截断（不写盘）。"""
    if len(text) <= max_chars:
        return text
    head_len = max(40, int(max_chars * head_ratio))
    tail_len = max(40, max_chars - head_len)
    omitted = max(0, len(text) - head_len - tail_len)
    marker = (marker_tpl or "\n…[已截断中间 {omitted} 字符；未落盘，无法回取]…\n").format(omitted=omitted)
    return text[:head_len].rstrip() + marker + text[-tail_len:].lstrip()


def repair_tool_call(
    raw_tool: str,
    raw_args: Any,
    tools: dict[str, ToolSpec],
    alias_map: dict[str, str],
) -> tuple[str, dict[str, Any], list[str]]:
    """OpenCode 风格 execute.before 参数与别名修复钩子。"""
    notes: list[str] = []
    tool_name = (raw_tool or "").strip()
    if tool_name not in tools and tool_name in alias_map:
        target = alias_map[tool_name]
        notes.append(f'工具名 "{tool_name}" 不存在，已按别名映射为 "{target}"，下次请直接调用 "{target}"。')
        tool_name = target

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                raw_args = parsed
                notes.append("字符串化 JSON 参数已自动解析为对象。")
        except json.JSONDecodeError:
            pass

    if not isinstance(raw_args, dict):
        return tool_name, {}, notes

    spec = tools.get(tool_name)
    if spec is None:
        return tool_name, dict(raw_args), notes

    props = spec.schema.get("properties", {})
    repaired: dict[str, Any] = {}
    for key, val in raw_args.items():
        if props and key not in props:
            notes.append(f'已忽略未声明的多余参数 "{key}"。')
            continue
        if val is None and key not in spec.schema.get("required", []):
            continue
        expected_type = props.get(key, {}).get("type")
        if expected_type == "integer" and isinstance(val, str) and re.fullmatch(r"[+-]?\d+", val.strip()):
            repaired[key] = int(val.strip())
            notes.append(f'参数 "{key}" 由字符串 "{val}" 修复为整数 {repaired[key]}。')
        elif expected_type == "string" and isinstance(val, (int, float)) and not isinstance(val, bool):
            repaired[key] = str(val)
            notes.append(f'参数 "{key}" 由数值 {val} 修复为字符串 "{repaired[key]}"。')
        else:
            repaired[key] = val
    return tool_name, repaired, notes


def default_structured_summarizer(messages_to_compact: list[dict[str, Any]], active_handles: dict[str, dict[str, Any]]) -> str:
    """确定性结构化交接摘要器：保留历史问题、已核实的精确数值/页码结论与仍可回取的落盘句柄。"""
    questions: list[str] = []
    verified_lines: list[str] = []
    for msg in messages_to_compact:
        role = msg.get("role")
        content = str(msg.get("content", ""))
        if role == "user" and not content.startswith("[ToolResult"):
            q = content.strip().splitlines()[0][:90]
            if q and q not in questions:
                questions.append(q)
        elif role in ("tool", "assistant"):
            for line in content.splitlines():
                s = line.strip()
                if any(k in s for k in ("年报第", "计算结果", "-[CONTROL]->", "-[ULTIMATE_CONTROL]->")) and len(s) <= 140:
                    if s not in verified_lines:
                        verified_lines.append(s)
    handle_lines = [
        f"{hid}: {meta['tool']}({meta['args_brief']}) 共{meta['lines']}行/{meta['chars']}字"
        for hid, meta in sorted(active_handles.items())
    ]
    sections = ["[Compaction Handoff Summary]"]
    if questions:
        sections.append("已完成问题：" + "；".join(questions[:4]))
    if verified_lines:
        sections.append("已提取要点：\n" + "\n".join(f"- {x}" for x in verified_lines[:8]))
    if handle_lines:
        sections.append("可回取句柄（调用 read_spill 查看原文）：\n" + "\n".join(f"- {h}" for h in handle_lines[:6]))
    return "\n".join(sections)


class HarnessSession:
    """维护单次多轮会话的消息历史、落盘句柄柜、工具护栏与两阶段上下文压缩账本。"""

    def __init__(
        self,
        config: HarnessConfig | None = None,
        *,
        store: CorpusStore | None = None,
        meter: TokenMeter | None = None,
        spill_dir: Path | str | None = None,
        summarizer: Callable[[list[dict[str, Any]], dict[str, dict[str, Any]]], str] | None = None,
    ) -> None:
        self.config = config or HarnessConfig()
        self.store = store or CorpusStore()
        self.meter = meter or TokenMeter()
        self._own_tmp: tempfile.TemporaryDirectory[str] | None = None
        if spill_dir is None:
            self._own_tmp = tempfile.TemporaryDirectory(prefix="week12_spill_")
            self.spill_dir = Path(self._own_tmp.name)
        else:
            self.spill_dir = Path(spill_dir)
            self.spill_dir.mkdir(parents=True, exist_ok=True)

        self.summarizer = summarizer or default_structured_summarizer
        self.tools: dict[str, ToolSpec] = build_toolset(self.store)
        self._register_read_spill_tool()
        self.alias_map: dict[str, str] = {
            alias: spec.name for spec in self.tools.values() for alias in spec.aliases
        }

        self.system_prompt = (
            "你是严谨的上市公司年报投研助手。回答财务指标时必须使用工具返回的原始精确数值并注明（来源：公司 年份 年报第N页 / 图谱 / 按上表计算），"
            "不编造数字、不做前瞻性预测；若历史工具输出已落盘或降级，可调用 read_spill 按句柄与关键词回取原文。"
        )
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt, "turn": 0}]
        self.spill_registry: dict[str, dict[str, Any]] = {}
        self.repeat_guard = RepeatGuard(note_at=self.config.repeat_note_at, stop_at=self.config.repeat_stop_at)
        self.turn_index = 0
        self.metrics: dict[str, Any] = {
            "strategy": self.config.strategy,
            "window_budget": self.config.window_budget,
            "trigger_tokens": self.config.trigger_tokens,
            "spills_written": 0,
            "spill_reads": 0,
            "spill_hits": 0,
            "prune_triggers": 0,
            "prune_only_saves": 0,
            "summary_compactions": 0,
            "fifo_drops": 0,
            "compaction_errors": 0,
            "input_repairs": 0,
            "repeat_notes": 0,
            "repeat_stops": 0,
            "timeouts": 0,
            "tool_errors": 0,
            "peak_approx_tokens": 0,
            "cumulative_approx_tokens": 0,
            "peak_bpe_tokens": 0,
            "cumulative_bpe_tokens": 0,
        }
        self.trace: list[dict[str, Any]] = []

    def close(self) -> None:
        if self._own_tmp is not None:
            self._own_tmp.cleanup()
            self._own_tmp = None

    def __enter__(self) -> "HarnessSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _register_read_spill_tool(self) -> None:
        def tool_read_spill(handle: str = "", query: str = "", offset: int = 1, limit: int = 24) -> dict[str, Any]:
            t0 = time.perf_counter()
            hid = (handle or "").strip()
            if not hid:
                return err("handle 不能为空", "bad_args", t0)
            if ".." in hid or "/" in hid or "\\" in hid or not _HANDLE_ID_RE.fullmatch(hid):
                return err(f"拒绝非法或越界句柄路径：{hid}", "permission_denied", t0)
            meta = self.spill_registry.get(hid)
            if meta is None:
                return err(f"未找到属于当前会话的落盘句柄：{hid}", "handle_not_found", t0)
            path = Path(meta["path"]).resolve()
            if not path.is_relative_to(self.spill_dir.resolve()) or not path.is_file():
                return err(f"句柄文件超出受控目录或已失效：{hid}", "permission_denied", t0)

            self.metrics["spill_reads"] += 1
            lines = path.read_text(encoding="utf-8").splitlines()
            full_text = "\n".join(lines)
            q = (query or "").strip()
            if q:
                # 追踪每行所属的 [Block ...] 页码标题，并记录每行在全文中的字符偏移，支持跨行/空白容忍匹配
                current_header = ""
                header_for_line: dict[int, str] = {}
                line_offsets: list[tuple[int, int]] = []
                cursor = 0
                for idx, line in enumerate(lines):
                    if line.startswith("[Block ") or line.startswith("=== "):
                        current_header = line
                    header_for_line[idx] = current_header
                    line_offsets.append((cursor, cursor + len(line)))
                    cursor += len(line) + 1

                terms = [t for t in re.split(r"[\s,，、/]+", q) if t]
                hit_indices_set: set[int] = set()
                for term in terms:
                    rx = re.compile(r"[\s|]*".join(re.escape(ch) for ch in term))
                    for m in rx.finditer(full_text):
                        m_start, m_end = m.start(), m.end()
                        for idx, (l_start, l_end) in enumerate(line_offsets):
                            if l_end >= m_start and l_start <= m_end:
                                hit_indices_set.add(idx)
                hit_indices = sorted(hit_indices_set)
                if not hit_indices:
                    return ok(f"[read_spill {hid}] 未检索到关键词「{q}」（总行数 {len(lines)}）。", t0, hit_count=0)

                self.metrics["spill_hits"] += 1
                selected: set[int] = set()
                headers_included: list[str] = []
                for center in hit_indices[:10]:
                    hdr = header_for_line.get(center, "")
                    if hdr and hdr not in headers_included:
                        headers_included.append(hdr)
                    for neighbor in range(max(0, center - 1), min(len(lines), center + 4)):
                        selected.add(neighbor)
                body_lines = [f"L{i + 1}: {lines[i]}" for i in sorted(selected)[: max(8, min(limit, 45))]]
                header_block = ("\n".join(headers_included) + "\n") if headers_included else ""
                return ok(
                    f"[read_spill {hid} | query={q!r} | 命中 {len(hit_indices)} 行]\n{header_block}" + "\n".join(body_lines),
                    t0,
                    hit_count=len(hit_indices),
                    handle=hid,
                )

            start = max(1, int(offset or 1))
            count = max(1, min(int(limit or 24), 60))
            end = min(len(lines), start + count - 1)
            self.metrics["spill_hits"] += 1
            snippet = "\n".join(f"L{i}: {lines[i - 1]}" for i in range(start, end + 1))
            return ok(
                f"[read_spill {hid} | lines {start}..{end} of {len(lines)}]\n{snippet}",
                t0,
                hit_count=max(0, end - start + 1),
                handle=hid,
            )

        self.tools["read_spill"] = ToolSpec(
            name="read_spill",
            aliases=("read_handle", "recover_output"),
            description="按句柄读取或按关键词检索已落盘的超长工具原始输出（豁免二次落盘）。",
            schema={
                "required": ["handle"],
                "properties": {
                    "handle": {"type": "string"},
                    "query": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
            },
            handler=tool_read_spill,
            repeatable=True,
            exempt_from_spill=True,
        )

    def _apply_output_policy(self, tool_name: str, args: dict[str, Any], content: str, exempt: bool) -> tuple[str, str | None]:
        """根据当前上下文策略处理超长工具输出：原样 / 中间截断不落盘 / 落盘留预览与句柄。"""
        if exempt or len(content) <= self.config.max_inline_chars or self.config.strategy == "raw_fifo":
            return content, None

        if self.config.strategy == "middle_truncate":
            truncated = truncate_middle_inline(content, self.config.max_inline_chars, head_ratio=0.50)
            return truncated, None

        # spill_only 与 spill_prune_compact：完整原文写入会话专属落盘文件，上下文留 40% 头 + 60% 尾预览与句柄
        handle_id = f"sp_{len(self.spill_registry) + 1:03d}"
        spill_file = self.spill_dir / f"{handle_id}.txt"
        spill_file.write_text(content, encoding="utf-8")
        line_count = len(content.splitlines())
        args_brief = ", ".join(f"{k}={v}" for k, v in list(args.items())[:3])
        self.spill_registry[handle_id] = {
            "handle": handle_id,
            "tool": tool_name,
            "args_brief": args_brief,
            "path": str(spill_file),
            "lines": line_count,
            "chars": len(content),
            "turn": self.turn_index,
        }
        self.metrics["spills_written"] += 1

        head_len = max(60, int(self.config.preview_chars * self.config.head_ratio))
        tail_len = max(60, self.config.preview_chars - head_len)
        omitted = max(0, len(content) - head_len - tail_len)
        notice = (
            f"\n…[已落盘保存全文：spill_handle={handle_id} | 共 {line_count} 行 / {len(content)} 字符，省略中间 {omitted} 字符；"
            f'需要中间明细或页码时请调用 read_spill(handle="{handle_id}", query="关键词")]…\n'
        )
        preview = content[:head_len].rstrip() + notice + content[-tail_len:].lstrip()
        return preview, handle_id

    def execute_tool(self, raw_tool: str, raw_args: Any) -> dict[str, Any]:
        """带参数修复钩子、权限/参数校验、重复调用守卫、单次超时与输出落盘策略的工具执行入口。"""
        t0 = time.perf_counter()
        repair_notes: list[str] = []
        tool_name = (raw_tool or "").strip()
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}

        # 1) execute.before：别名与参数类型修复
        if self.config.enable_input_repair:
            tool_name, args, repair_notes = repair_tool_call(raw_tool, raw_args, self.tools, self.alias_map)
            if repair_notes:
                self.metrics["input_repairs"] += 1
        elif not isinstance(raw_args, dict):
            self.metrics["tool_errors"] += 1
            return err("工具参数必须是 JSON 对象", "bad_args", t0, tool=tool_name)

        spec = self.tools.get(tool_name)
        if spec is None:
            self.metrics["tool_errors"] += 1
            res = err(f"未知工具「{tool_name}」；可用工具：{', '.join(sorted(self.tools))}", "unknown_tool", t0, tool=tool_name)
            return self._attach_repair_note(res, repair_notes)

        # 2) 必填参数与类型边界检查
        missing = [req for req in spec.schema.get("required", []) if req not in args or args[req] in (None, "")]
        if missing:
            self.metrics["tool_errors"] += 1
            res = err(f"工具 {tool_name} 缺少必填参数：{', '.join(missing)}", "bad_args", t0, tool=tool_name)
            return self._attach_repair_note(res, repair_notes)
        for key, val in args.items():
            expected = spec.schema.get("properties", {}).get(key, {}).get("type")
            if expected == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
                self.metrics["tool_errors"] += 1
                res = err(f"工具 {tool_name} 参数 {key} 期望整数，实际为 {type(val).__name__}", "bad_args", t0, tool=tool_name)
                return self._attach_repair_note(res, repair_notes)

        # 3) 连续重复调用守卫（OpenClaw 风格）
        verdict = self.repeat_guard.observe(tool_name, args, repeatable=spec.repeatable)
        if verdict == "stop":
            self.metrics["repeat_stops"] += 1
            self.metrics["tool_errors"] += 1
            return err(
                f"连续 {self.repeat_guard.streak} 次以相同参数调用 {tool_name}，触发熔断（tool_repeat_limit）。",
                "tool_repeat_limit",
                t0,
                tool=tool_name,
                terminate=True,
            )

        # 4) 单次超时保护
        timeout_sec = max(0.02, (spec.timeout_ms or self.config.default_timeout_ms) / 1000.0)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(spec.handler, **args)
        try:
            result = future.result(timeout=timeout_sec)
        except concurrent.futures.TimeoutError:
            pool.shutdown(wait=False, cancel_futures=True)
            self.metrics["timeouts"] += 1
            self.metrics["tool_errors"] += 1
            res = err(
                f"Error: tool call {tool_name} timed out after {int(timeout_sec * 1000)}ms",
                "timeout",
                t0,
                tool=tool_name,
            )
            return self._attach_repair_note(res, repair_notes)
        except Exception as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            self.metrics["tool_errors"] += 1
            res = err(f"工具 {tool_name} 执行异常：{type(exc).__name__}: {exc}", "exec_error", t0, tool=tool_name)
            return self._attach_repair_note(res, repair_notes)
        else:
            pool.shutdown(wait=False)

        if not result.get("ok", False):
            self.metrics["tool_errors"] += 1

        # 5) 输出落盘/截断策略
        bounded_text, spill_handle = self._apply_output_policy(
            tool_name, args, str(result.get("content", "")), exempt=spec.exempt_from_spill
        )
        result = {**result, "content": bounded_text, "tool": tool_name, "spill_handle": spill_handle}

        # 6) execute.after：前置 <tool-repair> 提醒与重复调用第 N 次系统提示
        result = self._attach_repair_note(result, repair_notes)
        if verdict == "note":
            self.metrics["repeat_notes"] += 1
            note = (
                f"\n[System note: 已连续 {self.repeat_guard.streak} 次以相同参数调用 {tool_name}。"
                f"请改用其他参数或工具，第 {self.config.repeat_stop_at} 次相同调用将被阻断。]"
            )
            result["content"] = str(result["content"]) + note
            result["repeat_note"] = True
        return result

    @staticmethod
    def _attach_repair_note(result: dict[str, Any], repair_notes: list[str]) -> dict[str, Any]:
        if not repair_notes:
            return result
        prefix = "<tool-repair>\n" + "\n".join(repair_notes) + "\n</tool-repair>\n"
        return {**result, "content": prefix + str(result.get("content", "")), "repaired": list(repair_notes)}

    def manage_context(self) -> dict[str, Any]:
        """在送入模型前检查上下文窗口压力，按策略执行 FIFO 淘汰、整段摘要或「先免模型裁剪、再按需摘要」。"""
        before = self.meter.estimate_messages(self.messages)
        trigger = self.config.trigger_tokens
        event: dict[str, Any] = {"before_tokens": before, "trigger_tokens": trigger, "actions": []}
        if before <= trigger:
            event["after_tokens"] = before
            return event

        strat = self.config.strategy
        min_turn_kept = max(1, self.turn_index - self.config.protect_recent_turns + 1)

        if strat in ("raw_fifo", "spill_only"):
            while self.meter.estimate_messages(self.messages) > trigger and len(self.messages) > 2:
                # 删除最旧的非 system 消息；若最后仍超限则对当前超长工具消息做硬截断兜底避免爆窗
                if self.messages[1].get("turn", 0) >= self.turn_index and len(self.messages) <= 4:
                    break
                dropped = self.messages.pop(1)
                self.metrics["fifo_drops"] += 1
                event["actions"].append(f"fifo_drop(role={dropped.get('role')}, turn={dropped.get('turn')})")
            if self.meter.estimate_messages(self.messages) > self.config.window_budget:
                # 单轮原文已超过整个窗口容量时，按最旧工具消息截尾至窗口容量的 75%（模拟模型上下文硬上限裁剪）
                char_cap = max(400, int(self.config.window_budget * 1.4))
                for msg in self.messages[1:]:
                    if msg.get("role") == "tool" and len(str(msg.get("content", ""))) > char_cap:
                        msg["content"] = str(msg["content"])[:char_cap] + "\n…[超出窗口硬上限被尾部截断]…"
                        event["actions"].append("hard_window_clip")

        elif strat == "middle_truncate":
            old_msgs = [m for m in self.messages[1:] if m.get("turn", 0) < min_turn_kept]
            tail_msgs = [m for m in self.messages[1:] if m.get("turn", 0) >= min_turn_kept]
            if old_msgs:
                summary_text = self._safe_summarize(old_msgs, active_handles={}, event=event)
                if summary_text is not None:
                    self.messages = [
                        self.messages[0],
                        {"role": "assistant", "content": summary_text, "turn": min_turn_kept - 1, "is_summary": True},
                        *tail_msgs,
                    ]
                    self.metrics["summary_compactions"] += 1
                    event["actions"].append("whole_history_summary")

        elif strat == "spill_prune_compact":
            # 第一阶段：免模型旧工具输出降级裁剪（DSH compaction-tool-result-pruner + Hermes lean_recovery_stub）
            pruned_here = 0
            for msg in self.messages[1:]:
                if msg.get("turn", 0) >= min_turn_kept or msg.get("role") != "tool" or msg.get("demoted"):
                    continue
                body = str(msg.get("content", ""))
                if len(body) <= self.config.prune_min_chars:
                    continue
                hid = msg.get("spill_handle")
                tool_name = msg.get("tool", "tool")
                first_line = next((ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("<tool-repair>")), "")[:95]
                if hid:
                    stub = (
                        f"[{tool_name} 历史输出已在压缩前降级（原 {len(body)} 字符）；"
                        f'首行：{first_line}；完整原文保存在 spill_handle={hid}，调用 read_spill(handle="{hid}", query=...) 可精确回取]'
                    )
                else:
                    stub = f"[{tool_name} 历史输出已降级（原 {len(body)} 字符）；摘要：{first_line}]"
                msg["content"] = stub
                msg["demoted"] = True
                pruned_here += 1

            if pruned_here > 0:
                self.metrics["prune_triggers"] += 1
                event["actions"].append(f"stage1_tool_prune(count={pruned_here})")

            mid_tokens = self.meter.estimate_messages(self.messages)
            if mid_tokens <= trigger:
                if pruned_here > 0:
                    self.metrics["prune_only_saves"] += 1
                    event["actions"].append("skip_summary_after_prune")
            else:
                # 第二阶段：仅当免模型裁剪后仍超触发线时，对中间历史生成保句柄摘要（保留开头 system 与近期尾部）
                old_msgs = [m for m in self.messages[1:] if m.get("turn", 0) < min_turn_kept]
                tail_msgs = [m for m in self.messages[1:] if m.get("turn", 0) >= min_turn_kept]
                if old_msgs:
                    summary_text = self._safe_summarize(old_msgs, active_handles=self.spill_registry, event=event)
                    if summary_text is not None:
                        self.messages = [
                            self.messages[0],
                            {"role": "assistant", "content": summary_text, "turn": min_turn_kept - 1, "is_summary": True},
                            *tail_msgs,
                        ]
                        self.metrics["summary_compactions"] += 1
                        event["actions"].append("stage2_middle_summary")

        after = self.meter.estimate_messages(self.messages)
        event["after_tokens"] = after
        return event

    def _safe_summarize(
        self,
        old_msgs: list[dict[str, Any]],
        active_handles: dict[str, dict[str, Any]],
        event: dict[str, Any],
    ) -> str | None:
        """压缩失败安全兜底：保留最原始报错记录（课件第 38-39 页），回退到免模型单行保底裁剪而不丢失底账。"""
        try:
            text = self.summarizer(old_msgs, active_handles)
            if not (text or "").strip():
                raise RuntimeError("Summarizer returned empty summary")
            return text.strip()
        except Exception as exc:
            raw_err = f"{type(exc).__name__}: {exc}"
            self.metrics["compaction_errors"] += 1
            event["compaction_error"] = raw_err
            event["actions"].append(f"compaction_failed_fallback({raw_err})")
            # 回退：原地将旧消息压短到首行，不丢弃整个历史亦不中断当前轮次
            for msg in old_msgs:
                content = str(msg.get("content", ""))
                if len(content) > 160:
                    hid = msg.get("spill_handle")
                    ptr = f" [spill_handle={hid}]" if hid else ""
                    msg["content"] = content.splitlines()[0][:140] + f" …(压缩异常保底裁剪){ptr}"
            return None

    def run_turn(
        self,
        user_prompt: str,
        decide_fn: Callable[[list[dict[str, Any]], int, "HarnessSession"], dict[str, Any]],
    ) -> dict[str, Any]:
        """
        运行单轮有上限的工具循环。
        decide_fn(messages, step_idx, session) 返回：
          - {"type": "tool", "tool": "...", "args": {...}}
          - {"type": "final", "content": "..."}
        """
        t0 = time.perf_counter()
        text = (user_prompt or "").strip()
        if not text:
            rec = {
                "turn": self.turn_index,
                "status": "invalid_input",
                "error_type": "empty_input",
                "answer": "",
                "steps": 0,
                "tool_calls": 0,
                "latency_ms": 0,
            }
            self.trace.append(rec)
            return rec

        self.turn_index += 1
        self.repeat_guard.reset()
        self.messages.append({"role": "user", "content": text, "turn": self.turn_index})

        tool_calls_this_turn = 0
        consecutive_bad_args = 0
        step_events: list[dict[str, Any]] = []
        status = "budget_exhausted"
        final_answer = ""
        error_type: str | None = "max_steps_exceeded"

        for step_idx in range(1, self.config.max_steps + 1):
            compaction_event = self.manage_context()
            approx_now = self.meter.estimate_messages(self.messages)
            bpe_now = self.meter.count_bpe_messages(self.messages)
            self.metrics["cumulative_approx_tokens"] += approx_now
            self.metrics["peak_approx_tokens"] = max(self.metrics["peak_approx_tokens"], approx_now)
            if bpe_now is not None:
                self.metrics["cumulative_bpe_tokens"] += bpe_now
                self.metrics["peak_bpe_tokens"] = max(self.metrics["peak_bpe_tokens"], bpe_now)

            action = decide_fn(self.messages, step_idx, self)
            kind = action.get("type")

            if kind == "final":
                final_answer = str(action.get("content", "")).strip()
                self.messages.append({"role": "assistant", "content": final_answer, "turn": self.turn_index})
                status = "completed"
                error_type = None
                step_events.append(
                    {
                        "step": step_idx,
                        "action": "final",
                        "approx_prompt_tokens": approx_now,
                        "bpe_prompt_tokens": bpe_now,
                        "compaction": compaction_event,
                        "model_usage": action.get("usage"),
                    }
                )
                break

            if kind != "tool":
                consecutive_bad_args += 1
                self.metrics["tool_errors"] += 1
                step_events.append({"step": step_idx, "action": "parse_error", "raw": action})
                if consecutive_bad_args >= self.config.max_bad_args:
                    status = "halted"
                    error_type = "max_parse_errors"
                    break
                self.messages.append(
                    {
                        "role": "tool",
                        "tool": "system_guard",
                        "content": "[Error: invalid action format; output valid tool call or final answer]",
                        "turn": self.turn_index,
                    }
                )
                continue

            if tool_calls_this_turn >= self.config.max_tool_calls:
                status = "budget_exhausted"
                error_type = "max_tool_calls_exceeded"
                step_events.append(
                    {
                        "step": step_idx,
                        "action": "blocked_budget",
                        "tool": action.get("tool"),
                        "approx_prompt_tokens": approx_now,
                    }
                )
                break

            tool_calls_this_turn += 1
            result = self.execute_tool(str(action.get("tool", "")), action.get("args", {}))
            self.messages.append(
                {
                    "role": "tool",
                    "tool": result.get("tool", action.get("tool")),
                    "content": f"[ToolResult {result.get('tool')}] {result['content']}",
                    "spill_handle": result.get("spill_handle"),
                    "turn": self.turn_index,
                }
            )
            step_events.append(
                {
                    "step": step_idx,
                    "action": "tool",
                    "requested_tool": action.get("tool"),
                    "executed_tool": result.get("tool"),
                    "ok": result["ok"],
                    "error_type": result["error_type"],
                    "spill_handle": result.get("spill_handle"),
                    "repaired": result.get("repaired"),
                    "repeat_note": result.get("repeat_note", False),
                    "approx_prompt_tokens": approx_now,
                    "bpe_prompt_tokens": bpe_now,
                    "compaction": compaction_event,
                    "latency_ms": result["latency_ms"],
                }
            )

            if result.get("error_type") == "bad_args":
                consecutive_bad_args += 1
                if consecutive_bad_args >= self.config.max_bad_args:
                    status = "halted"
                    error_type = "max_bad_args_exceeded"
                    break
            else:
                consecutive_bad_args = 0

            if result.get("terminate"):
                status = "halted"
                error_type = result.get("error_type")
                break

        turn_record = {
            "turn": self.turn_index,
            "prompt": text,
            "status": status,
            "error_type": error_type,
            "answer": final_answer,
            "steps": len(step_events),
            "tool_calls": tool_calls_this_turn,
            "end_approx_tokens": self.meter.estimate_messages(self.messages),
            "end_bpe_tokens": self.meter.count_bpe_messages(self.messages),
            "active_handles": list(self.spill_registry.keys()),
            "latency_ms": max(0, int((time.perf_counter() - t0) * 1000)),
            "step_events": step_events,
        }
        self.trace.append(turn_record)
        return turn_record


def audit_answer(
    answer: str,
    *,
    required_facts: list[str],
    required_citations: list[str],
    known_evidence_texts: list[str],
) -> dict[str, Any]:
    """
    结合教师 `code/multi_agent/nodes.py` 审查规则的确定性答案核验器：
    1. required_facts（目标精确数值/实体）命中率；
    2. required_citations（目标年报页码/图谱出处）命中率；
    3. 数值锚定（稿内所有带小数点/百分号的数均须出现在已知证据文本中，无幻觉数字）；
    4. 格式与合规（`- ` 结论行含“来源”，且不含前瞻性预测词）。
    """
    text = (answer or "").strip()
    fact_hits = [f for f in required_facts if f in text]
    cite_hits = [c for c in required_citations if c in text]

    known_numbers = set(_NUMBER_RE.findall(" ".join(known_evidence_texts)))
    used_numbers = _NUMBER_RE.findall(text)
    ungrounded_numbers = [n for n in used_numbers if n not in known_numbers]

    bullet_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
    missing_source_lines = [ln[:32] for ln in bullet_lines if "来源" not in ln]
    forward_hits = [w for w in FORWARD_WORDS if w in text]

    fact_recall = len(fact_hits) / max(1, len(required_facts))
    citation_recall = len(cite_hits) / max(1, len(required_citations))
    passed = (
        fact_recall == 1.0
        and citation_recall == 1.0
        and not ungrounded_numbers
        and not missing_source_lines
        and not forward_hits
        and bool(text)
    )
    return {
        "passed": passed,
        "fact_recall": round(fact_recall, 4),
        "citation_recall": round(citation_recall, 4),
        "fact_hits": fact_hits,
        "missing_facts": [f for f in required_facts if f not in text],
        "citation_hits": cite_hits,
        "missing_citations": [c for c in required_citations if c not in text],
        "ungrounded_numbers": ungrounded_numbers,
        "missing_source_lines": missing_source_lines,
        "forward_hits": forward_hits,
    }


def _demo_cli() -> None:
    parser = argparse.ArgumentParser(description="Week 12 轻量投研 Harness 命令行演示")
    parser.add_argument("--strategy", choices=STRATEGIES, default="spill_prune_compact", help="上下文管理策略")
    parser.add_argument("--budget", type=int, default=1600, help="上下文窗口 Token 预算")
    parser.add_argument("--data-dir", type=Path, default=None, help="可选语料目录（默认使用自带 data/ 切片）")
    parser.add_argument("--tokenizer", type=Path, default=None, help="可选 Qwen2.5 tokenizer.json 路径")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 轨迹")
    args = parser.parse_args()

    store = CorpusStore(args.data_dir)
    meter = TokenMeter(args.tokenizer)
    cfg = HarnessConfig(strategy=args.strategy, window_budget=args.budget)

    with HarnessSession(cfg, store=store, meter=meter) as session:
        # 三轮真实年报长输出 + 句柄回取演示
        t1_done = False

        def turn1_policy(_msgs: list[dict[str, Any]], step: int, _sess: HarnessSession) -> dict[str, Any]:
            nonlocal t1_done
            if step == 1 and not t1_done:
                t1_done = True
                return {"type": "tool", "tool": "dump_section", "args": {"company": "太极股份", "year": "2024", "topic": "主要会计数据 研发投入", "max_blocks": 8}}
            return {"type": "final", "content": "- 太极股份 2024 年营业收入已载入详表。（来源：太极股份 2024 年报第7页）"}

        session.run_turn("导出太极股份 2024 年主要会计数据与研发投入详表。", turn1_policy)

        def turn2_policy(_msgs: list[dict[str, Any]], step: int, _sess: HarnessSession) -> dict[str, Any]:
            if step == 1:
                return {"type": "tool", "tool": "dump_section", "args": {"company": "海康威视", "year": "2024", "topic": "主要会计数据 研发投入", "max_blocks": 8}}
            if step == 2:
                return {"type": "tool", "tool": "query_graph", "args": {"question": "中国电科 太极股份 海康威视", "year": "2024"}}
            return {"type": "final", "content": "- 海康威视 2024 年详表与电科系图谱关系已载入。（来源：海康威视 2024 年报第9页；图谱）"}

        session.run_turn("继续载入海康威视 2024 年详表与中国电科控股关系图谱。", turn2_policy)

        def turn3_policy(msgs: list[dict[str, Any]], step: int, sess: HarnessSession) -> dict[str, Any]:
            joined = "\n".join(str(m.get("content", "")) for m in msgs)
            if step == 1 and "-207,207,629.40" not in joined and "sp_001" in sess.spill_registry:
                return {"type": "tool", "tool": "read_spill", "args": {"handle": "sp_001", "query": "经营活动产生的现金流量净额"}}
            rx_cf = re.compile(r"经[\s\dL:|]*营[\s\dL:|]*活[\s\dL:|]*动[\s\dL:|]*产[\s\dL:|]*生[\s\dL:|]*的[\s\dL:|]*现[\s\dL:|]*金[\s\dL:|]*流[\s\dL:|]*量[\s\dL:|]*净[\s\dL:|]*额（元）[\s\dL:|]*(-?[\d,]+\.\d+)")
            m = rx_cf.search(joined)
            pg = re.search(r"太极股份 2024年报 第(\d+)页", joined)
            if m:
                val = m.group(1)
                page_str = f"第{pg.group(1)}页" if pg else "页码未定位"
                return {"type": "final", "content": f"- 太极股份 2024 年经营活动产生的现金流量净额为 {val} 元。（来源：太极股份 2024 年报{page_str}）"}
            return {"type": "final", "content": "无法回答：当前上下文中第一轮详表中间段已被截断或淘汰，且无可用落盘句柄回取。"}

        last = session.run_turn("回查第一轮太极股份 2024 年经营活动产生的现金流量净额精确数值与年报页码。", turn3_policy)
        payload = {"config": cfg.__dict__, "metrics": session.metrics, "final_turn": last}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"策略：{cfg.strategy} | 窗口预算：{cfg.window_budget}（触发线 {cfg.trigger_tokens}）")
            print(
                f"累计估算 Token：{session.metrics['cumulative_approx_tokens']} | 峰值 Token：{session.metrics['peak_approx_tokens']} | "
                f"落盘数：{session.metrics['spills_written']} | 句柄回取命中：{session.metrics['spill_hits']} | "
                f"免模型裁剪：{session.metrics['prune_triggers']}（省去摘要 {session.metrics['prune_only_saves']} 次） | "
                f"摘要压缩：{session.metrics['summary_compactions']}"
            )
            print("第三轮输出：", last["answer"])


if __name__ == "__main__":
    _demo_cli()
