"""
投研语料检索、图谱查询、表头精确取数与安全计算工具集。

数据与基础检索/取数规则改编自第十二周教师代码 `code/common/corpus.py` 与 `code/tools/`：
- 原始年报来源：巨潮资讯网公开披露的太极股份（002368）、海康威视（002415）2023、2024 年度报告（见 meta.source_url）。
- 默认加载本目录 `data/corpus_slice.json` 与 `data/graph_slice.json`（独立可运行，便于随作业提交）；
  亦可通过 `CorpusStore(data_dir=...)` 指向教师 `../code/data` 完整切片目录。
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data"

_ASCII = re.compile(r"[A-Za-z0-9.]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")
_FIRST_TOKEN = re.compile(r"[\s|]*(-?[\d,]+%?)(?:[\s|]*(\d*\.\d+%?))?")

# 11 项受控行项目菜单（与教师 code/common/corpus.py 保持一致）
LINE_ITEMS: dict[str, str] = {
    "营业收入": "营业收入（元）",
    "归母净利润": "归属于上市公司股东的净利润（元）",
    "扣非归母净利润": "归属于上市公司股东的扣除非经常性损益的净利润（元）",
    "总资产": "总资产（元）",
    "归母净资产": "归属于上市公司股东的净资产（元）",
    "经营活动现金流净额": "经营活动产生的现金流量净额（元）",
    "研发投入金额": "研发投入金额（元）",
    "研发投入占营业收入比例": "研发投入占营业收入比例",
    "研发投入资本化金额": "研发投入资本化的金额（元）",
    "基本每股收益": "基本每股收益（元/股）",
    "加权平均净资产收益率": "加权平均净资产收益率",
}

_OPS: dict[type, Callable[[Any, Any], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def ok(content: str, t0: float, **extra: Any) -> dict[str, Any]:
    return {
        "ok": True,
        "content": content,
        "error_type": None,
        "latency_ms": max(0, int((time.perf_counter() - t0) * 1000)),
        **extra,
    }


def err(content: str, error_type: str, t0: float, **extra: Any) -> dict[str, Any]:
    return {
        "ok": False,
        "content": content,
        "error_type": error_type,
        "latency_ms": max(0, int((time.perf_counter() - t0) * 1000)),
        **extra,
    }


def tokenize(text: str) -> list[str]:
    """中文取单字与相邻双字（bigram），英文数字取连续串。"""
    tokens: list[str] = []
    for m in _ASCII.finditer(text or ""):
        tokens.append(m.group(0).lower())
    chars = _CJK.findall(text or "")
    tokens.extend(chars)
    tokens.extend(a + b for a, b in zip(chars, chars[1:]))
    return tokens


def _label_pattern(label: str) -> re.Pattern[str]:
    return re.compile(r"\s*".join(re.escape(ch) for ch in label))


_COMPILED_LABELS = {name: _label_pattern(label) for name, label in LINE_ITEMS.items()}


def _value_after(content: str, end: int) -> str | None:
    m = _FIRST_TOKEN.match(content[end : end + 120])
    if not m:
        return None
    value = m.group(1) + (m.group(2) or "")
    return value if ("." in value or value.endswith("%")) else None


class CorpusStore:
    """支持自带精简切片（corpus_slice.json）或教师原版目录（corpus/*.json + graph/*.jsonl）。"""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.docs: list[dict[str, Any]] = self._load_docs()
        self.nodes, self.edges = self._load_graph()
        self._token_cache: dict[str, frozenset[str]] = {}

    def _load_docs(self) -> list[dict[str, Any]]:
        bundled = self.data_dir / "corpus_slice.json"
        if bundled.is_file():
            payload = json.loads(bundled.read_text(encoding="utf-8"))
            return payload["documents"]
        corpus_dir = self.data_dir / "corpus"
        if corpus_dir.is_dir():
            docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(corpus_dir.glob("*.json"))]
            if docs:
                return docs
        raise FileNotFoundError(f"未找到年报语料文件：{self.data_dir}")

    def _load_graph(self) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        bundled = self.data_dir / "graph_slice.json"
        if bundled.is_file():
            payload = json.loads(bundled.read_text(encoding="utf-8"))
            nodes = {n["id"]: n for n in payload["nodes"]}
            return nodes, payload["edges"]
        graph_dir = self.data_dir / "graph"
        if graph_dir.is_dir():
            nodes = {}
            for line in (graph_dir / "nodes.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    nodes[item["id"]] = item
            edges = [
                json.loads(line)
                for line in (graph_dir / "edges.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return nodes, edges
        raise FileNotFoundError(f"未找到图谱数据文件：{self.data_dir}")

    def companies(self) -> list[str]:
        ordered = sorted(self.docs, key=lambda d: d["meta"]["stock_code"])
        return list(dict.fromkeys(d["meta"]["company_name"] for d in ordered))

    def years(self) -> list[str]:
        return sorted({str(d["meta"]["year"]) for d in self.docs})

    def resolve_company(self, raw: str) -> str:
        text = (raw or "").strip()
        if not text:
            return ""
        for doc in self.docs:
            meta = doc["meta"]
            name = meta["company_name"]
            if text in (name, meta["stock_code"]) or name.startswith(text) or text in name:
                return name
        return text

    def blocks(self, company: str = "", year: str = "") -> list[dict[str, Any]]:
        resolved = self.resolve_company(company) if company else ""
        out: list[dict[str, Any]] = []
        for doc in self.docs:
            meta = doc["meta"]
            if resolved and resolved not in (meta["company_name"], meta["stock_code"]):
                continue
            if year and str(meta["year"]) != str(year):
                continue
            for blk in doc["blocks"]:
                out.append(
                    {
                        "company": meta["company_name"],
                        "stock_code": meta["stock_code"],
                        "year": str(meta["year"]),
                        "page": blk["page_num"],
                        "section": " / ".join(blk.get("section_path") or [])[-72:],
                        "block_type": blk["block_type"],
                        "content": blk["content"],
                        "source_url": meta["source_url"],
                    }
                )
        return out

    def _tokens_of(self, content: str) -> frozenset[str]:
        cached = self._token_cache.get(content)
        if cached is None:
            cached = frozenset(tokenize(content))
            self._token_cache[content] = cached
        return cached

    def search(self, query: str, company: str = "", year: str = "", top_k: int = 4) -> list[dict[str, Any]]:
        q_tokens = [t for t in dict.fromkeys(tokenize(query)) if len(t) >= 2 or t.isdigit()]
        if not q_tokens:
            return []
        pool = self.blocks(company, year)
        if not pool:
            return []
        df = {t: sum(1 for b in pool if t in self._tokens_of(b["content"])) for t in q_tokens}
        idf = {t: math.log(1 + len(pool) / (1 + df[t])) for t in q_tokens}
        scored = []
        for blk in pool:
            bt = self._tokens_of(blk["content"])
            hits = [t for t in q_tokens if t in bt]
            if not hits:
                continue
            coverage = len(hits) / len(q_tokens)
            rarity = sum(idf[t] for t in hits)
            literal = query.strip() in blk["content"]
            scored.append((literal, round(coverage, 4), round(rarity, 4), -len(blk["content"]), blk))
        scored.sort(key=lambda item: item[:4], reverse=True)
        limit = max(1, min(int(top_k or 4), 10))
        results = []
        for literal, coverage, rarity, _neg_len, blk in scored[:limit]:
            cleaned = re.sub(r"[ \t]+", " ", blk["content"]).strip()
            results.append(
                {
                    "company": blk["company"],
                    "year": blk["year"],
                    "page": blk["page"],
                    "section": blk["section"],
                    "literal": literal,
                    "score": round(coverage * rarity, 3),
                    "text": cleaned[:420] + ("…" if len(cleaned) > 420 else ""),
                }
            )
        return results

    def lookup_item(self, company: str, year: str, item_name: str) -> dict[str, Any] | None:
        rx = _COMPILED_LABELS.get(item_name)
        label = LINE_ITEMS.get(item_name)
        if rx is None or label is None:
            return None
        for blk in sorted(self.blocks(company, str(year)), key=lambda b: b["page"]):
            m = rx.search(blk["content"])
            if not m:
                continue
            value = _value_after(blk["content"], m.end())
            if value:
                unit = "" if value.endswith("%") else ("元/股" if "（元/股）" in label else ("元" if "（元）" in label else ""))
                return {
                    "company": blk["company"],
                    "year": str(year),
                    "name": item_name,
                    "label": label,
                    "value": value,
                    "unit": unit,
                    "page": blk["page"],
                    "block_type": blk["block_type"],
                }
        return None

    def dump_section(self, company: str, year: str, topic: str = "财务", max_blocks: int = 8) -> list[dict[str, Any]]:
        """按主题相关性挑选并按页码顺序导出某公司某年的完整原始表块（模拟真实长工具输出）。"""
        pool = self.blocks(company, str(year))
        if not pool:
            return []
        q_tokens = [t for t in dict.fromkeys(tokenize(topic)) if len(t) >= 2]
        scored = []
        for blk in pool:
            bt = self._tokens_of(blk["content"] + " " + blk["section"])
            hits = sum(1 for t in q_tokens if t in bt)
            is_table = 1 if blk["block_type"] == "table" else 0
            if not q_tokens or hits > 0 or is_table:
                scored.append((hits, is_table, len(blk["content"]), -blk["page"], blk))
        scored.sort(key=lambda item: item[:4], reverse=True)
        limit = max(1, min(int(max_blocks or 8), 16))
        chosen = [item[4] for item in scored[:limit]] if scored else pool[:limit]
        return sorted(chosen, key=lambda b: b["page"])

    def query_graph(self, question: str, year: str = "") -> list[dict[str, Any]]:
        hit_ids = {
            nid
            for nid, node in self.nodes.items()
            if node["name"] in question or any(alias and alias in question for alias in node.get("aliases", []))
        }
        out = []
        for edge in self.edges:
            if edge["src"] not in hit_ids and edge["dst"] not in hit_ids:
                continue
            if year and str(edge.get("year") or "") not in ("", str(year)):
                continue
            out.append(
                {
                    "src": edge["src"],
                    "rel": edge["rel"],
                    "dst": edge["dst"],
                    "year": edge.get("year", ""),
                    "page": edge.get("page", 0),
                    "doc": edge.get("doc", ""),
                    "evidence": edge.get("evidence", ""),
                }
            )
        return out


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 16:
            raise ValueError("指数绝对值超出安全上限 16")
        return _OPS[type(node.op)](_eval_ast(node.left), right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_ast(node.operand)
        return -val if isinstance(node.op, ast.USub) else val
    raise ValueError(f"不支持的表达式节点：{type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    expr = (expression or "").strip()
    if not expr:
        return err("expression 不能为空", "bad_args", t0)
    try:
        value = _eval_ast(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return err("除数为 0", "exec_error", t0)
    except (SyntaxError, ValueError) as exc:
        return err(f"表达式不合法：{exc}（仅支持数字与 + - * / // % **）", "bad_args", t0)
    return ok(f"{value:.6g}", t0, value=value, formatted_2f=f"{value:.2f}")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[..., dict[str, Any]]
    aliases: tuple[str, ...] = ()
    repeatable: bool = False
    timeout_ms: int = 3_000
    exempt_from_spill: bool = False
    extra_meta: dict[str, Any] = field(default_factory=dict)


def build_toolset(store: CorpusStore) -> dict[str, ToolSpec]:
    """构建带类型 schema、别名与超时限额的投研工具表。"""

    def tool_dump_section(company: str = "", year: str = "", topic: str = "主要会计数据 研发投入", max_blocks: int = 8) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not (company or "").strip() or not str(year or "").strip():
            return err("company 与 year 不能为空", "bad_args", t0)
        blocks = store.dump_section(company=company, year=str(year), topic=topic, max_blocks=max_blocks)
        if not blocks:
            return ok(f"未找到 {company} {year} 年与「{topic}」相关的年报章节。", t0, data=[])
        parts = [
            f"=== {blocks[0]['company']}（{blocks[0]['stock_code']}）{blocks[0]['year']}年报章节详表（共 {len(blocks)} 块，来源：{blocks[0]['source_url']}）==="
        ]
        for idx, blk in enumerate(blocks, 1):
            parts.append(
                f"\n[Block {idx}/{len(blocks)} | {blk['company']} {blk['year']}年报 第{blk['page']}页 | {blk['block_type']} | {blk['section']}]\n"
                f"{blk['content']}"
            )
        return ok("\n".join(parts), t0, data=blocks)

    def tool_search_report(query: str = "", company: str = "", year: str = "", top_k: int = 4) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not (query or "").strip():
            return err("query 不能为空", "bad_args", t0)
        if top_k < 1 or top_k > 10:
            return err("top_k 必须在 1 到 10 之间", "bad_args", t0)
        hits = store.search(query=query, company=company, year=str(year or ""), top_k=top_k)
        if not hits:
            return ok(f"查不到与「{query}」相关的年报片段（company={company or '全部'}, year={year or '全部'}）。", t0, data=[])
        lines = [
            f"[{i}] {h['company']} {h['year']}年报 第{h['page']}页 · {h['section']}\n    {h['text']}"
            for i, h in enumerate(hits, 1)
        ]
        return ok("\n".join(lines), t0, data=hits)

    def tool_query_graph(question: str = "", year: str = "") -> dict[str, Any]:
        t0 = time.perf_counter()
        if not (question or "").strip():
            return err("question 不能为空", "bad_args", t0)
        edges = store.query_graph(question=question, year=str(year or ""))
        if not edges:
            return ok("图谱中未命中与问句实体直接相连的关系边。", t0, data=[])
        lines = []
        for idx, edge in enumerate(edges, 1):
            page = f"第{edge['page']}页" if edge["page"] else "页码未定位"
            yr = edge["year"] or "年份未标注"
            lines.append(
                f"[Edge {idx}] {edge['src']} -[{edge['rel']}]-> {edge['dst']}（{edge['doc']} {yr}，{page}）\n"
                f"    证据：{edge['evidence']}"
            )
        return ok("\n".join(lines), t0, data=edges)

    def tool_lookup_item(company: str = "", year: str = "", item: str = "") -> dict[str, Any]:
        t0 = time.perf_counter()
        if not (company or "").strip() or not str(year or "").strip() or not (item or "").strip():
            return err("company、year、item 均不能为空", "bad_args", t0)
        if item not in LINE_ITEMS:
            return err(f"未知行项目「{item}」；仅支持：{', '.join(LINE_ITEMS)}", "bad_args", t0)
        resolved = store.resolve_company(company)
        found = store.lookup_item(resolved, str(year), item)
        if not found:
            return ok(f"{resolved} {year} 年报切片中未取到「{item}」（PDF 跨列拆分或未披露）。", t0, data=None)
        unit_suffix = f" {found['unit']}" if found["unit"] else ""
        text = f"{found['company']} {found['year']}年 {found['name']}（{found['label']}）：{found['value']}{unit_suffix}（来源：{found['company']} {found['year']} 年报第{found['page']}页）"
        return ok(text, t0, data=found)

    def tool_slow_probe(delay_ms: int = 200, payload: str = "probe_ok") -> dict[str, Any]:
        t0 = time.perf_counter()
        if delay_ms < 0 or delay_ms > 5_000:
            return err("delay_ms 超出允许范围 0..5000", "bad_args", t0)
        time.sleep(delay_ms / 1000.0)
        return ok(f"slow_probe 完成：{payload}（耗时 {delay_ms} ms）", t0)

    specs = [
        ToolSpec(
            name="dump_section",
            aliases=("read_section", "export_section"),
            description="导出指定公司与年份的完整年报财务与研发详表块（长输出场景）。",
            schema={
                "required": ["company", "year"],
                "properties": {
                    "company": {"type": "string"},
                    "year": {"type": "string"},
                    "topic": {"type": "string"},
                    "max_blocks": {"type": "integer"},
                },
            },
            handler=tool_dump_section,
        ),
        ToolSpec(
            name="search_report",
            aliases=("grep_report", "find_report"),
            description="按关键词四步排序检索年报片段，返回带页码与章节的摘录。",
            schema={
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "company": {"type": "string"},
                    "year": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
            },
            handler=tool_search_report,
        ),
        ToolSpec(
            name="query_graph",
            aliases=("graph_search", "kg_query"),
            description="查询本地知识图谱中的控股股东、实际控制人及同集团关联企业关系边。",
            schema={
                "required": ["question"],
                "properties": {
                    "question": {"type": "string"},
                    "year": {"type": "string"},
                },
            },
            handler=tool_query_graph,
        ),
        ToolSpec(
            name="lookup_item",
            aliases=("get_metric",),
            description="从 11 项受控财务菜单中按表头精确提取年报数值与页码。",
            schema={
                "required": ["company", "year", "item"],
                "properties": {
                    "company": {"type": "string"},
                    "year": {"type": "string"},
                    "item": {"type": "string"},
                },
            },
            handler=tool_lookup_item,
        ),
        ToolSpec(
            name="calculate",
            aliases=("calc", "math"),
            description="AST 白名单四则与乘方安全计算器。",
            schema={
                "required": ["expression"],
                "properties": {
                    "expression": {"type": "string"},
                },
            },
            handler=safe_calculate,
        ),
        ToolSpec(
            name="slow_probe",
            aliases=(),
            description="可控延时探针工具，用于测试单次工具调用超时拦截。",
            schema={
                "required": ["delay_ms"],
                "properties": {
                    "delay_ms": {"type": "integer"},
                    "payload": {"type": "string"},
                },
            },
            handler=tool_slow_probe,
            timeout_ms=120,
        ),
    ]
    return {spec.name: spec for spec in specs}
