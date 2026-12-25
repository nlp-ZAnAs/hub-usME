# -*- coding: utf-8 -*-
"""
三层渐进式披露 Skill 注册表（对齐第 11 周课堂核心设计）。

三层结构：
  Level 1 索引层  name + description + when_to_use      —— 每轮常驻（几十 tokens）
  Level 2 正文层  SKILL.md 正文（流程 / 红线 / 格式）    —— 命中触发词或模型调 load_skill 才进窗口
  Level 3 资源层  references/*.md 与 scripts/*.py        —— 做到具体步骤时按需读取/执行，0 常驻成本
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

SKILLS_DIR = Path(__file__).resolve().parent
_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", re.S)


def estimate_tokens(text: str) -> int:
    """轻量中英混合 token 估算器（中文约 1 字≈1.3 token，英文/符号约 4 字符≈1 token）。"""
    if not text:
        return 0
    zh_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - zh_chars
    return max(1, int(zh_chars * 1.3 + other_chars / 3.8))


def _parse_skill_md(text: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, match.group(2).strip()


def _list_subdir_files(skill_dir: Path, subdir: str, suffixes: tuple[str, ...]) -> list[str]:
    d = skill_dir / subdir
    if not d.is_dir():
        return []
    return sorted(
        p.name for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in suffixes
    )


def list_skills() -> list[dict[str, Any]]:
    """扫描 skills/ 下的所有合法技能目录（缺少 SKILL.md 自动跳过）。"""
    items: list[dict[str, Any]] = []
    if not SKILLS_DIR.exists():
        return items

    for p in sorted(SKILLS_DIR.iterdir()):
        md = p / "SKILL.md"
        if not p.is_dir() or not md.exists():
            continue
        meta, body = _parse_skill_md(md.read_text(encoding="utf-8"))
        items.append({
            "name": meta.get("name") or p.name,
            "dir_name": p.name,
            "dir_path": p,
            "skill_md": md,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "triggers": meta.get("triggers", ""),
            "version": meta.get("version", "1"),
            "body": body,
            "references": _list_subdir_files(p, "references", (".md", ".txt")),
            "scripts": _list_subdir_files(p, "scripts", (".py",)),
        })
    return items


def get_skill(name: str) -> dict[str, Any] | None:
    target = (name or "").strip()
    for item in list_skills():
        if item["name"] == target or item["dir_name"] == target:
            return item
    return None


def index_block() -> str:
    """Level 1 常驻索引：每个技能只占一行，告诉模型「有哪些技能 + 什么时候用」。"""
    items = list_skills()
    if not items:
        return ""
    lines = [
        "【可用技能索引（Level 1 常驻）】",
        "若当前任务匹配下方某个技能的适用时机但正文尚未展开，请先调用 `load_skill` 加载完整流程：",
    ]
    for s in items:
        lines.append(f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}")
    return "\n".join(lines)


def triggers_of(skill: dict[str, Any]) -> list[str]:
    """优先使用 frontmatter 显式声明的 triggers，兼顾机器触发与模型阅读。"""
    raw = (skill.get("triggers") or "").strip()
    if raw:
        return [t.strip() for t in re.split(r"[,，、\s]+", raw) if t.strip()]
    fallback = re.sub(r"[，。、；：（）()/|｜「」\"'']", " ", skill.get("when_to_use", ""))
    return [t for t in fallback.split() if len(t) >= 2]


def match(question: str, threshold: int = 1) -> list[dict[str, Any]]:
    """零成本规则匹配：返回命中的技能及命中的触发词，按命中数降序排列。"""
    q = (question or "").strip()
    hits: list[dict[str, Any]] = []
    for s in list_skills():
        matched_terms = [t for t in triggers_of(s) if t in q]
        if len(matched_terms) >= threshold:
            hits.append({
                "name": s["name"],
                "score": len(matched_terms),
                "matched_terms": matched_terms,
            })
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits


def load_body(name: str) -> str:
    """Level 2 正文加载：返回 SKILL.md 正文，并附带可用的 references/ 与 scripts/ 清单。"""
    s = get_skill(name)
    if s is None:
        return ""
    parts = [s["body"]]
    if s["references"]:
        parts.append("\n## 可按需加载的参考文档（Level 3 references）\n" + "\n".join(
            f"- `{ref}`（用 `read_skill_reference` 读取）" for ref in s["references"]
        ))
    if s["scripts"]:
        parts.append("\n## 可按需执行的配套脚本（Level 3 scripts）\n" + "\n".join(
            f"- `{sc}`（用 `run_skill_script` 执行）" for sc in s["scripts"]
        ))
    return "\n".join(parts).strip()


def read_reference(skill_name: str, filename: str) -> tuple[bool, str]:
    """Level 3 引用文档按需读取（严格限制在 references/ 目录内，防路径穿越）。"""
    s = get_skill(skill_name)
    if s is None:
        return False, f"不存在名为 '{skill_name}' 的技能。"
    clean_name = Path(filename or "").name
    if not clean_name or clean_name != (filename or "").strip():
        return False, f"引用文件名不合法：'{filename}'（只允许传 references/ 下的纯文件名）。"
    ref_dir = (s["dir_path"] / "references").resolve()
    target = (ref_dir / clean_name).resolve()
    if ref_dir not in target.parents or not target.is_file():
        avail = ", ".join(s["references"]) or "无"
        return False, f"技能 '{s['name']}' 下找不到引用文档 '{clean_name}'。可用文档：{avail}。"
    return True, target.read_text(encoding="utf-8")


def resolve_script(skill_name: str, script_name: str) -> tuple[bool, Path | str]:
    """Level 3 脚本路径安全解析（仅允许执行技能自带 scripts/*.py）。"""
    s = get_skill(skill_name)
    if s is None:
        return False, f"不存在名为 '{skill_name}' 的技能。"
    clean_name = Path(script_name or "").name
    if not clean_name or clean_name != (script_name or "").strip() or not clean_name.endswith(".py"):
        return False, f"脚本名不合法：'{script_name}'（只允许传 scripts/ 下的 .py 文件名）。"
    script_dir = (s["dir_path"] / "scripts").resolve()
    target = (script_dir / clean_name).resolve()
    if script_dir not in target.parents or not target.is_file():
        avail = ", ".join(s["scripts"]) or "无"
        return False, f"技能 '{s['name']}' 下找不到脚本 '{clean_name}'。可用脚本：{avail}。"
    return True, target


def token_report() -> dict[str, Any]:
    """统计三层渐进式披露各自的估算 token 开销，便于直观对比。"""
    index_text = index_block()
    skills_detail = []
    total_body = 0
    total_refs = 0
    for s in list_skills():
        body_tok = estimate_tokens(load_body(s["name"]))
        ref_map = {}
        for rf in s["references"]:
            ok, content = read_reference(s["name"], rf)
            ref_map[rf] = estimate_tokens(content) if ok else 0
        total_body += body_tok
        total_refs += sum(ref_map.values())
        skills_detail.append({
            "name": s["name"],
            "version": s["version"],
            "triggers": triggers_of(s),
            "body_tokens": body_tok,
            "references_tokens": ref_map,
            "scripts": s["scripts"],
        })
    index_tok = estimate_tokens(index_text)
    full_all = index_tok + total_body + total_refs
    saving_pct = round((1 - index_tok / full_all) * 100, 1) if full_all > 0 else 0.0
    return {
        "index_tokens": index_tok,
        "body_tokens": total_body,
        "references_tokens": total_refs,
        "full_tokens": full_all,
        "idle_saving_pct": saving_pct,
        "skills": skills_detail,
    }
