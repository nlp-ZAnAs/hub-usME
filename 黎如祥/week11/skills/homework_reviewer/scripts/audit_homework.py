# -*- coding: utf-8 -*-
"""
homework_reviewer 技能的第 3 层自动化审计脚本（Level 3 Script）。

把所有「机械、容易漏看」的仓库红线检查与 Python AST 结构提取交给确定性脚本完成，
避免大模型靠肉眼扫描目录或凭记忆瞎猜。

用法：
  python audit_homework.py week10
  python audit_homework.py week09 --json
  python audit_homework.py --target-dir /path/to/some_dir --json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

# 默认定位到 黎如祥/ 目录（scripts/ -> homework_reviewer/ -> skills/ -> week11/ -> 黎如祥/）
OWNER_ROOT = Path(__file__).resolve().parents[4]

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".venv", "venv"}
SECRET_PATTERNS = [
    ("OpenAI/DeepSeek Key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("Tavily Key", re.compile(r"\btvly-[A-Za-z0-9_-]{16,}\b")),
    ("GitHub Token", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
]
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".example"}
BLOCK_SIZE_BYTES = 10 * 1024 * 1024   # 10 MB 阻断阈值
WARN_SIZE_BYTES = 2 * 1024 * 1024     # 2 MB 警告阈值


def _load_gitignore_rules(week_dir: Path) -> list[str]:
    gi = week_dir / ".gitignore"
    if not gi.exists():
        return []
    rules = []
    for raw in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            rules.append(line)
    return rules


def _is_env_ignored(rules: list[str]) -> bool:
    return any(r in {".env", "/.env", "*.env", ".env*"} for r in rules)


def _is_path_ignored_simple(rel_posix: str, rules: list[str]) -> bool:
    """轻量判断是否命中常见 .gitignore 目录/文件规则。"""
    for rule in rules:
        clean = rule.lstrip("/")
        if clean.endswith("/") and (rel_posix.startswith(clean) or f"/{clean}" in f"/{rel_posix}"):
            return True
        if rel_posix == clean or rel_posix.endswith("/" + clean):
            return True
    return False


def _check_name_valid(rel_path: Path) -> str | None:
    """检查路径各段是否含空格或非法特殊字符。"""
    for part in rel_path.parts:
        if " " in part:
            return f"路径 '{rel_path.as_posix()}' 包含空格"
        if part in {".gitignore", ".env", ".env.example", ".env.local"}:
            continue
        if part.count(".") > 1:
            return f"路径 '{rel_path.as_posix()}' 包含多个点号"
        if re.search(r"[<>:\"|?*@#%^&()+=\[\]{};,!~`]", part):
            return f"路径 '{rel_path.as_posix()}' 包含特殊符号"
    return None


def _scan_python_ast(py_file: Path, week_dir: Path) -> dict[str, Any]:
    rel = py_file.relative_to(week_dir).as_posix()
    text = py_file.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    info: dict[str, Any] = {
        "file": rel,
        "lines": len(lines),
        "doc": "",
        "classes": [],
        "functions": [],
        "parse_error": None,
    }
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as e:
        info["parse_error"] = f"SyntaxError(line {e.lineno}): {e.msg}"
        return info

    doc = ast.get_docstring(tree) or ""
    if doc:
        info["doc"] = doc.strip().splitlines()[0][:90]

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                n.name for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not n.name.startswith("__")
            ]
            info["classes"].append({"name": node.name, "methods": methods[:6]})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                info["functions"].append(node.name)
    return info


def audit_directory(target_dir: Path) -> dict[str, Any]:
    if not target_dir.exists() or not target_dir.is_dir():
        return {
            "ok": False,
            "error": f"目标作业目录不存在：{target_dir}",
        }

    gitignore_rules = _load_gitignore_rules(target_dir)
    has_gitignore = (target_dir / ".gitignore").exists()
    has_doc = (target_dir / "作业说明.md").exists() or (target_dir / "README.md").exists()
    has_requirements = (target_dir / "requirements.txt").exists()
    env_file_present = (target_dir / ".env").exists()
    env_ignored = _is_env_ignored(gitignore_rules)

    total_files = 0
    naming_issues: list[str] = []
    secret_hits: list[dict[str, Any]] = []
    large_files_block: list[dict[str, Any]] = []
    large_files_warn: list[dict[str, Any]] = []
    python_files: list[dict[str, Any]] = []

    for path in sorted(target_dir.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_dir():
            continue

        rel = path.relative_to(target_dir)
        rel_posix = rel.as_posix()
        ignored = _is_path_ignored_simple(rel_posix, gitignore_rules)

        # 不把已忽略的 .env 计入待提交代码扫描，且绝不输出其内容
        if rel.name in {".env", ".env.local"}:
            continue

        total_files += 1
        name_err = _check_name_valid(rel)
        if name_err and not ignored:
            naming_issues.append(name_err)

        size_bytes = path.stat().st_size
        if not ignored:
            if size_bytes > BLOCK_SIZE_BYTES:
                large_files_block.append({"file": rel_posix, "size_mb": round(size_bytes / 1048576, 2)})
            elif size_bytes > WARN_SIZE_BYTES:
                large_files_warn.append({"file": rel_posix, "size_mb": round(size_bytes / 1048576, 2)})

        if not ignored and (path.suffix.lower() in TEXT_EXTS or path.name == ".env.example"):
            content = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(content.splitlines(), 1):
                for kind, pat in SECRET_PATTERNS:
                    if pat.search(line) and "your-api-key" not in line and "sk-xxxx" not in line:
                        secret_hits.append({"file": rel_posix, "line": lineno, "kind": kind})

        if path.suffix.lower() == ".py" and not ignored:
            python_files.append(_scan_python_ast(path, target_dir))

    blockers: list[str] = []
    warnings: list[str] = []

    if env_file_present and not env_ignored:
        blockers.append("目录内存在 .env 但 .gitignore 未忽略 .env（高风险密钥泄漏）")
    if secret_hits:
        blockers.append(f"在非忽略文本中检测到 {len(secret_hits)} 处疑似真实密钥")
    if naming_issues:
        blockers.append(f"存在 {len(naming_issues)} 处文件名规范问题（空格或非法符号）")
    if large_files_block:
        blockers.append(f"存在 {len(large_files_block)} 个超过 10 MB 的未忽略大文件")
    if not python_files:
        blockers.append("未找到任何 .py 源代码文件")
    if any(pf["parse_error"] for pf in python_files):
        blockers.append("存在 Python 语法解析失败的文件")

    if not has_doc:
        warnings.append("缺少 作业说明.md（或 README.md）")
    if not has_gitignore:
        warnings.append("缺少 .gitignore（容易误提交 __pycache__ 或本地缓存）")
    if not has_requirements:
        warnings.append("缺少 requirements.txt 依赖清单")
    if large_files_warn:
        warnings.append(f"存在 {len(large_files_warn)} 个 2~10 MB 文件，建议确认是否需随库提交")

    if blockers:
        verdict = "阻断"
    elif warnings:
        verdict = "有条件通过"
    else:
        verdict = "通过"

    return {
        "ok": True,
        "target": target_dir.name,
        "verdict": verdict,
        "summary": {
            "total_files": total_files,
            "python_file_count": len(python_files),
            "total_python_lines": sum(p["lines"] for p in python_files),
            "has_doc": has_doc,
            "has_gitignore": has_gitignore,
            "has_requirements": has_requirements,
            "env_file_present": env_file_present,
            "env_ignored": env_ignored,
        },
        "blockers": blockers,
        "warnings": warnings,
        "naming_issues": naming_issues,
        "secret_hits": secret_hits,
        "large_files_block": large_files_block,
        "large_files_warn": large_files_warn,
        "python_modules": python_files,
    }


def format_report(data: dict[str, Any]) -> str:
    if not data.get("ok"):
        return f"审计失败：{data.get('error', '未知错误')}"

    s = data["summary"]
    lines = [
        f"=== 自动化红线体检结果：{data['target']} ===",
        f"初判结论：{data['verdict']}",
        (
            f"文件概览：可提交文件 {s['total_files']} 个 | Python 文件 {s['python_file_count']} 个"
            f"（共 {s['total_python_lines']} 行）"
        ),
        (
            f"交付件核查：作业说明={'有' if s['has_doc'] else '缺'} | "
            f".gitignore={'有' if s['has_gitignore'] else '缺'} | "
            f"requirements.txt={'有' if s['has_requirements'] else '缺'} | "
            f"本地.env={'存在且已忽略' if (s['env_file_present'] and s['env_ignored']) else ('存在但未忽略!' if s['env_file_present'] else '无')}"
        ),
    ]

    if data["blockers"]:
        lines.append("\n[阻断项 BLOCK]")
        for b in data["blockers"]:
            lines.append(f"  - {b}")
    else:
        lines.append("\n[阻断项 BLOCK] 无")

    if data["warnings"]:
        lines.append("[建议项 WARN]")
        for w in data["warnings"]:
            lines.append(f"  - {w}")
    else:
        lines.append("[建议项 WARN] 无")

    if data["naming_issues"]:
        lines.append("命名明细：" + "；".join(data["naming_issues"][:5]))
    if data["secret_hits"]:
        lines.append("密钥命中：" + "；".join(
            f"{h['file']}:{h['line']}({h['kind']})" for h in data["secret_hits"][:5]
        ))
    if data["large_files_block"] or data["large_files_warn"]:
        all_large = data["large_files_block"] + data["large_files_warn"]
        lines.append("大文件明细：" + "；".join(f"{x['file']}({x['size_mb']}MB)" for x in all_large[:5]))

    lines.append("\n[Python 模块 AST 摘要]")
    for mod in data["python_modules"]:
        cls_str = ", ".join(
            f"{c['name']}({','.join(c['methods'])})" if c["methods"] else c["name"]
            for c in mod["classes"]
        )
        fn_str = ", ".join(mod["functions"][:8])
        parts = []
        if cls_str:
            parts.append(f"类: {cls_str}")
        if fn_str:
            parts.append(f"函数: {fn_str}")
        if mod["parse_error"]:
            parts.append(f"语法错误: {mod['parse_error']}")
        doc_part = f" — {mod['doc']}" if mod["doc"] else ""
        detail = f" | {' ; '.join(parts)}" if parts else ""
        lines.append(f"  - {mod['file']} ({mod['lines']}行){doc_part}{detail}")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="每周 AI 作业提交前自动化红线体检脚本")
    parser.add_argument("week", nargs="?", help="目标周次名称，如 week10 / week09")
    parser.add_argument("--target-dir", help="直接指定目录绝对路径（测试用）")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    args = parser.parse_args()

    if args.target_dir:
        target = Path(args.target_dir).resolve()
    elif args.week:
        week_name = args.week.strip().strip("/\\")
        if not re.fullmatch(r"week\d{2}", week_name):
            print(f"参数错误：周次名称必须形如 week09 / week10，实际收到 '{week_name}'", file=sys.stderr)
            return 2
        target = (OWNER_ROOT / week_name).resolve()
        if OWNER_ROOT not in target.parents:
            print("安全错误：禁止访问个人目录之外的路径", file=sys.stderr)
            return 2
    else:
        print("请传入周次名称，例如：python audit_homework.py week10", file=sys.stderr)
        return 2

    data = audit_directory(target)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(format_report(data))
    return 0 if data.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
