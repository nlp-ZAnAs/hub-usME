# -*- coding: utf-8 -*-
"""
Harness 暴露给模型的工具集：
  - 技能渐进式加载工具：load_skill / read_skill_reference / run_skill_script
  - 只读工作区检查工具：list_homework_weeks / read_homework_file（严格限定在 黎如祥/ 内，严禁读 .env）
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from skills import registry as skill_registry

# 定位到 黎如祥/ 目录（tools/ -> week11/ -> 黎如祥/）
OWNER_ROOT = Path(__file__).resolve().parents[2]
BLOCKED_FILENAMES = {".env", ".env.local", ".env.prod", ".env.secret"}
BLOCKED_SUFFIXES = {".key", ".pem", ".pfx", ".p12", ".pt", ".pth", ".bin", ".safetensors", ".png", ".jpg"}


def load_skill(skill_name: str) -> dict[str, Any]:
    """Level 2：按需展开指定技能的 SKILL.md 完整流程与红线。"""
    t0 = time.perf_counter()
    body = skill_registry.load_body(skill_name)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    if not body:
        avail = ", ".join(s["name"] for s in skill_registry.list_skills()) or "无"
        return {
            "ok": False,
            "content": f"加载技能失败：未找到名为 '{skill_name}' 的技能。当前可用技能：{avail}。",
            "error_type": "empty",
            "latency_ms": latency_ms,
            "data": None,
        }
    return {
        "ok": True,
        "content": f"【技能正文已加载（Level 2）：{skill_name}】\n\n{body}",
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {"skill_name": skill_name, "tokens": skill_registry.estimate_tokens(body)},
    }


def read_skill_reference(skill_name: str, filename: str) -> dict[str, Any]:
    """Level 3：按需读取技能 references/ 下的细则或检查表文档。"""
    t0 = time.perf_counter()
    ok, text = skill_registry.read_reference(skill_name, filename)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    if not ok:
        return {
            "ok": False,
            "content": f"读取引用文档失败：{text}",
            "error_type": "exec_error",
            "latency_ms": latency_ms,
            "data": None,
        }
    return {
        "ok": True,
        "content": f"【技能引用文档（Level 3）：{skill_name}/references/{filename}】\n\n{text}",
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {
            "skill_name": skill_name,
            "filename": filename,
            "tokens": skill_registry.estimate_tokens(text),
        },
    }


def run_skill_script(
    skill_name: str,
    script_name: str,
    args: list[str] | None = None,
) -> dict[str, Any]:
    """Level 3：在隔离只读参数约束下执行技能配套 scripts/*.py 自动化脚本。"""
    t0 = time.perf_counter()
    ok, resolved = skill_registry.resolve_script(skill_name, script_name)
    if not ok:
        return {
            "ok": False,
            "content": f"执行技能脚本失败：{resolved}",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    script_path = resolved
    safe_args = [str(a) for a in (args or [])]
    if any(a.startswith("--target-dir") for a in safe_args):
        return {
            "ok": False,
            "content": "安全限制：通过 Agent 调用审计脚本时仅允许传入周次名（如 ['week10']），禁止自定义绝对路径。",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    cmd = [sys.executable, str(script_path), *safe_args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            cwd=str(script_path.parent),
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "content": f"脚本 {script_name} 执行超时（>15s）。",
            "error_type": "timeout",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "content": f"脚本启动异常：{type(e).__name__}: {e}",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    latency_ms = int((time.perf_counter() - t0) * 1000)
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0:
        msg = stderr or stdout or f"退出码 {proc.returncode}"
        return {
            "ok": False,
            "content": f"脚本 {script_name} 执行失败（exit={proc.returncode}）：\n{msg[:2000]}",
            "error_type": "exec_error",
            "latency_ms": latency_ms,
            "data": {"returncode": proc.returncode},
        }

    output = stdout[:4500] + ("\n……（输出过长已截断）" if len(stdout) > 4500 else "")
    return {
        "ok": True,
        "content": output or "（脚本执行成功，无输出）",
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {"skill_name": skill_name, "script_name": script_name, "args": safe_args},
    }


def list_homework_weeks() -> dict[str, Any]:
    """列出 黎如祥/ 目录下所有已存在的周次作业文件夹及顶层文件数。"""
    t0 = time.perf_counter()
    weeks = []
    if OWNER_ROOT.exists():
        for p in sorted(OWNER_ROOT.iterdir()):
            if p.is_dir() and re.fullmatch(r"week\d{2}", p.name):
                top_items = [x.name for x in sorted(p.iterdir()) if x.name not in {"__pycache__", ".env"}]
                weeks.append({"week": p.name, "top_items": top_items[:12]})

    latency_ms = int((time.perf_counter() - t0) * 1000)
    if not weeks:
        return {
            "ok": False,
            "content": "未在个人目录下发现任何 weekXX 作业文件夹。",
            "error_type": "empty",
            "latency_ms": latency_ms,
            "data": None,
        }

    lines = [f"当前个人目录下共有 {len(weeks)} 个周次作业："]
    for w in weeks:
        lines.append(f"- {w['week']}：{', '.join(w['top_items'])}")
    return {
        "ok": True,
        "content": "\n".join(lines),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {"weeks": weeks},
    }


def read_homework_file(
    week: str,
    rel_path: str,
    start_line: int = 1,
    end_line: int = 120,
) -> dict[str, Any]:
    """只读查看 黎如祥/weekXX 下的源码或文档片段（严禁越界与读取 .env/权重）。"""
    t0 = time.perf_counter()
    week_name = (week or "").strip().strip("/\\")
    if not re.fullmatch(r"week\d{2}", week_name):
        return {
            "ok": False,
            "content": f"参数错误：week 必须形如 'week10'，实际收到 '{week}'。",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    week_dir = (OWNER_ROOT / week_name).resolve()
    target = (week_dir / (rel_path or "")).resolve()
    if week_dir not in target.parents or not target.is_file():
        return {
            "ok": False,
            "content": f"读取失败：在 {week_name}/ 内未找到文件 '{rel_path}'（禁止越界读取其他目录）。",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    if target.name.lower() in BLOCKED_FILENAMES or target.suffix.lower() in BLOCKED_SUFFIXES:
        return {
            "ok": False,
            "content": (
                f"安全拦截：禁止读取敏感配置文件或二进制权重文件 '{target.name}'，"
                "防止 API Key 泄漏或无效字节撑爆上下文。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    s_line = max(1, int(start_line or 1))
    e_line = max(s_line, min(int(end_line or (s_line + 119)), s_line + 179))

    all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    selected = all_lines[s_line - 1 : e_line]
    numbered = [f"{i:>4}: {line}" for i, line in enumerate(selected, start=s_line)]
    body = "\n".join(numbered)
    if len(body) > 4500:
        body = body[:4500] + "\n……（内容过长已截断）"

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "ok": True,
        "content": (
            f"文件：{week_name}/{target.relative_to(week_dir).as_posix()} "
            f"（显示第 {s_line}-{min(e_line, len(all_lines))} 行 / 共 {len(all_lines)} 行）\n"
            f"{body}"
        ),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {
            "week": week_name,
            "rel_path": target.relative_to(week_dir).as_posix(),
            "total_lines": len(all_lines),
        },
    }
