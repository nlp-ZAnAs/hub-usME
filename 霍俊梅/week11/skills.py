"""Skills 加载：扫描 skills/<name>/SKILL.md，把索引放进 system prompt。

渐进披露：system prompt 只放 name + description（便宜），
模型需要时调用 load_skill(name) 工具拿到完整说明后再照做。
"""

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from tools.base import ToolResult

SKILL_FILENAME = "SKILL.md"


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    body: str


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析 --- 包围的 YAML frontmatter；只支持顶层 `key: value`，够 name/description 用。"""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, parts[2].strip()


def load_skills(skills_dir: str | Path = "skills") -> dict[str, Skill]:
    """扫描目录下所有 */SKILL.md，按 name 排序返回（目录不存在时返回空）。"""
    root = Path(skills_dir)
    if not root.is_dir():
        return {}
    skills: dict[str, Skill] = {}
    for skill_file in sorted(root.glob(f"*/{SKILL_FILENAME}")):
        text = skill_file.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(text)
        name = meta.get("name") or skill_file.parent.name
        skills[name] = Skill(
            name=name,
            description=meta.get("description", ""),
            path=skill_file.parent,
            body=body,
        )
    return skills


def build_system_prompt(skills: dict[str, Skill]) -> str:
    """生成 system prompt：只列索引，不塞正文。"""
    if not skills:
        return ""
    lines = [
        "你可以使用以下 skills。当任务匹配某个 skill 的描述时，"
        "先调用 load_skill(name) 读取完整说明，再按说明执行：",
    ]
    for skill in skills.values():
        lines.append(f"- {skill.name}: {skill.description}")
    return "\n".join(lines)


def load_skill(name: str, skills_dir: str | Path = "skills") -> ToolResult:
    """load_skill 工具的执行层：返回指定 skill 的完整正文。"""
    start = time.perf_counter()
    skills = load_skills(skills_dir)
    skill = skills.get(name)
    if skill is None:
        available = ", ".join(skills) or "无"
        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolResult.failure(
            "load_skill", f"没有名为 {name} 的 skill，可用: {available}", elapsed_ms=elapsed
        )
    content = f"[skill 目录: {skill.path.resolve()}]\n\n{skill.body}"
    elapsed = int((time.perf_counter() - start) * 1000)
    return ToolResult.success("load_skill", content, elapsed_ms=elapsed)


MAX_SCRIPT_OUTPUT = 30000


def run_skill_script(
    name: str,
    script: str,
    args: list[str] | None = None,
    skills_dir: str | Path = "skills",
    timeout: int = 60,
) -> ToolResult:
    """执行某个 skill 自带的脚本（skill 目录下的相对路径，不接受 shell 字符串）。"""
    start = time.perf_counter()

    def _fail(msg: str) -> ToolResult:
        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolResult.failure("run_skill_script", msg, elapsed_ms=elapsed)

    skills = load_skills(skills_dir)
    skill = skills.get(name)
    if skill is None:
        return _fail(f"没有名为 {name} 的 skill，可用: {', '.join(skills) or '无'}")

    skill_dir = skill.path.resolve()
    try:
        script_path = (skill_dir / script).resolve()
    except (OSError, ValueError) as e:
        return _fail(f"脚本路径非法: {e}")
    if not script_path.is_relative_to(skill_dir):
        return _fail(f"脚本必须位于 skill 目录内: {script}")
    if not script_path.is_file():
        return _fail(f"脚本不存在: {script}")

    cmd = [sys.executable, str(script_path), *[str(a) for a in (args or [])]]
    try:
        proc = subprocess.run(
            cmd,
            cwd=skill_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return _fail(f"脚本执行超时（>{timeout}s）: {script}")
    except OSError as e:
        return _fail(f"无法启动脚本: {type(e).__name__}: {e}")

    elapsed = int((time.perf_counter() - start) * 1000)
    output = proc.stdout.strip()
    if proc.returncode != 0:
        detail = "\n".join(x for x in (output, proc.stderr.strip()) if x)
        return ToolResult.failure(
            "run_skill_script", f"脚本退出码 {proc.returncode}: {detail[:MAX_SCRIPT_OUTPUT]}", elapsed_ms=elapsed
        )

    if len(output) > MAX_SCRIPT_OUTPUT:
        output = output[:MAX_SCRIPT_OUTPUT] + f"\n...（已截断，原长 {len(output)} 字符）"
    return ToolResult.success("run_skill_script", output or "（无输出）", elapsed_ms=elapsed)


TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": (
            "加载一个 skill 的完整说明（SKILL.md 正文）。"
            "当用户请求匹配 system prompt 中列出的某个 skill 时，先调用本工具获取说明再执行。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "要加载的 skill 名称，必须是 system prompt 里列出的名字",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
}

RUN_SCRIPT_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_skill_script",
        "description": (
            "执行某个 skill 自带的脚本（如 scripts/extract_pptx.py）。"
            "参数 script 是相对该 skill 目录的路径，args 是传给脚本的命令行参数列表。"
            "标准输出会返回给你；脚本失败时返回退出码与错误信息。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "skill 名称，必须是 system prompt 里列出的名字",
                },
                "script": {
                    "type": "string",
                    "description": "skill 目录下的脚本相对路径，如 scripts/extract_pptx.py",
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "传给脚本的命令行参数（按顺序），如 [\"/path/to/file.pptx\"]",
                },
            },
            "required": ["name", "script"],
            "additionalProperties": False,
        },
    },
}
