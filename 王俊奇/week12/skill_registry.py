"""Skill 注册表：扫描 skills/ 下的 SKILL.md，解析 frontmatter。"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from config import PROJECT_DIR, SKILLS_DIR
from console import emit

# 一个 skill 目录下可能出现的资源目录
RESOURCE_DIRS = ("scripts", "references", "assets", "data")

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
# YAML 折叠块/字面块指示符：> >- >+ | |- |+ ，它们本身不是内容
BLOCK_SCALAR_RE = re.compile(r"^[>|][+-]?$")


@dataclass
class Skill:
    name: str
    description: str
    base_dir: Path
    skill_md: Path
    resources: list[str] = field(default_factory=list)
    body: str = ""


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析 SKILL.md 的 YAML frontmatter，返回 (元数据, 正文)。

    只处理 `key: value` 与缩进续行（含 `>-` 折叠块），不依赖 PyYAML。
    """
    match = FRONTMATTER_RE.match(text)
    if not match:
        raise ValueError("文件开头缺少 YAML frontmatter")

    meta: dict[str, str] = {}
    key: str | None = None
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        kv = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", raw_line)
        if kv:
            key = kv.group(1)
            value = kv.group(2).strip()
            # 块指示符只是标记，真正的值在后续缩进行
            meta[key] = "" if BLOCK_SCALAR_RE.match(value) else value
        elif key and raw_line.startswith((" ", "\t")):
            # 折叠块或续行，拼接到上一个 key
            meta[key] = f"{meta[key]} {line}".strip()
    return meta, text[match.end():].lstrip("\n")


def load_skills() -> dict[str, Skill]:
    """扫描 skills/ 下的一级子目录，注册所有含 SKILL.md 的 skill"""
    skills: dict[str, Skill] = {}
    if not SKILLS_DIR.is_dir():
        return skills

    for entry in sorted(SKILLS_DIR.iterdir()):
        if not entry.is_dir():
            continue
        skill_md = entry / "SKILL.md"
        if not skill_md.is_file():
            continue
        try:
            meta, body = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
        except ValueError as exc:
            emit(f"[warn] 跳过 {entry.name}：{exc}")
            continue

        skills[entry.name] = Skill(
            name=meta.get("name") or entry.name,
            description=meta.get("description", ""),
            base_dir=entry,
            skill_md=skill_md,
            resources=[d for d in RESOURCE_DIRS if (entry / d).is_dir()],
            body=body,
        )
    return skills


def render_body(skill: Skill) -> str:
    """把 SKILL.md 正文里的占位符替换为真实路径（统一输出正斜杠）"""
    text = skill.body
    for token, value in (
        ("{baseDir}", skill.base_dir.as_posix()),
        ("{projectDir}", PROJECT_DIR.as_posix()),
    ):
        text = text.replace(token, value)
    return text


def describe(skill: Skill) -> str:
    """生成 skill 的资源清单，随正文一起交给模型"""
    resources = "、".join(skill.resources) if skill.resources else "无"
    return (
        f"skill: {skill.name}\n"
        f"baseDir: {skill.base_dir.as_posix()}\n"
        f"资源目录: {resources}"
    )
