#!/usr/bin/env python3
"""Verify a weekly knowledge index note against its workspace.

Checks:
  * frontmatter (week / theme / updated) and file naming
  * relative markdown links resolve
  * markdown tables have consistent column counts
  * K01..Kn numbering is continuous and every cited K is defined
  * P## references stay within the main deck's slide count
  * file:line references exist and the line number is within range
  * sections 0-10 are present
  * 00-总索引.md contains an entry for this note

Usage:
    python verify_index.py --note "知识索引/week11-记忆与技能.md"
    python verify_index.py --note ... --root . --skip-total

Pure standard library; exit code 0 = pass, 1 = failures, 2 = usage error.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote

LINK_RE = re.compile(r"\]\(([^)]+)\)")
P_RE = re.compile(r"(?<![A-Za-z0-9_])P(\d{1,2})(?![0-9])")
K_DEF_RE = re.compile(r"^\|\s*K(\d+)\s*\|", re.M)
K_REF_RE = re.compile(r"(?<![A-Za-z0-9_])K(\d+)(?![0-9A-Za-z])")
PY_REF_RE = re.compile(
    r"((?:[A-Za-z0-9_\-]+/)*[A-Za-z_][\w\-]*\.py):"
    r"(\d+(?:\s*[,，]\s*\d+|\s*[–—-]\s*\d+)*)"
)
SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
SKIP_PARTS = {"__pycache__", ".git", "node_modules", "data", "outputs"}


class Report:
    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def ok(self, msg: str) -> None:
        print(f"[ OK ] {msg}")

    def fail(self, msg: str) -> None:
        print(f"[FAIL] {msg}")
        self.failures += 1

    def warn(self, msg: str) -> None:
        print(f"[WARN] {msg}")
        self.warnings += 1


def parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    data: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" not in line or line.startswith((" ", "\t", "-")):
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        data[key.strip()] = value
    return data


def infer_root(note: Path) -> Path:
    for parent in [note.parent, *note.parent.parents]:
        if parent.name == "知识索引":
            return parent.parent
    return Path.cwd()


def find_week_dirs(root: Path, week: int, theme: str) -> list[Path]:
    names = {str(week), f"{week:02d}"}
    out: list[Path] = []
    if not root.is_dir():
        return out
    for path in root.iterdir():
        if not path.is_dir():
            continue
        for name in names:
            if path.name == f"week{name}" or path.name.startswith(f"week{name}-"):
                out.append(path)
                break
    exact = [p for p in out if p.name == f"week{week}-{theme}"]
    lecture = exact or [p for p in out if "-" in p.name]
    return lecture or out


def count_slides(pptx: Path) -> int:
    with zipfile.ZipFile(pptx) as zf:
        return sum(
            1 for name in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
        )


def check_links(note: Path, text: str, rep: Report) -> None:
    checked = 0
    missing: list[str] = []
    for match in LINK_RE.finditer(text):
        target = match.group(1).strip()
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1].strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        if "://" in target:
            continue
        target = unquote(target.split("#", 1)[0])
        if not target:
            continue
        checked += 1
        if not (note.parent / target).exists():
            missing.append(target)
    for target in missing:
        rep.fail(f"broken link: {target}")
    if not missing:
        rep.ok(f"links: {checked} checked, 0 missing")


def check_tables(text: str, rep: Report) -> None:
    lines = text.splitlines()
    tables = 0
    problems: list[str] = []
    i = 0
    while i < len(lines) - 1:
        if lines[i].lstrip().startswith("|") and SEP_RE.match(lines[i + 1]):
            tables += 1
            expected = lines[i].count("|")
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                actual = lines[j].count("|")
                if actual != expected:
                    problems.append(f"line {j + 1}: {actual} pipes, expected {expected}")
                j += 1
            i = j
        else:
            i += 1
    for problem in problems:
        rep.fail(f"table shape: {problem}")
    if not problems:
        rep.ok(f"tables: {tables} checked, all rows aligned")


def check_k_points(text: str, rep: Report) -> None:
    defs = sorted({int(x) for x in K_DEF_RE.findall(text)})
    if not defs:
        rep.fail("K points: no knowledge-point rows (| K01 | ... |) found")
        return
    expected = list(range(1, max(defs) + 1))
    if defs != expected:
        missing = sorted(set(expected) - set(defs))
        rep.fail(f"K numbering: not continuous from K01 (missing {missing[:10]})")
        return
    refs = {int(x) for x in K_REF_RE.findall(text)}
    undefined = sorted(refs - set(defs))
    for k in undefined:
        rep.fail(f"K reference has no definition: K{k:02d}")
    if not undefined:
        rep.ok(f"K points: {len(defs)} (K01–K{max(defs):02d}), every cited K defined")


def check_slides(
    text: str, root: Path, week: int, theme: str, rep: Report
) -> None:
    dirs = find_week_dirs(root, week, theme)
    decks: list[Path] = []
    for d in dirs:
        decks.extend(p for p in d.rglob("*.pptx") if "~$" not in p.name)
    decks = sorted(set(decks))
    p_refs = sorted({int(x) for x in P_RE.findall(text)})
    if not decks:
        if p_refs:
            rep.warn("slides: no .pptx found in week folders; P## references were not checked")
        else:
            rep.ok("slides: no .pptx and no P## references")
        return
    counts = []
    for deck in decks:
        try:
            counts.append((deck, count_slides(deck)))
        except Exception as exc:  # noqa: BLE001
            rep.warn(f"slides: cannot read {deck.name}: {exc}")
    if not counts:
        return
    max_slides = max(c for _, c in counts)
    label = ", ".join(f"{deck.name}={count}" for deck, count in counts)
    if not p_refs:
        rep.warn(f"slides: no P## references in the note (found decks: {label})")
        return
    over = [p for p in p_refs if p < 1 or p > max_slides]
    for p in over:
        rep.fail(f"P{p:02d} is out of range for the deck(s): {label}")
    if not over:
        rep.ok(f"slides: P refs 1..{max(p_refs)} all within slide count ({label})")


def collect_py_files(dirs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        base = d / "code" if (d / "code").is_dir() else d
        for p in base.rglob("*.py"):
            if any(part in SKIP_PARTS for part in p.parts):
                continue
            files.append(p)
    return sorted(set(files))


def resolve_py(ref: str, files: list[Path]) -> list[Path]:
    ref = ref.replace("\\", "/").lstrip("./")
    exact = [p for p in files if p.as_posix().endswith("/" + ref)]
    if exact:
        return exact
    name = ref.rsplit("/", 1)[-1]
    return [p for p in files if p.name == name]


def check_code_refs(text: str, root: Path, week: int, theme: str, rep: Report) -> None:
    files = collect_py_files(find_week_dirs(root, week, theme))
    checked = 0
    missing: list[str] = []
    ambiguous: list[str] = []
    out_of_range: list[str] = []
    for match in PY_REF_RE.finditer(text):
        ref, spec = match.group(1), match.group(2)
        candidates = resolve_py(ref, files)
        if not candidates:
            if ref not in missing:
                missing.append(ref)
            continue
        if len(candidates) > 1:
            if ref not in ambiguous:
                ambiguous.append(ref)
            continue
        source = candidates[0]
        try:
            line_count = len(source.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            if ref not in missing:
                missing.append(ref)
            continue
        for number in (int(x) for x in re.findall(r"\d+", spec)):
            checked += 1
            if number < 1 or number > line_count:
                out_of_range.append(f"{ref}:{number} (file has {line_count} lines)")
    for ref in missing:
        rep.fail(f"code ref: file not found under week folder: {ref}")
    for ref in ambiguous:
        rep.fail(f"code ref: ambiguous basename, write a relative path: {ref}")
    for problem in out_of_range:
        rep.fail(f"code ref: line out of range: {problem}")
    if not missing and not ambiguous and not out_of_range:
        rep.ok(f"code refs: {checked} line references checked, 0 problems")


def check_sections(text: str, rep: Report) -> None:
    present = {int(x) for x in re.findall(r"^##\s+(\d+)\.", text, re.M)}
    missing = sorted(set(range(0, 11)) - present)
    if missing:
        rep.fail(f"sections: missing required section number(s) {missing} (need ## 0. .. ## 10.)")
    else:
        rep.ok("sections: 0–10 all present")


def check_total_index(note: Path, root: Path, rep: Report) -> None:
    total = root / "知识索引" / "00-总索引.md"
    if not total.is_file():
        rep.fail(f"total index not found: {total}")
        return
    if note.name in total.read_text(encoding="utf-8", errors="replace"):
        rep.ok("total index: entry for this note found")
    else:
        rep.fail(f"total index: no entry for {note.name} in {total.name}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify a weekly knowledge-index note.")
    ap.add_argument("--note", required=True, help="path to the index note (e.g. 知识索引/week11-记忆与技能.md)")
    ap.add_argument("--root", default=None, help="workspace root (default: inferred from the note path)")
    ap.add_argument("--skip-total", action="store_true", help="skip the 00-总索引.md entry check")
    args = ap.parse_args()

    note = Path(args.note)
    if not note.is_absolute():
        note = Path.cwd() / note
    note = note.resolve()
    if not note.is_file():
        print(f"[FAIL] note not found: {note}")
        return 2
    root = Path(args.root).resolve() if args.root else infer_root(note)
    text = note.read_text(encoding="utf-8")
    rep = Report()
    print(f"verify {note}")

    fm = parse_frontmatter(text)
    week_raw = fm.get("week", "")
    theme = fm.get("theme", "")
    updated = fm.get("updated", "")
    week: int | None = None
    if not week_raw:
        rep.fail("frontmatter: missing 'week'")
    else:
        try:
            week = int(week_raw)
        except ValueError:
            rep.fail(f"frontmatter: week is not an integer: {week_raw!r}")
    if not theme:
        rep.fail("frontmatter: missing 'theme'")
    if not updated:
        rep.fail("frontmatter: missing 'updated'")
    elif not re.fullmatch(r"\d{4}-\d{2}-\d{2}", updated):
        rep.warn(f"frontmatter: updated is not YYYY-MM-DD: {updated!r}")
    name_match = re.match(r"week(\d+)-(.+)\.md$", note.name)
    if not name_match:
        rep.fail(f"file name: expected weekNN-主题.md, got {note.name}")
    elif week is not None and int(name_match.group(1)) != week:
        rep.fail(f"file name: {note.name} does not match frontmatter week={week}")
    elif theme and name_match.group(2) != theme:
        rep.fail(f"file name: {note.name} does not match frontmatter theme={theme!r}")
    if week is not None:
        rep.ok(f"frontmatter: week={week} theme={theme} updated={updated or '(missing)'}")

    check_links(note, text, rep)
    check_tables(text, rep)
    check_k_points(text, rep)
    check_sections(text, rep)
    if week is not None:
        check_slides(text, root, week, theme, rep)
        check_code_refs(text, root, week, theme, rep)
    if not args.skip_total:
        check_total_index(note, root, rep)

    print()
    if rep.failures:
        print(f"FAILED: {rep.failures} failure(s), {rep.warnings} warning(s)")
        return 1
    print(f"OK: all checks passed ({rep.warnings} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
