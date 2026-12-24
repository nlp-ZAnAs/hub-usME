#!/usr/bin/env python3
"""Validate a Markdown conversion against the source .pptx (stdlib only)."""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_pptx import load_pptx  # noqa: E402

DECOR_PLACEHOLDERS = {"sldNum", "ftr", "dt", "hdr"}
DEFAULT_IGNORE = [r"^\s*\d{1,2}\s*[·・]\s*"]


def norm(text):
    text = re.sub(r"[①-⑳]", "", text)
    return re.sub(r"[^\w\u4e00-\u9fff]", "", text).lower()


def source_lines(data):
    """Yield (slide_no, raw_line). Decor placeholders are skipped here."""
    lines = []

    def add(slide, text):
        for line in text.split("\n"):
            line = line.strip()
            if line:
                lines.append((slide, line))

    for slide in data["slides"]:
        n = slide["number"]
        for note in slide.get("notes", []):
            add(n, note)
        for sh in slide.get("shapes", []):
            kind = sh.get("kind")
            if kind in ("text", "connector"):
                if sh.get("placeholder") in DECOR_PLACEHOLDERS:
                    continue
                for p in sh.get("paragraphs", []):
                    add(n, p.get("text", ""))
            elif kind == "table":
                for row in sh.get("rows", []):
                    for cell in row:
                        add(n, cell)
            elif kind == "chart":
                for text in sh.get("chart_text", []):
                    add(n, text)
            elif kind == "graphic":
                add(n, sh.get("text", ""))
    return lines


def check_table_columns(md, in_code):
    mismatches = []
    prev_cols = None
    for lineno, line in enumerate(md.splitlines(), 1):
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            prev_cols = None
            continue
        if in_code:
            continue
        if s.startswith("|") and s.endswith("|"):
            cols = len(re.findall(r"(?<!\\)\|", s)) - 1
            if prev_cols is not None and cols != prev_cols:
                mismatches.append((lineno, prev_cols, cols))
            prev_cols = cols
        else:
            prev_cols = None
    return mismatches


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pptx")
    ap.add_argument("md")
    ap.add_argument("--report", help="详细报告写入这个 UTF-8 文件")
    ap.add_argument("--ignore", action="append", default=[],
                    help="追加要忽略的装饰行正则（可多次）")
    ap.add_argument("--allow-images", action="store_true",
                    help="允许 md 中出现图片引用")
    args = ap.parse_args(argv)
    try:
        data = load_pptx(args.pptx)
        md = Path(args.md).read_text(encoding="utf-8-sig")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    n = data["slide_count"]
    markers = [int(x) for x in re.findall(r"<!--\s*slide\s+(\d+)\s*-->", md)]
    marker_ok = markers == list(range(1, n + 1))
    image_refs = len(re.findall(r"!\[", md))
    fence_lines = [line for line in md.splitlines() if line.strip().startswith("```")]
    fences_balanced = len(fence_lines) % 2 == 0
    table_mismatches = check_table_columns(md, False)

    ignore_res = [re.compile(p) for p in DEFAULT_IGNORE + args.ignore]
    lines = source_lines(data)
    by_norm = defaultdict(set)
    for slide_no, line in lines:
        key = norm(line)
        if key:
            by_norm[key].add(slide_no)
    threshold = max(2, math.ceil(0.5 * n)) if n > 1 else 2
    repeated = {k for k, slides in by_norm.items() if len(slides) >= threshold}

    norm_md = norm(md)
    missing = []
    for slide_no, line in lines:
        if any(rx.search(line) for rx in ignore_res):
            continue
        key = norm(line)
        if not key or key in repeated:
            continue
        if key not in norm_md:
            missing.append((slide_no, line))

    problems = []
    if not marker_ok:
        problems.append(
            f"slide markers: expected 1..{n}, got {len(markers)} "
            f"missing={sorted(set(range(1, n + 1)) - set(markers))} "
            f"duplicates={sorted({x for x in markers if markers.count(x) > 1})}"
        )
    if image_refs and not args.allow_images:
        problems.append(f"image references: {image_refs} (expected 0)")
    if not fences_balanced:
        problems.append(f"code fences: {len(fence_lines)} (unbalanced)")
    if table_mismatches:
        problems.append(
            "table columns: " + ", ".join(
                f"line {ln}: {a}->{b}" for ln, a, b in table_mismatches[:10]
            )
        )
    if missing:
        problems.append(f"missing source lines: {len(missing)}")

    status = "PASS" if not problems else "FAIL"
    report_lines = [
        f"status: {status}",
        f"slides: {n}",
        f"slide markers: {len(markers)} (expected {n}, ordered={marker_ok})",
        f"image references: {image_refs}",
        f"code fence lines: {len(fence_lines)} (balanced={fences_balanced})",
        f"table column mismatches: {len(table_mismatches)}",
        f"missing source lines: {len(missing)}",
    ]
    if problems:
        report_lines += ["", "PROBLEMS:"] + [f"- {p}" for p in problems]
    if missing:
        report_lines += ["", "MISSING (slide: text):"]
        report_lines += [f"- slide {s}: {line}" for s, line in missing]
    report = "\n".join(report_lines) + "\n"
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    print(
        f"{status}: slides={n} missing={len(missing)} markers={len(markers)}/{n} "
        f"images={image_refs} table_mismatches={len(table_mismatches)} "
        f"fences_balanced={fences_balanced}"
    )
    if missing:
        print("missing slides: " + ", ".join(str(x) for x in sorted({s for s, _ in missing})))
    if not args.report and problems:
        print("rerun with --report PATH to see details")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
