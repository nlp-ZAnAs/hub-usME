#!/usr/bin/env python3
"""Dump a .pptx to text: one block per slide, including tables.

Usage:
    python dump_pptx.py deck.pptx
    python dump_pptx.py deck.pptx --pages 1,3,5-7
    python dump_pptx.py deck.pptx --out slides.txt

Requires python-pptx. In DSH, call load_workspace_dependencies first and use
the Python it returns (it bundles python-pptx); do not pip install.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_pages(spec: str | None, total: int) -> list[int]:
    if not spec:
        return list(range(1, total + 1))
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a), int(b)
            pages.extend(range(start, end + 1))
        else:
            pages.append(int(part))
    return [p for p in pages if 1 <= p <= total]


def walk_shapes(shapes):
    for shape in shapes:
        yield shape
        sub = getattr(shape, "shapes", None)
        if sub is not None:
            yield from walk_shapes(sub)


def dump(path: Path, pages_spec: str | None) -> str:
    from pptx import Presentation  # imported lazily for a clear error message

    prs = Presentation(str(path))
    slides = list(prs.slides)
    pages = parse_pages(pages_spec, len(slides))
    out: list[str] = [f"# {path.name}: {len(slides)} slide(s)"]
    for idx in pages:
        slide = slides[idx - 1]
        out.append("")
        out.append(f"===== slide {idx} =====")
        for shape in walk_shapes(slide.shapes):
            if getattr(shape, "has_table", False) and shape.has_table:
                table = shape.table
                out.append(f"[TABLE {len(table.rows)}x{len(table.columns)}]")
                for row in table.rows:
                    cells = [c.text.replace("\n", " / ").strip() for c in row.cells]
                    out.append(" | ".join(cells))
                continue
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    out.append(text)
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pptx", help="path to the .pptx file")
    ap.add_argument("--pages", help="1-based page selection, e.g. 1,3,5-7 (default: all)")
    ap.add_argument("--out", help="write to this UTF-8 file instead of stdout")
    args = ap.parse_args()

    src = Path(args.pptx)
    if not src.is_file():
        print(f"not found: {src}", file=sys.stderr)
        return 2
    try:
        text = dump(src, args.pages)
    except ImportError:
        print(
            "python-pptx is not installed in this interpreter.\n"
            "In DSH: call load_workspace_dependencies and run this script with the Python it returns.\n"
            "Elsewhere: install python-pptx in the environment you use for slides.",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:  # noqa: BLE001 - report a readable failure
        print(f"failed to read {src}: {exc}", file=sys.stderr)
        return 1

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out} ({len(text)} chars)")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        try:
            print(text)
        except BrokenPipeError:
            # Piping into `Select-Object -First N` / `head` closes stdout early;
            # that is not a failure of this script.
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
