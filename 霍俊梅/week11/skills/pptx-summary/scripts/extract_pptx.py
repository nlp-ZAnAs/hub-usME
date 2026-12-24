"""从 .pptx 提取文字（按幻灯片顺序），只用标准库，不依赖 python-pptx。

用法：
    python extract_pptx.py <file.pptx> [--out txt]
"""

import argparse
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _texts(xml_bytes: bytes) -> list[str]:
    root = ET.fromstring(xml_bytes)
    out = []
    for p in root.iter(A_NS + "p"):
        text = "".join(t.text or "" for t in p.iter(A_NS + "t"))
        if text.strip():
            out.append(text)
    return out


def _number(name: str) -> int:
    return int(re.search(r"(\d+)", name).group(1))


def extract(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"文件不存在: {path}")
    if path.name.startswith("~$"):
        raise SystemExit(f"这是 Office 临时锁文件，不是真正的 pptx: {path}")
    if path.suffix.lower() != ".pptx":
        raise SystemExit(f"只支持 .pptx（旧版 .ppt 请先用 PowerPoint/Keynote 另存为 .pptx）: {path}")

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        slide_names = sorted(
            (n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=_number,
        )
        if not slide_names:
            raise SystemExit(f"没有找到幻灯片: {path}")

        chunks = [f"幻灯片总数: {len(slide_names)}"]
        for n in slide_names:
            num = _number(n)
            chunks.append(f"\n===== Slide {num} =====")
            chunks.extend(_texts(z.read(n)))
            note_name = f"ppt/notesSlides/notesSlide{num}.xml"
            if note_name in names:
                notes = [t for t in _texts(z.read(note_name)) if not t.strip().isdigit()]
                if notes:
                    chunks.append("--- notes ---")
                    chunks.extend(notes)

        chart_names = sorted(
            (n for n in names if re.fullmatch(r"ppt/charts/chart\d+\.xml", n)),
            key=_number,
        )
        if chart_names:
            chunks.append("\n===== Charts =====")
            for n in chart_names:
                chunks.append(f"--- {n} ---")
                chunks.extend(_texts(z.read(n)))

    return "\n".join(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="提取 pptx 文字")
    parser.add_argument("path", help="ppt(x) 文件路径")
    parser.add_argument("--out", help="输出到文件；不传则打印到 stdout")
    args = parser.parse_args()

    text = extract(Path(args.path))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"已写入 {args.out}（{len(text)} 字符）")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
