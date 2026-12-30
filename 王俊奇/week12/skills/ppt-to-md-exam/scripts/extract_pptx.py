#!/usr/bin/env python3
"""Extract text, tables, notes, chart text, media references and positions
from a .pptx file using only the Python 3 standard library.

No python-pptx, Office, OCR, or external service is required.
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"

DECOR_PLACEHOLDERS = {"sldNum", "ftr", "dt", "hdr"}


def _local(tag):
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _rels(zf, part):
    """Return {rId: {'target': object part, 'type': rel type}} for a part."""
    directory, base = posixpath.split(part)
    relpart = posixpath.join(directory, "_rels", base + ".rels")
    if relpart not in zf.namelist():
        return {}
    root = ET.fromstring(zf.read(relpart))
    out = {}
    for rel in root.findall(REL + "Relationship"):
        rid = rel.get("Id")
        target = rel.get("Target")
        if not rid or not target:
            continue
        if target.startswith("/"):
            target = target.lstrip("/")
        else:
            target = posixpath.normpath(posixpath.join(directory, target))
        out[rid] = {"target": target, "type": rel.get("Type", "")}
    return out


def _slide_parts(zf):
    names = set(zf.namelist())
    pres = ET.fromstring(zf.read("ppt/presentation.xml"))
    prels = _rels(zf, "ppt/presentation.xml")
    parts = []
    for sld in pres.findall(P + "sldIdLst/" + P + "sldId"):
        rid = sld.get(R + "id")
        info = prels.get(rid)
        if info and info["target"] in names:
            parts.append(info["target"])
    if not parts:
        found = []
        for name in names:
            m = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", name)
            if m:
                found.append((int(m.group(1)), name))
        parts = [name for _, name in sorted(found)]
    return parts


def _paragraphs(tx_body):
    if tx_body is None:
        return []
    out = []
    for p in tx_body.findall(A + "p"):
        buf = []
        runs = []
        for child in list(p):
            name = _local(child.tag)
            if name == "r":
                t = child.find(A + "t")
                text = t.text if t is not None and t.text else ""
                rpr = child.find(A + "rPr")
                size = None
                bold = None
                if rpr is not None:
                    raw = rpr.get("sz")
                    if raw:
                        try:
                            size = int(raw) / 100.0
                        except ValueError:
                            size = None
                    bold = rpr.get("b") in ("1", "true")
                buf.append(text)
                runs.append({"text": text, "size": size, "bold": bold})
            elif name == "br":
                buf.append("\n")
                runs.append({"text": "\n"})
            elif name == "fld":
                t = child.find(A + "t")
                text = t.text if t is not None and t.text else ""
                buf.append(text)
                runs.append({"text": text, "field": True})
        ppr = p.find(A + "pPr")
        level = 0
        if ppr is not None:
            try:
                level = int(ppr.get("lvl", "0"))
            except ValueError:
                level = 0
        out.append({"text": "".join(buf), "level": level, "runs": runs})
    return out


def _xfrm(el):
    if el is None:
        return None
    off = el.find(A + "off")
    ext = el.find(A + "ext")
    ch_off = el.find(A + "chOff")
    ch_ext = el.find(A + "chExt")

    def num(node, attr):
        if node is None:
            return None
        try:
            return float(node.get(attr))
        except (TypeError, ValueError):
            return None

    return {
        "x": num(off, "x"),
        "y": num(off, "y"),
        "cx": num(ext, "cx"),
        "cy": num(ext, "cy"),
        "chx": num(ch_off, "x"),
        "chy": num(ch_off, "y"),
        "chcx": num(ch_ext, "cx"),
        "chcy": num(ch_ext, "cy"),
    }


class _Transform:
    """Affine scale/offset mapping source coordinates to slide coordinates."""

    def __init__(self, sx=1.0, tx=0.0, sy=1.0, ty=0.0):
        self.sx, self.tx, self.sy, self.ty = sx, tx, sy, ty

    def group(self, xf):
        if not xf or None in (xf["x"], xf["y"], xf["cx"], xf["cy"]):
            return self
        ox = self.sx * xf["x"] + self.tx
        oy = self.sy * xf["y"] + self.ty
        cw = self.sx * xf["cx"]
        ch = self.sy * xf["cy"]
        if xf["chcx"] not in (None, 0) and xf["chcy"] not in (None, 0):
            nsx = cw / xf["chcx"]
            nsy = ch / xf["chcy"]
            ntx = ox - xf["chx"] * nsx
            nty = oy - xf["chy"] * nsy
            return _Transform(nsx, ntx, nsy, nty)
        return self


def _position(xf, tf):
    if not xf or xf["x"] is None or xf["y"] is None:
        return {}
    left = tf.sx * xf["x"] + tf.tx
    top = tf.sy * xf["y"] + tf.ty
    pos = {"left": round(left), "top": round(top)}
    if xf["cx"] is not None:
        pos["width"] = round(abs(tf.sx * xf["cx"]))
    if xf["cy"] is not None:
        pos["height"] = round(abs(tf.sy * xf["cy"]))
    return pos


_NV = {
    "sp": "nvSpPr",
    "pic": "nvPicPr",
    "graphicFrame": "nvGraphicFramePr",
    "cxnSp": "nvCxnSpPr",
    "grpSp": "nvGrpSpPr",
}


def _name_ph_alt(el, kind):
    nv = el.find(P + _NV[kind])
    name = None
    placeholder = None
    alt = None
    if nv is not None:
        cnv = nv.find(P + "cNvPr")
        if cnv is not None:
            name = cnv.get("name")
            alt = cnv.get("descr")
        nvpr = nv.find(P + "nvPr")
        if nvpr is not None:
            ph = nvpr.find(P + "ph")
            if ph is not None:
                placeholder = ph.get("type")
    return name, placeholder, alt


def _chart_text(zf, part):
    if not part or part not in zf.namelist():
        return []
    try:
        root = ET.fromstring(zf.read(part))
    except ET.ParseError:
        return []
    values = []
    seen = set()
    for node in root.iter():
        if _local(node.tag) in ("v", "t"):
            text = (node.text or "").strip()
            if text and text not in seen:
                seen.add(text)
                values.append(text)
    return values


def _notes_text(zf, slide_rels):
    for info in slide_rels.values():
        if info["type"].endswith("/notesSlide") and info["target"] in zf.namelist():
            try:
                root = ET.fromstring(zf.read(info["target"]))
            except ET.ParseError:
                continue
            lines = []
            for sp in root.findall(".//" + P + "sp"):
                ph = sp.find(".//" + P + "ph")
                if ph is not None and ph.get("type") in DECOR_PLACEHOLDERS:
                    continue
                for p in _paragraphs(sp.find(P + "txBody")):
                    if p["text"].strip():
                        lines.append(p["text"])
            return lines
    return []


def _walk(container, rels, zf, tf, out, group=None):
    for el in list(container):
        tag = _local(el.tag)
        if tag == "AlternateContent":
            choice = el.find(MC + "Choice")
            fallback = el.find(MC + "Fallback")
            branch = choice if choice is not None else fallback
            if branch is not None:
                _walk(branch, rels, zf, tf, out, group)
            continue
        if tag == "grpSp":
            name, _, _ = _name_ph_alt(el, "grpSp")
            gxf = _xfrm(el.find(P + "grpSpPr/" + A + "xfrm"))
            _walk(el, rels, zf, tf.group(gxf) if gxf else tf, out, name or group)
            continue
        if tag == "sp":
            xf = _xfrm(el.find(P + "spPr/" + A + "xfrm"))
            paras = _paragraphs(el.find(P + "txBody"))
            if not any(p["text"].strip() for p in paras):
                continue
            name, ph, alt = _name_ph_alt(el, "sp")
            item = {
                "kind": "text",
                "name": name,
                **(_position(xf, tf) or {}),
                "placeholder": ph,
                "paragraphs": paras,
            }
            if group:
                item["group"] = group
            out.append(item)
            continue
        if tag == "pic":
            xf = _xfrm(el.find(P + "spPr/" + A + "xfrm"))
            name, ph, alt = _name_ph_alt(el, "pic")
            blip = el.find(".//" + A + "blip")
            embed = None
            if blip is not None:
                rid = blip.get(R + "embed") or blip.get(R + "link")
                info = rels.get(rid)
                if info:
                    embed = info["target"]
            item = {
                "kind": "picture",
                "name": name,
                **(_position(xf, tf) or {}),
                "embed": embed,
            }
            if alt:
                item["alt"] = alt
            if group:
                item["group"] = group
            out.append(item)
            continue
        if tag == "graphicFrame":
            xf = _xfrm(el.find(P + "xfrm"))
            name, ph, alt = _name_ph_alt(el, "graphicFrame")
            pos = _position(xf, tf) or {}
            tbl = el.find(".//" + A + "tbl")
            if tbl is not None:
                rows = []
                for tr in tbl.findall(A + "tr"):
                    cells = []
                    for tc in tr.findall(A + "tc"):
                        paras = _paragraphs(tc.find(A + "txBody"))
                        cells.append("\n".join(p["text"] for p in paras).strip())
                    rows.append(cells)
                item = {
                    "kind": "table",
                    "name": name,
                    **pos,
                    "row_count": len(rows),
                    "col_count": max((len(r) for r in rows), default=0),
                    "rows": rows,
                }
                if group:
                    item["group"] = group
                out.append(item)
                continue
            chart = el.find(".//" + C + "chart")
            if chart is not None:
                rid = chart.get(R + "id")
                info = rels.get(rid)
                target = info["target"] if info else None
                item = {
                    "kind": "chart",
                    "name": name,
                    **pos,
                    "chart_part": target,
                    "chart_text": _chart_text(zf, target),
                }
                if group:
                    item["group"] = group
                out.append(item)
                continue
            texts = []
            for t in el.findall(".//" + A + "t"):
                if t.text and t.text.strip():
                    texts.append(t.text.strip())
            if texts:
                item = {"kind": "graphic", "name": name, **pos, "text": "\n".join(texts)}
                if group:
                    item["group"] = group
                out.append(item)
            continue
        if tag == "cxnSp":
            xf = _xfrm(el.find(P + "spPr/" + A + "xfrm"))
            paras = _paragraphs(el.find(P + "txBody"))
            if not any(p["text"].strip() for p in paras):
                continue
            name, _, alt = _name_ph_alt(el, "cxnSp")
            item = {
                "kind": "connector",
                "name": name,
                **(_position(xf, tf) or {}),
                "paragraphs": paras,
            }
            if group:
                item["group"] = group
            out.append(item)
            continue


def load_pptx(path, media_dir=None):
    path = Path(path)
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"无法读取 .pptx（需要 OOXML zip）：{path}: {exc}") from exc
    with zf:
        names = set(zf.namelist())
        if "ppt/presentation.xml" not in names:
            raise ValueError(f"不是 .pptx 文件或缺少 ppt/presentation.xml：{path}")
        parts = _slide_parts(zf)
        media_names = sorted(
            n for n in names
            if n.startswith("ppt/media/") and not n.endswith("/")
        )
        extracted = {}
        if media_dir:
            dest_dir = Path(media_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            existing = [p for p in media_names if (dest_dir / Path(p).name).exists()]
            if existing:
                raise FileExistsError(
                    "media-dir 中已存在同名文件，换一个空临时目录：" + str(dest_dir)
                )
            for part in media_names:
                dest = dest_dir / Path(part).name
                dest.write_bytes(zf.read(part))
                extracted[part] = str(dest)
        slides = []
        for number, part in enumerate(parts, 1):
            root = ET.fromstring(zf.read(part))
            slide_rels = _rels(zf, part)
            shapes = []
            sp_tree = root.find(P + "cSld/" + P + "spTree")
            if sp_tree is not None:
                _walk(sp_tree, slide_rels, zf, _Transform(), shapes)
            slides.append({
                "number": number,
                "part": part,
                "notes": _notes_text(zf, slide_rels),
                "shapes": shapes,
            })
        media = [
            {"part": part, "extracted_to": extracted.get(part)}
            for part in media_names
        ]
        return {
            "source": str(path),
            "slide_count": len(slides),
            "media_count": len(media),
            "media": media,
            "slides": slides,
        }


def _plain_text(data):
    lines = []
    for slide in data["slides"]:
        lines.append(f"===== slide {slide['number']} =====")
        for sh in slide["shapes"]:
            kind = sh.get("kind")
            if kind in ("text", "connector"):
                for p in sh.get("paragraphs", []):
                    if p["text"].strip():
                        lines.append(p["text"])
            elif kind == "table":
                for row in sh.get("rows", []):
                    lines.append(" | ".join(c.replace("\n", " ") for c in row))
            elif kind == "chart":
                lines.extend(sh.get("chart_text", []))
            elif kind == "graphic" and sh.get("text"):
                lines.append(sh["text"])
            elif kind == "picture":
                lines.append(f"[图片] {sh.get('embed') or sh.get('name') or ''}")
        for note in slide.get("notes", []):
            lines.append("[备注] " + note)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pptx")
    ap.add_argument("--json", dest="json_path", help="写入 UTF-8 JSON 的路径")
    ap.add_argument("--text", dest="text_path", help="写入可读纯文本的路径")
    ap.add_argument("--media-dir", help="把 ppt/media/* 解压到这个目录（可选）")
    args = ap.parse_args(argv)
    try:
        data = load_pptx(args.pptx, args.media_dir)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.text_path:
        Path(args.text_path).write_text(_plain_text(data), encoding="utf-8")
    counts = {"text": 0, "table": 0, "picture": 0, "chart": 0}
    for slide in data["slides"]:
        for sh in slide["shapes"]:
            if sh["kind"] in counts:
                counts[sh["kind"]] += 1
    print(f"slides: {data['slide_count']}")
    print("shapes: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"media: {data['media_count']}")
    if args.json_path:
        print(f"json: {args.json_path}")
    if args.text_path:
        print(f"text: {args.text_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
