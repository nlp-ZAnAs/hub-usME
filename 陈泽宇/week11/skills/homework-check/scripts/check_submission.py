"""Static, read-only checks for one local Python coursework directory."""
import argparse
import json
import os
import re
import sys
import tokenize
from pathlib import Path
from urllib.parse import unquote, urlsplit

SKILL_FILE = Path(__file__).resolve().parents[1] / "SKILL.md"
SKIP = {".git", ".work", ".venv", "venv", "__pycache__", ".ipynb_checkpoints", "runs", ".pytest_cache"}
IMAGE_TYPES = {"image/png", "image/jpeg", "image/svg+xml"}
LINK = re.compile(r'\]\(\s*(?:<([^>]+)>|([^\s()]+(?:\([^()]*\)[^\s()]*)*))(?:\s+"[^"]*")?\s*\)')


def configuration():
    body = SKILL_FILE.read_text(encoding="utf-8")
    match = re.search(r"^~~~json\s*\n(.*?)\n~~~", body, re.M | re.S)
    if not match:
        raise ValueError("Skill 缺少检查配置")
    return json.loads(match[1])


def inspect_notebook(path, add):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict) or not isinstance(doc.get("cells"), list):
        raise ValueError("缺少 cells 数组")
    stats = {"code": 0, "executed": 0, "outputs": 0, "images": 0}
    for number, cell in enumerate(doc["cells"], 1):
        if not isinstance(cell, dict):
            raise ValueError(f"第 {number} 个单元格式错误")
        if cell.get("cell_type") != "code" or not "".join(cell.get("source", [])).strip():
            continue
        stats["code"] += 1
        location = f"单元 {number}"
        count = cell.get("execution_count")
        if type(count) is int and count > 0:
            stats["executed"] += 1
        else:
            add("review", "unexecuted", path, "核对执行序号，必要时运行并保存。", location)
        outputs = cell.get("outputs")
        if not isinstance(outputs, list):
            raise ValueError(f"{location} 的 outputs 应为数组")
        for output in outputs:
            if not isinstance(output, dict):
                raise ValueError(f"{location} 的输出格式错误")
            kind = output.get("output_type")
            if kind == "error":
                add("error", "cell_error", path,
                    f"保存了 {output.get('ename', '执行错误')}，请修复后重新运行。", location)
            elif kind == "stream" and output.get("text"):
                stats["outputs"] += 1
            elif kind in ("display_data", "execute_result") and output.get("data"):
                stats["outputs"] += 1
                if IMAGE_TYPES.intersection(output["data"]):
                    stats["images"] += 1
    if stats["outputs"] == 0:
        add("review", "no_output", path, "整本没有已保存输出，请核对是否需要展示实验。")
    return stats


def inspect_readme(path, root, included, add):
    links = 0
    fence = None
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        marker = re.match(r"^\s*([~]{3,}|[\x60]{3,})", line)
        if marker:
            if fence is None:
                fence = marker[1][0]
            elif marker[1][0] == fence:
                fence = None
            continue
        if fence:
            continue
        line = re.sub(r"[\x60][^\x60]*[\x60]", "", line)
        for match in LINK.finditer(line):
            raw = match[1] or match[2]
            if raw.startswith(("#", "//")):
                continue
            location = f"行 {line_no}"
            if re.match(r"^(?:[A-Za-z]:|[/\\]|file:)", raw, re.I):
                add("error", "absolute_link", path, "将本机绝对链接改为目录内相对路径。", location)
                continue
            uri = urlsplit(raw)
            if uri.scheme or not uri.path:
                continue
            links += 1
            relative = unquote(uri.path).replace("\\", "/")
            linked = (path.parent / relative).resolve()
            if not linked.is_relative_to(root):
                add("error", "outside_link", path, f"链接越出交付目录，请改为包内路径：{relative}", location)
            elif linked not in included and not any(p.is_relative_to(linked) for p in included):
                add("error", "broken_link", path, f"补齐链接目标或修正路径：{relative}", location)
    return links


def inspect(root, config):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("目标必须是作业目录")
    files, ignored, findings = [], [], []

    def add(level, code, path, message, location=""):
        findings.append({"level": level, "code": code, "file": path.relative_to(root).as_posix(),
                         "location": location, "message": message})

    def fail_walk(exc):
        raise exc

    for folder, folders, names in os.walk(root, onerror=fail_walk):
        folders.sort()
        for name in [*folders, *sorted(names)]:
            path = Path(folder) / name
            is_dir = name in folders
            is_link = path.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(path)
            if name in SKIP or name.endswith(".pyc") or is_link or not path.resolve().is_relative_to(root):
                ignored.append(path.relative_to(root).as_posix())
                if is_dir:
                    folders.remove(name)
                if is_link:
                    add("review", "linked_path", path, "链接未纳入候选文件，请核实打包范围。")
            elif not is_dir:
                files.append(path)
    files.sort()
    included = set(files)
    checks = set(config["checks"])
    readme = root / "README.md"
    if "inventory" in checks:
        if readme not in included:
            add("error", "missing_readme", readme, "补充项目说明、运行命令和结果。")
        if not any(p.suffix.lower() == ".py" for p in files):
            add("review", "missing_python", root, "未发现 Python 源文件，请核对作业类型。")
        if not any(root / name in included for name in ("requirements.txt", "pyproject.toml", "environment.yml")):
            add("review", "dependencies", root, "核对是否需要提供依赖清单。")

    notebooks, python_files, local_links, total_size = {}, 0, 0, 0
    for path in files:
        size = path.stat().st_size
        total_size += size
        if "inventory" in checks:
            if size > config["review_mib"] * 1024**2:
                add("review", "large_file", path, f"文件 {size / 1024**2:.1f} MiB，核对提交体积。")
            if path.name in {".env", "id_rsa", "id_ed25519"}:
                add("error", "local_secret", path, "从交付目录移除本地凭据文件。")
            if not size and path.name in {"README.md", "requirements.txt"}:
                add("review", "empty_file", path, "检查空文件是否遗漏内容。")
        try:
            if path.suffix.lower() == ".py" and "python" in checks:
                python_files += 1
                with tokenize.open(path) as f:
                    compile(f.read(), str(path), "exec", dont_inherit=True)
            elif path.suffix.lower() == ".ipynb" and "notebook" in checks:
                notebooks[path.relative_to(root).as_posix()] = inspect_notebook(path, add)
            elif path == readme and "readme" in checks:
                local_links = inspect_readme(path, root, included, add)
        except SyntaxError as exc:
            add("error", "python_syntax", path, exc.msg, f"行 {exc.lineno or '?'}")
        except (ValueError, TypeError, OSError, RecursionError) as exc:
            add("error", "unreadable", path, f"解析失败，检查文件格式与编码（{type(exc).__name__}）。")
    errors = sum(f["level"] == "error" for f in findings)
    return {"target": root.name, "status": "fix" if errors else "review" if findings else "pass",
            "counts": {"files": len(files), "bytes": total_size, "python": python_files,
                       "local_links": local_links, "notebooks": len(notebooks),
                       "errors": errors, "reviews": len(findings)-errors},
            "notebooks": notebooks, "findings": findings, "ignored": ignored,
            "files": [p.relative_to(root).as_posix() for p in files]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        report = inspect(args.target, configuration())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
