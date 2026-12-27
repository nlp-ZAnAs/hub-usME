"""Discover local skills, load a matched workflow and audit a bound homework folder."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
SKILLS = ROOT / "skills"
STATUSES = {"pass": "静态检查通过，等待本人审查", "review": "有人工复核项", "fix": "有待修复项"}


def read_header(path):
    """Stop at the closing delimiter. The body is read only on a match."""
    with path.open(encoding="utf-8-sig") as f:
        if f.readline().strip() != "---":
            raise ValueError(f"{path.name} 缺少元数据开头")
        lines = []
        for line in f:
            if line.strip() == "---":
                break
            lines.append(line)
        else:
            raise ValueError(f"{path.name} 缺少元数据结束行")
    header = yaml.safe_load("".join(lines))
    if not isinstance(header, dict) or header.get("name") != path.parent.name:
        raise ValueError("技能名称须与目录一致")
    meta = header.get("metadata", {})
    triggers = meta.get("triggers", header.get("triggers", ""))
    return {"name": header["name"], "description": header["description"],
            "when_to_use": meta.get("when_to_use", header.get("when_to_use", "")),
            "triggers": [t for t in re.split(r"[,，、\s]+", triggers) if t]}


def discover():
    return [read_header(path) for path in sorted(SKILLS.glob("*/SKILL.md"))]


def match(question, index):
    hits = []
    text = question.casefold()
    for entry in index:
        names = re.findall(r"\$([a-z0-9-]+)", text)
        if entry["name"] in names:
            return entry, ["$" + entry["name"]]
        found = [t for t in entry["triggers"] if t.casefold() in text]
        if found:
            hits.append((entry, found))
    return max(hits, key=lambda pair:len(pair[1]), default=(None, []))


def load_skill(name):
    folder = SKILLS / name
    text = (folder / "SKILL.md").read_text(encoding="utf-8-sig")
    body = text.split("\n---\n", 1)[1].strip()
    config = re.search(r"^~~~json\s*\n(.*?)\n~~~", body, re.M | re.S)
    if not config:
        raise ValueError("运行本地检查需要 Skill 内的 JSON 检查配置")
    workflow = json.loads(config[1])
    return folder, body, workflow


def resource(folder, relative, section):
    directory = (folder / section).resolve()
    path = (folder / relative).resolve()
    if not directory.is_relative_to(folder.resolve()) or not path.is_relative_to(directory):
        raise ValueError("技能资源超出所属目录")
    if not path.is_file():
        raise ValueError(f"技能资源缺失：{relative}")
    return path


def execute(folder, workflow, target):
    # Only execute a bundled skill helper. The external target is a single data argument.
    if workflow["tool"] != "inspect_submission":
        raise ValueError("未注册的工具")
    script = resource(folder, workflow["script"], "scripts")
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(script), str(target)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
    )
    if process.returncode:
        raise ValueError(process.stderr.strip() or "作业检查未完成")
    return json.loads(process.stdout)


def run(question, target=None, *, model=None):
    entries = discover()
    summary = [{k: v for k, v in e.items() if k != "triggers"} for e in entries]
    index_text = json.dumps(summary, ensure_ascii=False)
    trace = [{"stage": "index", "names": [e["name"] for e in entries], "characters": len(index_text)}]
    entry, hits = match(question, entries)
    outcome = {"question": question, "trace": trace, "skill": None, "result": None}
    if entry is None:
        return {**outcome, "status": "not_matched"}
    name = entry["name"]
    outcome["skill"] = name
    trace.append({"stage": "match", "triggers": hits})
    if target is None:
        return {**outcome, "status": "need_target"}
    target = Path(target).resolve(strict=True)
    if not target.is_dir():
        raise ValueError("请选择单周作业文件夹")
    folder, body, workflow = load_skill(name)
    trace.append({"stage": "body", "file": f"skills/{name}/SKILL.md", "characters": len(body)})
    report = execute(folder, workflow, target)
    trace.append({"stage": "tool", "tool": workflow["tool"], "script": workflow["script"],
                  "checks": workflow["checks"], "target": target.name, "counts": report["counts"]})
    reference = ""
    if any(path.lower().endswith(".ipynb") for path in report["files"]):
        ref = resource(folder, workflow["reference"], "references")
        reference = ref.read_text(encoding="utf-8")
        trace.append({"stage": "reference", "file": workflow["reference"], "characters": len(reference)})
    if model:
        trace.append(model.review(question, index_text, body, reference, report))
    trace.append({"stage": "report", "status":report["status"]})
    return {**outcome, "status":report["status"], "result":report}


def render(outcome):
    if outcome["status"] == "not_matched":
        return "未命中技能。使用 --list 查看可用技能。"
    if outcome["status"] == "need_target":
        return "请用 --target 指定需要检查的单周作业目录。"
    report = outcome["result"]
    counts = report["counts"]
    lines = [f"{report['target']} · {STATUSES[report['status']]}",
             f"候选文件 {counts['files']} 个，Python {counts['python']} 个，"
             f"本地链接 {counts['local_links']} 处，Notebook {counts['notebooks']} 个。",
             f"修复项 {counts['errors']} 个，复核项 {counts['reviews']} 个。"]
    for level, label in (("error","修复"),("review","复核")):
        for item in report["findings"]:
            if item["level"] == level:
                lines.append(f"[{label}] {item['file']} {item['location']}　{item['message']}")
    for path, stats in report["notebooks"].items():
        lines.append(f"{path}　执行序号 {stats['executed']}/{stats['code']}，"
                     f"已存输出 {stats['outputs']} 条，其中图像 {stats['images']} 条。")
    for step in outcome["trace"]:
        if step["stage"] == "model":
            lines.append("模型复核：" + ("与静态结果一致" if step["agrees"] else "与静态结果不一致，请核对明细"))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--target", type=Path)
    parser.add_argument("--list", action="store_true", help="Show only the skill index")
    parser.add_argument("--json", action="store_true", help="Print full evidence and load trace")
    parser.add_argument("--prompt-style", choices=("basic", "examples"), default="examples")
    parser.add_argument("--llm", action="store_true", help="Also ask local Qwen to review structured findings")
    parser.add_argument("--model-dir", type=Path, help="Local Qwen2.5-0.5B-Instruct snapshot; enables --llm")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(discover(), ensure_ascii=False, indent=2))
        return
    if not args.question:
        parser.error("缺少任务描述")
    model = None
    if args.llm or args.model_dir:
        from local_model import Reviewer
        model = Reviewer(args.model_dir, args.prompt_style)
    try:
        outcome = run(args.question, args.target, model=model)
    except (ValueError, OSError, subprocess.TimeoutExpired, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(json.dumps(outcome, ensure_ascii=False, indent=2) if args.json else render(outcome))
    if outcome["status"] in ("fix","need_target"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
