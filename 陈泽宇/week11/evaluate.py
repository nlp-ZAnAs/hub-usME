"""Run actual skill-loading cases, with optional previous homework directories."""
import argparse
import hashlib
import json
import platform
import tempfile
from pathlib import Path

from harness import ROOT, SKILLS, run


def notebook(execution_count=1, error=False, empty=False):
    outputs = [{"output_type": "stream", "name": "stdout", "text": ["3\n"]}]
    if error:
        outputs = [{"output_type": "error", "ename": "ValueError", "evalue": "demo", "traceback": []}]
    if empty:
        outputs = []
    source = "raise ValueError('demo')" if error else "print(1+2)"
    return json.dumps({
        "nbformat": 4, "nbformat_minor": 5, "metadata": {},
        "cells": [{"cell_type": "code", "id": "c1", "metadata": {}, "source": [source],
                   "execution_count": execution_count, "outputs": outputs}],
    }, ensure_ascii=False)


def fixture(root, name, changes):
    target = root / name
    target.mkdir()
    files = {
        "README.md": "# Course project\n\n[运行入口](main.py)\n",
        "main.py": "print(1 + 2)\n",
        "requirements.txt": "# Standard library only\n",
    }
    files.update(changes)
    for filename, content in files.items():
        if content is None:
            continue
        path = target / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return target


def evaluate(model, targets, workspace):
    # Expected outcomes are declared separately from the checker.
    cases = [
        ("unrelated", "讲讲交叉熵的原理", None, "not_matched", set()),
        ("submit_only", "确认提交到 GitHub", None, "not_matched", set()),
        ("no_path", "交作业前帮我核对一下", None, "need_target", set()),
        ("plain", "检查作业目录", {}, "pass", set()),
        ("executed", "$homework-check 请核对结果", {"demo.ipynb":notebook()}, "pass", set()),
        ("no_readme", "作业预检", {"README.md":None}, "fix", {"missing_readme"}),
        ("broken_link", "检查课程作业", {"README.md":"![曲线](results/loss.png)"}, "fix", {"broken_link"}),
        ("outside", "检查这份作业", {"README.md":"[文档](../extra.md)"}, "fix", {"outside_link"}),
        ("syntax", "作业提交前帮我看看", {"main.py":"if True print(9)"}, "fix", {"python_syntax"}),
        ("unexecuted", "检查作业文件", {"demo.ipynb":notebook(None, empty=True)},
         "review", {"unexecuted","no_output"}),
        ("cell_error", "作业自检", {"demo.ipynb":notebook(error=True)}, "fix", {"cell_error","no_output"}),
        ("mix", "提交前检查", {"main.py":"if True print(1)", "demo.ipynb":notebook(error=True),
          "README.md":"[失效链接](missing.json)", "requirements.txt":None},
         "fix", {"python_syntax","cell_error","no_output","broken_link","dependencies"}),
        ("ignored", "检查这周作业", {"__pycache__/bad.py":"if *", "runs/log.py":"not valid python"},
         "pass", set()),
        ("unrelated_with_path", "解释 Notebook 的工作原理", {"demo.ipynb":notebook()}, "not_matched", set()),
    ]
    records = []
    for name, question, changes, expected, codes in cases:
        path = fixture(workspace, name, changes) if changes is not None else None
        result = run(question, path, model=model)
        actual_codes = {item["code"] for item in (result["result"] or {}).get("findings", [])}
        stages = [stage["stage"] for stage in result["trace"]]
        expected_load = expected not in ("not_matched", "need_target")
        has_notebook = any(p.endswith(".ipynb") for p in (changes or {}))
        checks = {
            "verdict":result["status"] == expected, "findings":actual_codes == codes,
            "body":("body" in stages) == expected_load,
            "reference":("reference" in stages) == (expected_load and has_notebook),
            "tool":("tool" in stages) == expected_load,
        }
        records.append({"id":name, "expected":expected, "expected_codes":sorted(codes),
                        "checks":checks, "passed":all(checks.values()), **result})
    actual = [run("提交前帮我检查一下作业", path, model=model) for path in targets]
    model_steps = [step for row in records + actual for step in row["trace"] if step["stage"]=="model"]
    summary = {
        "fixture_cases":len(records), "fixture_pass":sum(r["passed"] for r in records),
        "real_projects":len(actual), "model_reviews":len(model_steps),
        "model_agreements":sum(s["agrees"] for s in model_steps),
    }
    return {
        "python":platform.python_version(), "summary":summary, "cases":records, "projects":actual,
        "files_sha256":{f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in sorted(SKILLS.rglob("*")) if f.is_file() and "__pycache__" not in f.parts},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", type=Path, default=[],
                        help="Optional real project folder; can be repeated")
    parser.add_argument("--prompt-style", choices=("basic", "examples"), default="examples")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/"evaluation.json")
    args = parser.parse_args()
    model = None
    if args.llm or args.model_dir:
        from local_model import Reviewer
        model = Reviewer(args.model_dir, args.prompt_style)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        report = evaluate(model, args.target, Path(scratch))
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report["summary"],ensure_ascii=False,indent=2))
    for row in report["projects"]:
        print(row["result"]["target"], row["status"], row["result"]["counts"])
    if not all(row["passed"] for row in report["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
