"""Optional compatibility demo using the supplied Week 11 registry and ContextManager."""
import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-code", type=Path, required=True, help="Instructor-provided code directory")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Qwen2.5 tokenizer.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(args.course_code.resolve(strict=True)))
    from skills import registry
    from harness.context import ContextManager, TokenCounter, Turn

    registry.SKILLS_DIR = here / "skills"
    counter = TokenCounter(Tokenizer.from_file(str(args.tokenizer)))
    context = ContextManager(counter=counter)
    index = registry.index_block()
    question = "交作业前帮我检查一下这周的文件"
    hits = registry.match(question)
    if hits != ["homework-check"]:
        raise RuntimeError(f"课程注册表匹配结果异常：{hits}")
    body = registry.load(hits[0])
    if not body:
        raise ValueError("课程注册表未加载正文")
    reference = (registry.SKILLS_DIR / hits[0] / "references/notebook.md").read_text(encoding="utf-8")
    records = []
    for level, content in (("index", index), ("body", index + "\n\n" + body),
                           ("reference", index + "\n\n" + body + "\n\n" + reference)):
        messages, ledger = context.build(system="你是作业检查助手。", skills_index=content,
                                         history=[Turn(role="user", content=question)])
        if (body in messages[0]["content"]) != (level != "index"):
            raise RuntimeError("披露层级不匹配")
        if (reference in messages[0]["content"]) != (level == "reference"):
            raise RuntimeError("引用加载不匹配")
        records.append({"level":level, "skill_tokens":counter.count(content),
                        "context_ledger":ledger.to_dict()})
    document = {"question":question, "matched":hits, "unrelated":registry.match("今天的天气怎么样"),
                "index":index, "tokenizer":"Qwen2.5-0.5B-Instruct", "stages":records}
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print([(item["level"], item["skill_tokens"]) for item in records])


if __name__ == "__main__":
    main()
