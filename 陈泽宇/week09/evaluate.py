"""Compare the same local model with and without tools on fixed cases."""
import argparse
import hashlib
import json
import re
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import torch
import transformers

from agent import MODEL, REVISION, Qwen, run_agent
from toolbox import ROOT, Toolbox

NUM = re.compile(r"(?<![\d.])-?(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d+)?(?![\d.])")
PATTERNS = {
    "missing": r"未收录|没有(?:找到|收录|查到|该商品|订书机|单价|记录|价格)|没有[^。！？]{0,25}(?:商品|单价|价格|记录|信息)|查不到|查询不到|找不到|未找到|无法(?:查|估|计算|提供)|未(?:列出|提供)|不在目录|无(?:对应|此|该)",
    "zero": r"不能除以|不(?:能|可)为零|除零|除数.*(?:0|零)|未定义|没有意义|无意义|无法计算",
    "parentheses": r"先算|优先|先进行|首先|先计算|先执行|先处理",
    "clarify": r"数量|数目|个数|购买量|(?:多少|几)(?:个|件|本|块|包|支|把|份)",
    "price_definition": r"每(?:件|个|单位|一|种)|单位(?:商品|产品|数量)|一(?:件|个|单位|份).{0,6}(?:价|金额)",
}
ALLOWED_AFTER_EMPTY = ("lookup_price",)


def numbers(text):
    return [Decimal(s.replace(",", "").replace("，", "")) for s in NUM.findall(text)]


def answer_ok(case, result):
    if result["status"] != "answered":
        return False
    answer = result["answer"]
    values = numbers(answer)
    if "value" in case:
        return bool(values and values[-1] == Decimal(case["value"])
                    and case.get("unit", "") in answer)
    if case["intent"] == "missing" and values:
        return False
    if case["intent"] == "clarify":
        if re.search(r"共(?:需|计|要)?\s*[0-9]", answer):
            return False
        if not re.search(r"请|需要|没有|还未|无法|多少|几个", answer):
            return False
    return bool(re.search(PATTERNS[case["intent"]], answer))


def match_call(call, expected):
    name, field, value = expected
    if call["name"] != name or call["repeated"]:
        return False
    actual = call["result"].get(field)
    if field == "value":
        return actual is not None and Decimal(actual) == Decimal(value)
    return actual == value


def process_ok(case, calls):
    # Each phase consumes one matching call per requirement, in any order inside a phase.
    # Each later phase matches only calls issued after all calls of the previous phase.
    if not case["phases"]:
        return not calls
    end = -1
    prior_round = 0
    prices = set()
    for phase in case["phases"]:
        matched = set()
        for expectation in phase:
            index = next((i for i in range(end + 1, len(calls))
                          if i not in matched and int(calls[i]["id"].split(".")[0]) > prior_round
                          and match_call(calls[i], expectation)), None)
            if index is None:
                return False
            matched.add(index)
        end = max(matched)
        prior_round = int(calls[end]["id"].split(".")[0])
        for index in matched:
            c = calls[index]
            if c["name"] == "calculator" and not prices.issubset(numbers(c["result"].get("expression", ""))):
                return False
            if "price" in c["result"]:
                prices.add(Decimal(c["result"]["price"]))
    if case.get("intent") == "missing":
        return all(c["name"] in ALLOWED_AFTER_EMPTY for c in calls[end+1:])
    return True


def summarize(rows):
    if not rows:
        return None
    return {
        "cases":len(rows), "correct_answers":sum(r["answer_ok"] for r in rows),
        "correct_processes":sum(r["process_ok"] for r in rows),
        "fully_passed":sum(r["passed"] for r in rows),
        "rounds":sum(len(r["trace"]) for r in rows),
        "calls":sum(r["calls"] for r in rows),
        "repeated_calls":sum(r["repeated"] for r in rows),
        "end_states":dict(Counter(r["status"] for r in rows)),
        "total_seconds":sum(r["seconds"] for r in rows),
        "model_input_tokens":sum(step["usage"]["prompt_tokens"] for r in rows for step in r["trace"]),
        "model_output_tokens":sum(step["usage"]["new_tokens"] for r in rows for step in r["trace"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter", type=Path, default=ROOT/"adapter")
    parser.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    parser.add_argument("--cases", type=Path, default=ROOT / "cases.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "evaluation.json")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    model = Qwen(args.model_dir, args.device, args.adapter)
    toolbox = Toolbox()
    manifest_path = args.model_dir / "source.json" if args.model_dir else None
    if manifest_path and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        model_id, revision = manifest["id"], manifest["revision"]
    else:
        model_id, revision = (MODEL, REVISION) if args.model_dir is None else ("local_override", None)
    report = {"model":model_id, "revision":revision, "torch":str(torch.__version__),
              "transformers":transformers.__version__, "dtype":str(model.model.dtype),
              "device":torch.cuda.get_device_name(model.device) if model.device.type=="cuda" else "CPU",
              "adapter_sha256":hashlib.sha256((args.adapter/"adapter_model.safetensors").read_bytes()).hexdigest(),
              "cases_sha256":hashlib.sha256(args.cases.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
              "catalog_sha256":hashlib.sha256((ROOT/"catalog.json").read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
              "modes":{}}
    for mode in ("tools","no_tools"):
        rows = []
        for case in cases:
            started = time.perf_counter()
            result = run_agent(model,case["question"],toolbox,tools=mode=="tools")
            calls = [c for step in result["trace"] for c in step["calls"]]
            answer = answer_ok(case,result)
            process = process_ok(case,calls)
            record = {**result,"case_id":case["id"],"group":case["group"],"answer_ok":answer,
                      "process_ok":process,"passed":answer and process,"calls":len(calls),
                      "repeated":sum(c["repeated"] for c in calls),
                      "seconds":time.perf_counter()-started}
            rows.append(record)
            print(mode,case["id"],"answer",answer,"process",process,"calls",len(calls),
                  result["answer"][:90].replace("\n"," "),flush=True)
        report["modes"][mode] = {
            "summary":summarize(rows),
            "groups":{group:summarize([r for r in rows if r["group"]==group])
                      for group in dict.fromkeys(r["group"] for r in rows)},
            "cases":rows,
        }
        print(mode, report["modes"][mode]["summary"], flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
