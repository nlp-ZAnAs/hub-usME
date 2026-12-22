"""Fresh network run by default. --replay checks archived traces without any network."""
import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from search import clean_url, normalize

ROOT = Path(__file__).resolve().parent


def contains(value, alternatives):
    return any(normalize(term) in normalize(value) for term in alternatives)


def grade(case, trace, direct):
    evidence = [p for step in trace["searches"] for p in step["candidates"]]
    accepted = case["accept"]
    has_evidence = any(contains(p["passage"], accepted) for p in evidence)
    answered = trace["status"] == "answered"
    excerpt = trace["answer"].removesuffix(" [1]")
    cited = (answered and bool(excerpt) and trace["answer"].endswith(" [1]")
             and len(trace["sources"]) == 1 and trace["sources"][0] in evidence
             and excerpt in trace["sources"][0]["passage"]
             and bool(clean_url(trace["sources"][0]["url"])))
    # A connectivity failure cannot count as a correct refusal.
    passed = (cited and contains(excerpt, accepted) if accepted else
              trace["status"] == "insufficient_evidence" and not trace["sources"])
    return {"retrieval_hit":has_evidence if accepted else None, "citation_valid":cited if answered else None,
            "answer_hit":bool(passed), "direct_hit":contains(direct,accepted) if accepted else None}


def summarize(records):
    labeled = [r for r in records if r["case"]["accept"]]
    negative = [r for r in records if not r["case"]["accept"]]
    answered = [r for r in records if r["trace"]["status"] == "answered"]
    calls = [req for row in records for step in row["trace"]["searches"] for req in step["requests"]]
    return {
        "questions":len(records), "answerable":len(labeled),
        "retrieval_hits":sum(r["grade"]["retrieval_hit"] for r in labeled),
        "grounded_hits":sum(r["grade"]["answer_hit"] for r in labeled),
        "direct_hits":sum(r["grade"]["direct_hit"] for r in labeled),
        "negative_questions":len(negative),
        "correct_abstentions":sum(r["grade"]["answer_hit"] for r in negative),
        "valid_plans":sum(r["trace"]["plan_valid"] for r in records),
        "answered":len(answered), "verified_citations":sum(r["grade"]["citation_valid"] for r in answered),
        "response_modes":dict(Counter(r["trace"].get("mode",r["trace"]["status"]) for r in records)),
        "requests":len(calls),
        "network_status":dict(Counter(req["status"] for req in calls)),
        "successful_by_provider":dict(Counter(req["provider"] for req in calls if req["status"]=="ok")),
        "avg_agent_seconds":round(sum(r["trace"]["seconds"] for r in records)/len(records),3),
        "avg_direct_seconds":round(sum(r["direct_seconds"] for r in records)/len(records),3),
    }


def run(cases, args):
    import torch
    import transformers
    from agent import MODEL, REVISION, Qwen, run_agent
    model = Qwen(args.model_dir, args.device)
    records = []
    metadata = {"model":MODEL, "revision":REVISION, "torch":str(torch.__version__),
                "transformers":transformers.__version__, "device":str(model.device),
                "hardware":torch.cuda.get_device_name(model.device) if model.device.type=="cuda" else "CPU",
                "started_utc":datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for case in cases:
        question = case["question"]
        trace = run_agent(model, question, timeout=args.timeout)
        start = time.perf_counter()
        direct = model.direct(question)
        direct_seconds = round(time.perf_counter()-start,3)
        result = grade(case, trace, direct)
        records.append({"case":case, "trace":trace, "direct":direct,
                        "direct_seconds":direct_seconds, "grade":result})
        print(case["id"], trace["status"], trace["answer"][:85], result, flush=True)
    return {"run":metadata, "results":records, "summary":summarize(records)}


def replay(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["results"]:
        computed = grade(row["case"], row["trace"], row["direct"])
        if row["grade"] != computed:
            raise ValueError(f"Inconsistent saved grade for {row['case']['id']}")
    if data["summary"] != summarize(data["results"]):
        raise ValueError("Archived totals differ from the computed metrics")
    return data["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT/"cases.json")
    parser.add_argument("--output", type=Path, default=ROOT/"runs"/"live.json")
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    parser.add_argument("--replay", type=Path, help="Verify saved grading locally without rerunning the model")
    args = parser.parse_args()
    if args.replay:
        summary = replay(args.replay)
    else:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        if not cases or args.timeout <= 0:
            parser.error("Provide a nonempty set of questions and a positive timeout")
        result = run(cases,args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        summary = result["summary"]
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
