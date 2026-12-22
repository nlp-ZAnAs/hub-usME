"""
判分器：题集 + agent 输出 → 逐维判定（规则判，零 LLM）

复用 week10 评测思想：
  - answer_must_contain 的 any/all/exclude 三分
  - 溯源（grounded）：答案数字能否在证据里找到
  - 拒答（negation）：该不该说"查不到"
  - 来源（source）：引用 URL 是否命中 gold 来源

每题判四维：answer_ok / source_ok / grounded_ok / negation_ok
全过才 answer_ok_final=True
"""

import re


def extract_nums(text: str) -> set[str]:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return {n.replace(",", "") for n in nums if len(n.replace(",", "")) >= 2}


def judge_one(question: dict, result: dict) -> dict:
    """判一道题。"""
    ans = result.get("answer", "")
    checks = {}

    # ① 答案要点 any/all/exclude（复用 week10）
    keys = [k for k in question.get("answer_must_contain", []) if k]
    sem = question.get("judge", {}).get("answer", "any")
    if sem == "all":
        checks["answer_ok"] = all(k in ans for k in keys) if keys else True
    else:  # any
        checks["answer_ok"] = any(k in ans for k in keys) if keys else True
    for x in question.get("judge", {}).get("exclude", []) or []:
        if x in ans:
            checks["answer_ok"] = False

    # ② 拒答题：答案里要有拒答词
    if question.get("negation"):
        refusal_words = ["查不到", "无法", "不能", "没有", "不在", "预测", "不确定"]
        checks["negation_ok"] = any(w in ans for w in refusal_words)
    else:
        checks["negation_ok"] = True

    # ③ 溯源：agent 报的 grounded
    checks["grounded_ok"] = bool(result.get("grounded", False))

    # ④ 来源：引用 URL 命中 gold（若题集标了 gold 来源）
    gold_urls = question.get("gold_source_urls") or []
    if gold_urls:
        cited = set(result.get("cited_urls", []))
        checks["source_ok"] = bool(cited & set(gold_urls))
    else:
        checks["source_ok"] = True  # 没标 gold 就不判这维

    checks["final"] = all(checks.values())
    return checks


def selftest() -> None:
    """自检：故意给错答案，确认判分器判失败（复用 week10 自检思想）。"""
    q = {
        "answer_must_contain": ["28.27亿", "2,827,485,098.89"],
        "judge": {"answer": "any", "exclude": []},
        "negation": False,
        "gold_source_urls": ["https://sse.com/report"],
    }
    good = {"answer": "营收28.27亿元", "grounded": True,
            "cited_urls": ["https://sse.com/report"]}
    bad_answer = {"answer": "营收1亿元", "grounded": True,
                  "cited_urls": ["https://sse.com/report"]}
    bad_ground = {"answer": "营收28.27亿元", "grounded": False,
                  "cited_urls": ["https://sse.com/report"]}
    bad_source = {"answer": "营收28.27亿元", "grounded": True,
                  "cited_urls": ["https://random.com"]}

    assert judge_one(q, good)["final"] is True, "好答案应判通过"
    assert judge_one(q, bad_answer)["final"] is False, "错答案应判失败"
    assert judge_one(q, bad_ground)["final"] is False, "编造应判失败"
    assert judge_one(q, bad_source)["final"] is False, "错来源应判失败"
    print("判分器自检 4/4 通过")


if __name__ == "__main__":
    selftest()
