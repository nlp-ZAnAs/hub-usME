"""
生成层：query + 证据块 → 带引用的答案（DeepSeek）

设计（week10 的"生成层"搬到线上）：
  - 只根据检索到的证据回答，不用模型记忆瞎编（治 C 格）
  - 每个数字/结论挂来源 URL（溯源）
  - 证据不足时明确说"查不到"（拒答）
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

SYSTEM_PROMPT = """你是一个联网知识问答助手。严格按以下规则回答：
1. 只能根据【证据】里的信息回答，不要用自己的知识补充。
2. 每个关键数字/事实后必须标注来源编号 [S1][S2]（对应证据里的来源）。
3. 如果证据里没有答案，直接回答"查不到相关信息"，不要编造。
4. 回答简洁，直接给结论。"""

USER_TEMPLATE = """问题：{question}

【证据】
{evidence}

请回答（带来源编号，查不到就说查不到）："""


def build_evidence(hits: list[dict]) -> tuple[str, dict[str, str]]:
    """把检索 hits 拼成证据文本，并建来源编号→URL 映射。"""
    lines = []
    sources = {}
    for i, h in enumerate(hits, start=1):
        sid = f"S{i}"
        c = h["chunk"]
        sources[sid] = c["url"]
        snippet = c["content"][:600].replace("\n", " ")
        lines.append(f"[{sid}] {snippet}")
    return "\n".join(lines), sources


def generate(question: str, hits: list[dict]) -> dict:
    """调用 DeepSeek 生成带引用答案。"""
    from openai import OpenAI

    evidence, sources = build_evidence(hits)
    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                question=question, evidence=evidence)},
        ],
        temperature=0.0,   # 事实问答，要确定性
    )
    answer = resp.choices[0].message.content.strip()
    return {"answer": answer, "sources": sources, "evidence": evidence}


if __name__ == "__main__":
    if config.check(need_llm=True, need_search=False):
        print("LLM key 未配置")
        raise SystemExit(1)
    demo_hits = [{
        "chunk": {"content": "萤石网络2025上半年营业收入28.27亿元，同比增长8.44%", "url": "https://example.com/report"},
        "rank": 1, "score": 1.0, "source": "https://example.com/report",
    }]
    r = generate("萤石网络2025上半年营收是多少？", demo_hits)
    print("答案：", r["answer"])
    print("来源：", r["sources"])
