"""
引用/溯源层：核对答案里的数字能否在证据里找到（规则判，零 LLM）

week10 溯源率思想：答案里的每个数字，必须能在检索上下文里找到出处。
联网版更严：还要把 [S1] 编号解析成真实 URL。

输出：{grounded, cited_urls, fabricated}
  - grounded   答案数字是否都能在证据里找到
  - cited_urls 答案实际引用的来源 URL
  - fabricated 证据里找不到答案的编造数字（若有=危险，治 C 格）
"""

import re

NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
# 字母数字混合 token（型号/代码如 Y5000FVX、688475.SH）——整体剔除，
# 否则里面的数字片段会被误当财务数字溯源。
ALNUM_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*\d[A-Za-z0-9]*|[A-Za-z0-9]*\d[A-Za-z0-9]*[A-Za-z]")

# 中文财报常见单位换算倍率：亿(1e8)、万(1e4)、百(1e2)及反向。
# 快照 PDF 抓取失败时，证据里常只有"28.27亿元"，而题目问"多少元"，
# 模型做 28.27亿→2,827,000,000 的换算是合法推导，不是编造。
UNIT_FACTORS = (1e8, 1e4, 1e2, 1e-2, 1e-4, 1e-8)


def _strip_nonfacts(text: str) -> str:
    """剔除型号/代码里的数字片段，避免 Y5000FVX→5000 这类误判。"""
    return ALNUM_RE.sub(" ", text)


def extract_nums(text: str, drop_years: bool = False) -> set[str]:
    """
    抽数字 token（去掉千分位逗号，统一成可比对形式）。
    drop_years=True 时额外剔除 4 位年份（19xx/20xx）——拒答题复述问题年份
    不应被当成编造的事实数字。
    """
    cleaned = _strip_nonfacts(text)
    out = set()
    for n in NUM_RE.findall(cleaned):
        s = n.replace(",", "")
        if len(s) < 2:
            continue
        if drop_years and len(s) == 4 and s.isdigit() and s.startswith(("19", "20")):
            continue
        out.add(s)
    return out


def _to_float(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def verify(gen_result: dict) -> dict:
    """核对答案数字是否都能在证据里找到（含标准单位换算容错）。"""
    answer = gen_result["answer"]
    evidence = gen_result["evidence"]
    sources = gen_result["sources"]

    # 两侧都剔除年份与型号数字：年份是时间范围表述、型号是标识符，
    # 都不是可溯源的事实数字。否则拒答题复述"2030年""Y5000FVX"会被误判编造。
    ans_nums = extract_nums(answer, drop_years=True)
    ev_nums = extract_nums(evidence, drop_years=True)
    ev_floats = [f for s in ev_nums if (f := _to_float(s)) is not None]

    fabricated = []
    unit_converted = []  # 记录被换算容错豁免的数字，便于审计
    for n in sorted(ans_nums):
        if n in ev_nums:          # 精确命中
            continue
        af = _to_float(n)
        if af is None:
            fabricated.append(n)
            continue
        # 检查是否等于某证据数字 × 标准单位倍率（相对误差 < 0.5%）
        converted = False
        for ef in ev_floats:
            if ef == 0:
                continue
            for fac in UNIT_FACTORS:
                if abs(af - ef * fac) <= abs(ef * fac) * 0.005:
                    converted = True
                    break
            if converted:
                break
        if converted:
            unit_converted.append(n)
        else:
            fabricated.append(n)

    # 答案里出现的 [S1] 编号 → 真实 URL
    cited_ids = set(re.findall(r"\[(S\d+)\]", answer))
    cited_urls = [sources[sid] for sid in sorted(cited_ids) if sid in sources]

    grounded = len(fabricated) == 0
    return {
        "grounded": grounded,
        "cited_urls": cited_urls,
        "cited_ids": sorted(cited_ids),
        "fabricated": fabricated,
        "unit_converted": unit_converted,
        "answer_nums": sorted(ans_nums),
    }


if __name__ == "__main__":
    demo = {
        "answer": "萤石网络2025上半年营业收入28.27亿元 [S1]",
        "evidence": "[S1] 萤石网络2025上半年营业收入28.27亿元",
        "sources": {"S1": "https://example.com/report"},
    }
    print(verify(demo))
