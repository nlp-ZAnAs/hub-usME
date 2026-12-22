# -*- coding: utf-8 -*-
"""工具一：本地知识检索（RAG 的「R」）。

它做的事情只有一件：把问题编码成向量，在 82 条概念条目里找最像的几条，
把**原文**交给模型。答案对不对，一半看检索有没有把条目捞回来，一半看模型有没有照抄。

为什么返回「带分数、带出处」的原文，而不是让模型自己总结：
  · 分数是给模型判断「这条靠不靠谱」用的，也是给页面显示「检索过程」用的；
  · 出处（术语 + 分类）让它能说清「依据是哪一条」，而不是含糊地说「根据资料」。
"""

from __future__ import annotations

import time

from agent import messages as msg
from knowledge.retrieve import DEFAULT_MIN_SCORE, get_retriever
from tools import base

TAG = "本地知识库"
MAX_CHARS_PER_ENTRY = 420


def search_local_knowledge(query: str = "", top_k: int = 4,
                           min_score: float | None = None) -> base.Result:
    t0 = time.perf_counter()

    if not isinstance(query, str) or not query.strip():
        return base.Result(False,
                           msg.param_block("search_local_knowledge", "query",
                                           "非空字符串", query,
                                           '{"query": "CrossEncoder 是什么", "top_k": 4}'),
                           {}, "param", base._ms(t0))

    try:
        top_k = max(1, min(int(top_k or 4), 8))
    except (TypeError, ValueError):
        top_k = 4
    threshold = DEFAULT_MIN_SCORE if min_score is None else float(min_score)

    retriever = get_retriever()
    hits = retriever.search(query.strip(), top_k=top_k, min_score=threshold)
    kept = [h for h in hits if h["score"] >= threshold]

    if not kept:
        return base.empty(
            msg.empty_block(
                TAG, f"与「{query}」相关的概念条目",
                reasons=[f"词库只有 {len(retriever.entries)} 条，都是自己整理过的 AI 概念",
                         f"最像的一条也只有 {hits[0]['score']:.2f}（阈值 {threshold}）"],
                next_steps=["如果问的是外部事实/最新信息，改用 search_web（联网搜索）",
                            "如果是同义说法，换成本周笔记里的标准术语再查一次"],
                note="不要用模型记忆替词库作答；词库里没有就是没有。"),
            t0, {"hits": hits, "kept": 0, "query": query})

    lines = []
    for h in kept:
        body = h["plain"]
        if len(body) > MAX_CHARS_PER_ENTRY:
            body = body[:MAX_CHARS_PER_ENTRY] + "…"
        line = f"[{h['rank']}] {h['term']}（{h['category']}｜相似度 {h['score']:.2f}）\n    {body}"
        if h["confusion"]:
            line += f"\n    易混点：{h['confusion']}"
        lines.append(line)

    content = msg.ok_block(
        TAG, f"在本地词库里找到 {len(kept)} 条相关条目（共 {len(retriever.entries)} 条）",
        lines=lines,
        source="knowledge/corpus/ai_terms.md（本人整理的 AI 概念词梳理）",
        note="回答只能基于上面这几条；要给出来源术语，词库没写的推导要标明是自己补充的。")
    return base.ok(content, t0, {"hits": kept, "kept": len(kept), "query": query,
                                 "top_score": kept[0]["score"]})
