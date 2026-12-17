# week10 作业 · RAG 知识问答 Agent

> 同一套循环，两种资料源：**本地词库**回答「我学过什么」，**联网搜索**回答「外面现在是什么」。
> 用自己整理的 82 条 AI 概念笔记当知识库，用本地 `Qwen3-Embedding-0.6B` 建索引，用 DeepSeek 做生成与联网检索。
> 参考 week09 的 agent 骨架（`week09/myCode`），这一周把「工具」从三个小模型换成了两条知识通道。

---

## 一、这套东西在证明什么

1. **RAG 的难点不在生成，在「检索有没有把东西捞回来」**——16 道题的 Hit@3 是 1.00，答题质量才有意义；
2. **问答应按「资料在哪」分模式，而不是让模型自己猜**——本地模式干脆不给它联网工具，
   它就没有「偷偷上网」这个选项；
3. **阈值、指令、pooling 这些看不到的地方，错了也不会报错**——所以每个都留了能复现的量法
   （`eval/selftest.py` 一条命令跑完）。

---

## 二、整体结构

```
                        ┌──────────── 离线，建一次 ────────────┐
本对话整理的概念笔记 ──► corpus/ai_terms.md ──► build_corpus.py ──► entries.jsonl（82 条）
                                                                    │
                                          Qwen3-Embedding-0.6B ──► build_index.py
                                                                    │
                                                    embeddings.npy + index_meta.json
                                                                    │
                        ┌──────────── 在线，每次提问 ───────────┘
用户问题 ──► Agent 循环 ──► 工具（按模式二选一）──► 拼上下文 ──► DeepSeek 生成 ──► 回答
                 │                ├─ search_local_knowledge：编码 → 余弦 top-k → 阈值筛
                 │                └─ search_web：POST /v1/tools/search → 标题/URL/摘要
                 └── SSE 事件流：start / thinking / tool_start / step / final / overview
```

两种问法、两套资料，差别写死在 `tools/registry.py` 的 `MODE_MAP` 里：

| 模式 | 模型能看到的工具 | 适用 | 回答依据 |
|---|---|---|---|
| `local` | 只有 `search_local_knowledge` | 术语是什么、两组概念的区别、指标怎么算 | 词库原文 + 来源术语 |
| `web` | 只有 `search_web` | 新闻、版本、价格、政策、人物/公司近况 | 网页结果 + `[序号]` 引用 |
| `auto` | 两个都有 | 不确定资料在哪（默认） | 先词库，未命中才联网，并说明用了哪种 |

---

## 三、目录

```
week10/
├── config.py               路径 / Key / 端口 / 模式，全走环境变量
├── secret.env              本机 Key（不进版本库）
├── cli.py                  命令行：看轨迹，或只跑检索（--retrieve）
├── agent/
│   ├── llm.py              ChatLLM：DeepSeek 的 OpenAI 兼容接口（含 reasoning_content）
│   ├── loop.py             唯一的核心循环 + 事件流（三种模式的 system prompt 在这里）
│   └── messages.py         ok / empty / fail / param 四种返回文案
├── tools/
│   ├── base.py             统一返回 {ok, content, data, error_type, latency_ms}
│   ├── registry.py         两套 schema + 一处 dispatch（永不抛异常）
│   ├── local_kb.py         工具 1：本地知识检索（RAG 的 R）
│   └── web_search.py       工具 2：DeepSeek 网页搜索
├── knowledge/
│   ├── corpus/ai_terms.md  语料原文（本人整理的 AI 概念词梳理）
│   ├── corpus/entries.jsonl 条目（由 md 机械解析生成）
│   ├── build_corpus.py     md → 条目；同一份 md 永远产出同一份 jsonl
│   ├── embedder.py         Qwen3-Embedding 本地推理（last-token pooling + L2）
│   ├── build_index.py      条目 → 向量矩阵（含「向量是否退化成同一个」的体检）
│   └── retrieve.py         查询编码（带指令）→ 余弦 top-k → 阈值
├── web/
│   ├── server.py           标准库 SSE 服务（无 FastAPI/uvicorn 依赖）
│   └── index.html          三模式切换 + 时间线（参数 / 命中条目与分数 / 返回 / 耗时）
└── eval/
    ├── questions.json      16 道正题（带可接受术语集合）+ 5 道无关题
    └── selftest.py         检索指标 + 阈值体检 + 5 条工具断言（不联网、不花 token）
```

---

## 四、怎么跑

```powershell
$py = "C:\Users\Corey1016\.conda\envs\py312\python.exe"
cd D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新\week10

# 0) 离线自检（不联网、不花 token；第一次要加载 0.6B 模型，约 15 秒）
& $py -X utf8 eval\selftest.py

# 1) 建索引（交付里已带 knowledge/index/，只有换语料或换模型才需要重跑）
& $py -X utf8 knowledge\build_corpus.py
& $py -X utf8 knowledge\build_index.py

# 2) 只跑检索，不调模型（看分数分布最快的方式）
& $py -X utf8 cli.py --retrieve "余弦相似度和内积什么关系"

# 3) 命令行看轨迹
& $py -X utf8 cli.py "BiEncoder 和 CrossEncoder 差在哪" --mode local
& $py -X utf8 cli.py "langchain 最新版本有什么新特性" --mode web
& $py -X utf8 cli.py "DeepSeek 网页搜索怎么收费" --mode auto

# 4) 网页版
& $py -X utf8 web\server.py --open     # http://127.0.0.1:8032
```

Key 有两种给法（环境变量优先）：

```powershell
$env:DEEPSEEK_API_KEY = "sk-xxxx"                 # 方式一
# 方式二：写进 week10\secret.env（已放好），格式 DEEPSEEK_API_KEY=sk-xxxx
```

模型可换：
```powershell
$env:LLM_MODEL = "deepseek-v4-pro"    # 默认 deepseek-flash（V4.1-Flash，支持工具调用）
```

---

## 五、实测数字（都是这台机器上跑出来的）

**检索层**（16 道正题 + 5 道无关题，`eval/selftest.py`）：

| 指标 | 值 |
|---|---|
| Hit@1 | **0.94** |
| Hit@3 | **1.00** |
| MRR | **0.969** |
| 正样本 top1 分数区间 | 0.648 ~ 0.881 |
| 负样本 top1 分数区间 | 0.20 ~ 0.344 |
| 负样本误召率（阈值 0.50） | **0 / 5** |

阈值 0.50 就是从这两列区间中间取的：正题最低 0.648、无关题最高 0.344，中间那段空白才敢切。

**延迟**（网页服务，已预热）：

| 环节 | 耗时 |
|---|---|
| 本地检索（编码 + 余弦 + 阈值） | **~100 ms** |
| 联网搜索（一次请求） | **~480 ms** |
| 一次完整问答（1 次工具 + 生成） | **3.6 ~ 4.9 s** |
| 冷启动（进程第一次编码，要加载 1.2GB 权重） | 10 ~ 15 s（服务启动时已预热） |

**生成质量抽检**：本地模式被问「明天深圳会下雨吗」时，它调用词库、得到「暂无结果」，
回答是「本地词库里没有这条」并说明只能查词库——**没有编天气**。
auto 模式问 DeepSeek 搜索收费时，先查词库（未命中）再联网，并在回答里标明「本次用了联网」。

---

## 六、几个必须讲清的取舍

| # | 取舍 | 理由 |
|---|---|---|
| 1 | 不用 FAISS，numpy 直接乘 | 82×1024×4B ≈ 336KB，全量内积 <1ms。规模不到，多一个组件就是多一处故障 |
| 2 | 不用 sentence-transformers | 句向量就是「末位 token + 归一化」两步，transformers 三十行够；少装一个包 |
| 3 | 按行入库，不切整篇文档 | 表格一行本来就是一个完整答案，切块反而把「术语 + 解释 + 易混点」切开 |
| 4 | 只用向量，不叠 BM25 | 82 条语料的词面命中已被向量覆盖；融合要调权重，样本量撑不起结论 |
| 5 | 模式决定「给不给工具」 | 让模型自己判断该不该联网，等于把边界交给运气 |
| 6 | 回答必须带来源 | 本地写术语名，联网写 `[序号]`；没有出处的结论按编造处理 |
| 7 | 工具 `dispatch` 永不抛异常 | 抛出去循环就断了，「失败后怎么恢复」就观察不到 |

---

## 七、踩过的坑（这两条比代码值钱）

**1）pooling 取错位置，向量几乎一样，检索全乱，而且不报错。**

一开始为了「取最后一个真实 token」，把 tokenizer 设成 `padding_side="left"`，
又用 `attention_mask.sum()-1` 当下标——左 padding 下这个下标落在 pad 区，
于是所有文档向量都取到了 padding 位的隐状态，彼此余弦接近 1。
表现是：`--retrieve` 永远返回同一批条目，但没有任何异常。
修法是统一成右 padding + `sum()-1`，并在 `build_index.py` 里加一条体检：
**每条向量与最近邻的平均相似度 > 0.95 就直接报错**（正常值这里约 0.69）。

**2）13 道题的实验，差 1 道就是 7.7 个百分点，不能当结论。**

试过 5 种文档写法（带分类 / 不带分类 / 术语：解释 / 末尾重复术语 / 术语换行），
Hit@1 在 0.85~1.00 之间抖；换成 16 题后排序又变了。
所以最终保留信息最全的写法（术语 + 分类 + 解释 + 易混点），
**并明确写一句「这个对比不足以支撑结论」**——这正是 week10 课件里「题量太小」那条尺子失误。

---

## 八、已知限制

- **语料只有 82 条**，且是本人笔记：换个领域（医疗、法律）这份索引就完全无效；
- **没有 rerank**：候选池只有 4 条，0.6B 模型 + 余弦已经够，但语料涨到几千条就必须加精排；
- **`auto` 的「命中」判断只看阈值**：词库里有相关条目但无法回答问题时，它不会自动转联网；
- **Key 明文存在 `secret.env`**：本机作业可以，真实服务应走环境变量或密钥管理；
- **SSE 服务是单机单进程**：没有并发控制与限流，`ThreadingHTTPServer` 只够演示；
- **联网结果的时效**以接口返回的 `date` 为准，模型不会自己去核对网页是否过期。

---

## 九、对应本周作业要求

| 要求 | 落在哪 |
|---|---|
| 参考 week09 的 agent 做一个服务 | `agent/loop.py`（循环与事件流沿用 week09 的骨架）、`web/server.py` |
| 有问答功能 | 三模式问答，回答带来源；`local` / `web` / `auto` |
| 知识搜索用 DeepSeek 接口 | `tools/web_search.py` → `POST /v1/tools/search`（截图里那个「网页搜索」） |
| 本地知识问答用本地千问 embedding 做 RAG | `knowledge/embedder.py` + `build_index.py` + `retrieve.py`，模型 `Qwen3-Embedding-0.6B` |
| 服务运行后通过网页使用 | `web/index.html`，`python web\server.py --open` → http://127.0.0.1:8032 |
| 本地知识来自「AI学习新概念词梳理」 | `knowledge/corpus/ai_terms.md`（原样搬运，未改写） |
