# week09 作业 · 自己的一套 Agent 工具链

> 三个自己训过的小模型 → 三个工具 → 一个 while 循环 → 一条看得见的时间线。
> 参考代码在 `../referenceCode/`（**只读**，没有改动一行）；本目录是这次新写的作业代码。

## 一、这套东西在证明什么

1. **工具就是「模型 + 一段确定的输入输出约定」**。三个模型各训各的，封装成工具后对 agent 来说只有一件事：给参数、拿一段文字。
2. **循环只有 60 行**（`agent/loop.py`），难点不在循环，在**工具返回什么**——返回的字符串就是模型下一步的提示词。
3. **能力边界必须写进工具描述**。分类器 macro-F1 只有 0.58，匹配阈值 0.63，短文本语种会错；不写清楚，agent 就会把「0.58 的分类」当结论转述给用户。

## 二、三个工具（都来自前几周的作业）

| 工具 | 权重 | 形状 | 实测（冷启动 / 热调用） | 能力边界 |
|---|---|---|---|---|
| `detect_language` | week03 `langid_rnn_v12.pt`（0.9MB） | 文本 → 语种 + 置信度 + Top3 | 2.6s / **1-2ms** | 12 语种；短文本 0.845，去重音 0.763，纯汉字日文 0.26；低于 0.698 视为不可靠 |
| `classify_topic` | week06 `bert_ckpt.pt`（390MB） | 文本 → 15 类 + 4 组 + 队列动作 | 8.3s / **8-10ms** | macro-F1 0.577，主题组 0.726；证券/财经互吃；conf<0.8 进 review |
| `match_questions` | week08 `biencoder_cosine_bqmini_best.pt`（178MB） | query + 2-20 条候选 → 分数/排序/是否同义 | 0.8s / **10ms** | acc 0.7355，阈值 0.63；单塔对否定词、数字差异不敏感 |

**为什么是这三个**：输入形状完全不同（单文本 / 单文本+候选数组 / 短文本），成本差 2~3 个数量级（0.9MB 毫秒级 vs 390MB 十毫秒级），失败模式也各不相同（开放集、长尾类别、阈值边界）。一道题就能逼出多步循环。

week05 的 `sft.pt` **故意没接**：它句式相似度 0.42、数字命中 1/17，接进 agent 只会稳定输出「看起来对的错数字」——那正是这周讲的编造病灶。

## 三、目录

```
myCode/
├── config.py            路径 / 设备 / LLM 网关，全走环境变量
├── cli.py               命令行：逐步打印轨迹
├── agent/
│   ├── llm.py           ChatLLM（requests 直连 OpenAI 兼容）+ MockLLM（剧本）
│   ├── loop.py          唯一的核心循环 + 事件流
│   └── messages.py      ok / empty / fail / param 四个构造器
├── tools/
│   ├── base.py          统一返回 {ok, content, data, error_type, latency_ms}
│   ├── langid.py        工具 1
│   ├── classify.py      工具 2
│   ├── match.py         工具 3
│   └── registry.py      一处定义 schema 与 dispatch（永不抛异常）
├── web/
│   ├── server.py        标准库 SSE 服务（无 fastapi/uvicorn 依赖）
│   └── index.html       时间线：工具名 / 参数 / 返回 / 耗时 / 第几步
└── eval/
    ├── mock_plan.json   剧本：3 轮模型回复、5 次工具调用
    └── tool_checks.py   7 条工具断言 + 6 条循环断言（不需要 Key）
```

## 四、怎么跑

```powershell
$py = "C:\Users\Corey1016\.conda\envs\py312\python.exe"
cd D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新\week09\myCode

# 0) 自检（不需要 Key，冷启动约 15 秒）
& $py -X utf8 eval\tool_checks.py

# 1) 命令行看轨迹（剧本模式）
& $py -X utf8 cli.py --mock-llm

# 2) 网页看时间线
& $py -X utf8 web\server.py --open      # http://127.0.0.1:8031

# 3) 接真实模型
$env:LLM_API_KEY = "sk-xxxx"            # 或 DEEPSEEK_API_KEY
& $py -X utf8 cli.py "这三条快讯分别属于什么领域：……"
```

真实模型的其它网关：

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:8000/v1"   # 任意 OpenAI 兼容服务
$env:LLM_MODEL    = "qwen2.5-7b-instruct"
```

## 五、一次请求发生了什么（5 步的实测）

剧本问题：三条快讯 → 分类 + 去重 + 判语种。

| 步 | 工具 | 参数要点 | 返回 |
|---|---|---|---|
| 1 | `detect_language` | 第 2 条日文 | ja 0.993 |
| 2 | `classify_topic` | 第 1 条 | 财经 0.858 → research |
| 3 | `classify_topic` | 第 2 条（日文） | 财经 0.598 → review（**中文分类器对日文也会给答案**） |
| 4 | `classify_topic` | 第 3 条 | 财经 0.793 → review |
| 5 | `match_questions` | 以 1 为基准，候选 2、3 | 3 号 0.809 判同义；2 号 0.576 判不同 |

第 2 轮一条 assistant 消息同时发 3 个 `tool_calls`——这正是 function calling 的并行能力，也是 `max_steps` 只能算「大致上限」的原因（按调用计数，不是按轮计数）。

## 六、设计取舍（面试可讲）

| # | 取舍 | 理由 |
|---|---|---|
| 1 | 工具返回「文字」而不是 JSON | 模型只读 content；结构化 data 留给前端和评测，不占上下文 |
| 2 | 失败分 empty / exec_error 两态 + 参数错误单列 | 三种下一步完全不同：换输入 / 换工具 / 改参数 |
| 3 | `dispatch` 永不抛异常 | 抛出去循环就断了，「失败后怎么恢复」就观察不到 |
| 4 | 模型懒加载 + 进程内单例 | 三个模型 570MB，每次调用重建会让一次会话变成几分钟 |
| 5 | 工具描述里写准确率与阈值 | 否则 agent 会把 0.58 的分类当事实转述 |
| 6 | 默认 `temperature=0` | 课堂/评测要可复现；否则同一问题两次轨迹不同 |
| 7 | 无 Key 也能跑（剧本模式） | 循环与界面先跑通，再谈模型质量；评测也可复现 |
| 8 | 网页用标准库 SSE | 不加依赖；SSE 本来就是「一个不设 Content-Length 的响应」 |

## 七、已知限制（写报告要带上）

- **冷启动很慢**：首次调用要加载 390MB + 178MB，单次 8~36 秒（取决于文件缓存）。真实服务应预热。
- **`max_steps` 是近似值**：一条消息带多个 tool_calls 时可能超过上限（本作业实测 5 步内不会触发）。
- **剧本模式只认示例问题**：`mock_plan.json` 的 turns 是固定的，换问题必须换剧本或接真模型。
- **分类器不懂日语**：它对日文标题照样给「财经」，必须靠 `detect_language` 先拦一道——这是「系统组合」而不是「换模型」。
- **匹配阈值是 BQ 银行客服域搜出来的**（0.63），换到新闻域没有重标；本作业只做演示，不做结论。
- **tokens 统计为 0**：剧本模式没有真实请求；真实模型下由网关返回。

## 八、对应本周作业要求

| 要求 | 落在哪 |
|---|---|
| 自己做一套 agent 工具 | `tools/` 三个工具 + `registry.py` |
| 能看到工具调用过程 | `cli.py` 逐步打印；`web/index.html` 时间线卡片（参数/返回/耗时/第几步） |
| 能看到循环 | `agent/loop.py` 的 while + `start/tool_start/step/final/overview/end` 事件流 |
| 用之前训过的小模型 | week03 / week06 / week08 三个权重，原样加载，不改模型结构 |
| 不改参考代码 | `../referenceCode/` 只读；本目录独立可跑 |