# 知识图谱 × 大模型

> 来源：llm与graph.pptx ｜ 由 pptx_to_md 自动整理
>
> 注：原稿每页页脚均标注「八斗学院出品 · 盗版必究」，下文不再逐页重复。

## 知识图谱 × 大模型

- 主题：知识图谱 × 大模型——结合落地技术与实践，主线为「从 GraphRAG 到 Graph Engineering」。
- 落地技术四件套：GraphRAG、NL2Cypher、推理增强、混合架构。
- 图谱构建：LLM 抽取三元组；GraphRAG：结构化检索增强；落地技术：NL2Cypher · 推理 · 混合。
- 教学 PPT · 2026。

## Part 4 · 落地技术

**GraphRAG：整体架构与核心思路**（Microsoft GraphRAG（2024）开源，可与 Azure OpenAI 直接集成）

> 【图示：两阶段架构】离线索引阶段（Index Phase）→ 在线查询阶段（Query Phase）

- 离线索引阶段（Index Phase）：原始文档 → 文本分块 → LLM 实体/关系抽取 → 图谱构建 → 社区检测（Leiden）→ 社区摘要生成。
- 在线查询阶段（Query Phase）分两路：
  - **Local Search**（对应「具体实体/关系查询」）：实体链接 → 邻居扩展 → 子图提取 → LLM 合成答案。
  - **Global Search**（对应「全局主题/摘要查询」）：分发社区摘要 → Map 并行生成 → Reduce 聚合 → LLM 合成答案。

## Part 4 · 落地技术

**GraphRAG 离线索引：从文本到社区图谱**

> 【图示：六步流水线】原始文本（文档/PDF/网页）→ 分块 Chunk（400~600 token/块）→ 实体关系抽取（LLM 提取三元组）→ 图谱构建（节点+边入图数据库）→ 社区检测（Leiden 分层聚类）→ 摘要生成（每社区 LLM 总结）

实体抽取 Prompt 模板示例（原稿为说明性示例）：

```
SYSTEM: 从以下文本中提取实体和关系。输出 JSON，每项包含：
  {entity, type, description} / {source, target, relation, weight}
TEXT: 苹果公司由史蒂夫·乔布斯于1976年创立，总部位于库比蒂诺。
OUTPUT:
  entities: [{entity:'苹果公司',type:'ORG'}, {entity:'乔布斯',type:'PER'}]
  relations: [{src:'乔布斯', tgt:'苹果公司', rel:'创立'}]
```

- **社区检测与摘要**
  - Leiden 社区检测算法：节点分层聚类，形成多级抽象结构：Level 0（细）→ Level N（粗）。
  - 社区摘要（Community Report）：LLM 为每个社区生成摘要，涵盖主要实体、核心关系、主题。
- **成本与收益**
  - 索引成本：比向量 RAG 高 5~10x（LLM 抽取调用量大）。
  - 索引后增益：全局主题问答准确率提升 30%+（对比 vanilla RAG）。

## Part 4 · 落地技术

**GraphRAG 在线查询：Local vs Global Search**

**Local Search——具体实体查询**（例：「张三在哪些项目上与李四有合作？」）

1. 实体链接：「张三」「李四」→ 图谱节点。
2. 候选节点扩展：获取两节点的 k 跳邻居。
3. 子图提取：取两节点共同邻居子图。
4. 上下文构建：将子图路径转为文本送入 LLM。
5. LLM 合成答案：基于子图结构生成精确回答。

**Global Search——全局主题查询**（例：「这批论文最核心的研究主题是什么？」）

1. 社区摘要分发：所有社区摘要分发并行 LLM。
2. Map——局部生成：每个社区独立生成局部答案。
3. Reduce——聚合：收集局部答案，去重合并。
4. LLM 合成全局回答：基于聚合结果生成最终回答。

- Local 适用：具体实体/关系/路径查询。
- Global 适用：全局摘要/主题/趋势分析。

## Part 4 · 落地技术

**NL2Cypher：自然语言直接查图**——LLM 打穿语义解析后，直接生成 Cypher 查 Neo4j，比 GraphRAG 更轻、更直接。路径：NL → Cypher → 结果。

示例：问「找出与 Alice 合著过论文的所有作者」，LLM 生成 Cypher：

```
MATCH (a:Person {name:'Alice'})-[:COAUTHOR]->(co:Person)
RETURN co.name, co.inst
ORDER BY co.papers DESC
LIMIT 10
```

结果：返回合作者列表（结构化结果，非段落摘要）。

**落地工具**

- Neo4j Text2Cypher：官方 NL→Cypher，内置 schema 注入。
- LlamaIndex CypherRetriever：KG 检索器，与 RAG 管道集成。
- LangChain GraphCypherQAChain：链式封装，开箱即用。

**vs GraphRAG**

- NL2Cypher：直接查图，精确路径，适合结构明确查询。
- GraphRAG：检索增强生成，适合多跳/全局主题。

结论：NL2Cypher 落地简单——适合 schema 明确、查询结构化的图问答。

## Part 4 · 落地技术

**推理增强与幻觉核验**

**CoT + KG 约束推理（四步）**

1. LLM 生成推理链：CoT Prompt 生成中间推理步骤。
2. 实体/关系锚定：推理链实体映射到图谱节点。
3. 图谱路径验证：查询图谱验证路径是否合法。
4. 修正或确认答案：图谱支持则确认，冲突则重新推理。

**幻觉核验（FactChecking）**——以 LLM 输出「爱因斯坦生于1879年，1922年获诺贝尔奖」为例：

- 声明拆解：提取「生于1879年」「1922年获奖」两条声明。
- 三元组查询：KG 中 (Einstein, birthYear, 1879) 存在。
- 核验：KG 中 (Einstein, nobelPrize, 1922) 存在。
- 冲突时标记：若 KG 返回 1921 → 标记矛盾，提示修正。

论据：Think-on-Graph——Llama2-70B + KG 约束可反超 GPT-4 的无约束 CoT。

## Part 4 · 落地技术

**混合架构落地：向量 + 图谱 + LLM 三层协同**

> 【图示：三层流水线】向量召回（语义入口，快速找相关）→ 图谱推理（多跳精确，路径/关系链）→ LLM 生成（自然语言输出，合成答案）

**工程组合**

- LlamaIndex + Neo4j：KG 构建与 Cypher 检索，与 RAG 管道一体。
- Microsoft GraphRAG：离线索引 + 在线查询，Azure OpenAI 集成。
- LangChain + GraphCypher：NL2Cypher 链式封装，快速搭问答。

**落地要点**

- 查询路由：简单走向量、多跳走图，按查询类型分发。
- 增量更新：时序 KG / 增量索引，避免全量重建。
- 成本控制：LazyGraphRAG 以 0.1% 索引成本兜底高 churn 场景。
- 典型场景：企业知识库问答 · 医疗多跳 · 金融审计。

结论：混合架构是当前 KG × LLM 落地的主流形态——各做所长，按查询类型路由。

## Part 5 · 现状与选型

**三范式横向对比**

| 维度 | 知识图谱/GraphRAG | 向量 RAG | 长上下文 LLM |
| --- | --- | --- | --- |
| 知识组织 | 结构化三元组 | 语义向量块 | 原始文本 |
| 构建成本 | 高（6~18 个月） | 低（小时级） | 极低（无需） |
| 多跳推理 | 强（图路径） | 弱（相似召回） | 中（依赖 CoT） |
| 可解释性 | 高（路径可溯） | 低（向量距离） | 低（黑盒生成） |
| 领域迁移 | 中（LLM 抽取缓解） | 容易（重嵌入） | 容易（换提示） |
| 实时更新 | 时序 KG 可增量 | 易（增量嵌入） | 需再训练 |

表末另附「优势 / 劣势」汇总标签，原稿标注值为「中等」（未展开具体说明）。

## Part 5 · 现状与选型

**选型决策：什么时候用 GraphRAG / 图谱**——看查询类型选范式，不是越复杂越好。

- **用 GraphRAG / 图谱**
  - 判断信号：多跳推理、关系链查询；关系密集型（社会网络/供应链）；需可溯源、可审计（合规）。
  - 典型场景：医疗诊断路径 · 金融风控 · 法律合规。
- **用向量 RAG**
  - 判断信号：单跳事实召回；快速上线、低成本；领域迁移频繁。
  - 典型场景：企业 FAQ · 文档问答 · 通用知识库。
- **用长上下文 LLM**
  - 判断信号：单文档深度分析；无需持久知识库；上下文 < 128k 可容纳。
  - 典型场景：合同审阅 · 论文总结 · 单次长文处理。

决策原则：简单召回走向量，多跳/可审计走图——混合架构按查询路由两者。

## 06

**Graph Engineering**——多 agent 按图编排协作 · 与 GraphRAG 的区别 · 拓扑与落地。

## Part 6 · Graph Engineering

**什么是 Graph Engineering？**——设计 multi-agent 系统的拓扑：哪些节点存在、哪些转换允许、状态如何流动。

**与 GraphRAG 的关键区别**

- GraphRAG / 知识图谱：结构化「数据」——实体、关系、三元组，回答「系统知道什么」。
- Graph Engineering：结构化「系统本身」——agent、路由、审批门的拓扑，回答「系统是谁」。
- 两者可在同一架构共存——回答不同问题。

**AI 工程五层栈（逐层包含）**

- L1 Prompt Engineering
- L2 Context Engineering
- L3 Harness Engineering
- L4 Loop Engineering（单 agent 循环）
- L5 Graph Engineering（多 agent 拓扑）

说明：命名事件而非新发明——2026.7 定型；LangGraph/AutoGen/CrewAI 早已实践多年。

## 引言

**KG 落地技术 roadmap**——LLM 让 KG 构建与查询门槛暴降，KG × LLM 结合已成可落地的工程实践。

**LLM 的知识瓶颈与 KG 的补充**

- 幻觉（事实错误、缺乏可溯源依据）↔ 结构化三元组（显式表达实体与关系）。
- 结构推理弱（多跳、关系链不稳定）↔ 可溯源验证（路径查询、逻辑链完整）。

**落地技术 roadmap（五步）**

1. 图谱构建：LLM 从文本抽取三元组。
2. GraphRAG：图谱检索 + LLM 生成。
3. NL2Cypher：自然语言直接查图。
4. 推理增强：KG 约束推理 + 幻觉核验。
5. 混合架构：向量 + 图谱 + LLM 三层协同。

## Part 6 · Graph Engineering

**图的核心组成与三种典型拓扑**

- 形式化：G = (V 节点, E 边, S 状态, P 策略)——节点：agent/函数/路由/人工门/Join；边：静态/条件/fan-out/fan-in/回环。

> 【图示：Diamond 拓扑】Router → 研究 / 市场 / 法务 → Aggregate：并行多专家 → 聚合（fan-out / fan-in）

> 【图示：Orchestrator-Workers 拓扑】Supervisor → W1 / W2 / W3：主管派发 + 回收合成（Anthropic Research 采用）

> 【图示：Pipeline 拓扑】Step A → Step B → 人工门 → Step C：顺序步骤 + 检查门，不通过则回退

核心原则：代码定边、模型定节点内——路由是确定性 Python，LLM 只在节点内决策。

## Part 6 · Graph Engineering

**何时用图、何时不用，与落地要点**

**用图 vs 不用图**

- 用图：当任务可分、需多节点协作——
  - 多异构节点协作（agent + 函数 + 人工）；
  - 可并行分支（多源研究、多文件审阅）；
  - 需独立验证（验证节点不看推理过程）；
  - 需人工审批门（不可逆操作前）；
  - 有分支回退（测试失败回实现）。
- 不用图：单 agent 循环够用时——
  - 单目标、单领域、明确停止条件；
  - 纯顺序任务（图反而降性能）；
  - 拓扑简单静态、无多 agent 协作。

论据：Nature MI——顺序任务用图性能下降 1.2~12.8%（SWE-bench）。

**落地要点**

- Schema-first 交接：每条边有结构化数据契约，下游不靠猜。
- 人工门位置：放在「后果集中处」，不是处处加。
- 模型分层：便宜模型做路由，贵模型做推理/合成。
- 节点级可观测：传播 graph_id/run_id/node_id 做审计。
- 状态可恢复：checkpoint 每步，支持暂停/回放/崩溃恢复。

核心价值：不是加更多 agent，而是用结构分离提升结果确定性。

## Part 7 · 总结

**核心要点回顾**

1. **LLM 让 KG 构建门槛暴降**：Prompt + 结构化输出，抽取从「专项工程」变「API 调用」；零标注、跨域即用。
2. **GraphRAG 是最有实用价值的结合点**：离线社区摘要 + 在线 Local/Global 查询，结构化检索 + LLM 生成，多跳显著优于向量 RAG。
3. **NL2Cypher 让自然语言直接查图**：LLM 生成 Cypher 查 Neo4j，落地简单直接；适合 schema 明确、结构化路径查询。
4. **选型看查询类型，混合架构为主流**：多跳/可审计用图，简单召回用向量；向量召回 + 图谱推理 + LLM 生成三层协同按查询路由。

## 知识图谱 × 大模型

**落地技术沉淀为范式——2026 被命名为 Graph Engineering**

> 【图示：技术演进链】GraphRAG（检索增强）→ 约束推理（白盒核验）→ NL2Cypher（直接查图）→ 混合架构（三层协同）

- 这些做法在 2026 年中被命名为 Graph Engineering（AI 工程栈的一层）。
- 概念晚于实践——落地技术先于 Graph Engineering 成熟。

**工具推荐**

- Neo4j：图数据库，Cypher。
- MS GraphRAG：开源 GraphRAG。
- LlamaIndex：KG + RAG 一体。
- LangGraph：agent 图编排。

收束观点：图是 AI 的左脑，大模型是右脑——落地技术先于概念成熟。

## 02

**LLM 驱动的图谱构建**——三元组 · Schema · LLM 抽取。

## Part 2 · 图谱构建

**三元组基础与 Schema 设计**

- 知识图谱 = 有向标注图，节点为实体、边为关系，基本单元是三元组：**(Subject, Predicate, Object)**。

示例三元组：李白 —创作→ 静夜思；Google —收购→ DeepMind；GPT-4 —属于→ 大语言模型。

**Schema 设计：三大要素**

- 实体类型 Entity Type：人物 / 组织 / 地点 / 事件；如 Person: {name, birth}。
- 关系类型 Relation Type：创作、从属、位于、引用；如 worksFor(P, O)。
- 属性 Attribute：实体的键值对，非关系；如 Person.age = 35。

结论：三元组 + Schema = KG × LLM 落地的结构化事实基底。

## Part 2 · 图谱构建

**LLM 驱动的知识抽取（重点）**

- 传统 NER+RE：CRF/BiLSTM-CRF/远程监督，标注贵、迁移难。
- VS
- LLM 方法：Few-shot 无需标注，跨域即用。

**Prompt 驱动三元组抽取**（示例）

```
SYSTEM: 你是知识图谱构建助手。从文本抽取三元组，输出 JSON：[{h, r, t}, ...]
USER: 李白是唐朝著名诗人，代表作有《静夜思》、《将进酒》
ASSISTANT: [{h:'李白',r:'朝代',t:'唐'}, {h:'李白',r:'创作',t:'静夜思'}, {h:'李白',r:'创作',t:'将进酒'}]
```

**结构化输出（JSON Schema）**（示例）

```
from pydantic import BaseModel
class Triple(BaseModel):
    h: str  # 头实体
    r: str  # 关系
    t: str  # 尾实体
resp = client.beta.parse(model='gpt-4o', response_format=Triple)
```

- 优势：零标注启动 · 覆盖长尾 · 关系自由定义。
- 2026：schema 约束微调（如 Lettria Perseus）输出有效率约 99%。

结论：知识抽取从「专项工程」变为「API 调用」——KG 建图门槛被大幅拉低。

## 03

**知识图谱演进速览**——1.0 规则 · 1.5 大规模知识库与嵌入 · 2.0 向量 · LLM 转折。

## Part 3 · 演进速览

**三代演进与 LLM 时代转折**

**知识三代演进**

1. **1.0 规则 / 专家系统**：Cyc(1984) · WordNet · OWL/RDF——精确，但手工编码、不规模。
2. **1.5 大规模知识库 + 图谱嵌入**：Freebase/Wikidata · Google KG(2012)；TransE/RotatE 将图谱嵌入向量空间。
3. **2.0 向量 RAG**：分块→嵌入→检索，规模可扩，但语义相似 ≠ 关系推理。

**LLM 时代转折**

- NL2SQL 天花板被 LLM 打穿：WikiSQL→Spider→BIRD 难度阶梯；GPT-4/Claude zero-shot 达 SOTA。
- 范式转变：专用模型+标注数据 → 大模型+提示工程。
- 复杂嵌套不再是瓶颈；LLM 同时成为图谱构建者。

**LLM 对 KG 的三个新角色**

- 构建器：从文本自动抽三元组。
- 查询翻译器：自然语言 → Cypher/SPARQL。
- 推理器：结合图谱路径做多跳问答。

结论：LLM 既打穿语义解析、又成为图谱构建者——为 KG × LLM 落地铺路。

## 04

**KG × LLM 落地技术**——GraphRAG · NL2Cypher · 推理增强 · 混合架构。

## Part 4 · 落地技术

**结合范式总览：LLM 三角色与三大落地形态**

**LLM 对 KG 的三个角色**

- 构建器：从文本抽三元组。
- 查询翻译器：NL → Cypher/SPARQL。
- 推理器：结合图谱路径推理。

**三大落地形态**

- **GraphRAG（检索增强生成）**：图谱检索子图/社区摘要 → LLM 合成答案；适用：多跳推理、全局主题分析。
- **NL2Cypher（直接查图）**：LLM 生成 Cypher/SPARQL → 图数据库执行；适用：结构明确、精确路径查询。
- **推理约束（约束 + 核验）**：KG 约束 LLM 推理路径，幻觉核验；适用：可审计、合规场景。

本节详讲：GraphRAG（架构/离线/在线）· NL2Cypher · 推理增强 · 混合架构落地。

## 主题提取

- **核心主题**：知识图谱 × 大模型的落地技术与实践——从 GraphRAG 到 Graph Engineering。
- **一句话概括**：LLM 大幅拉低了知识图谱的构建与查询门槛，使 KG × LLM 的结合（GraphRAG、NL2Cypher、KG 约束推理、混合架构）成为可落地的工程实践，并在 2026 年沉淀为「Graph Engineering」这一 AI 工程范式层。
- **支撑子主题**：LLM 驱动的图谱构建（三元组/Schema/抽取）；知识图谱三代演进与 LLM 转折；GraphRAG（离线索引 + 在线 Local/Global 查询）；NL2Cypher（自然语言直接查图）；推理增强与幻觉核验；混合架构（向量 + 图谱 + LLM 三层协同）；现状与选型（三范式对比与决策原则）；Graph Engineering（多 agent 图编排拓扑）。
- **关键论断**：
  1. LLM 让知识抽取从「专项工程」变为「API 调用」：零标注、跨域即用，KG 建图门槛被大幅拉低。
  2. GraphRAG 是 KG × LLM 最有实用价值的结合点：离线社区摘要 + 在线 Local/Global 查询，全局主题问答准确率较 vanilla RAG 提升 30%+，但索引成本高 5~10x。
  3. 选型看查询类型而非复杂度：简单召回走向量、多跳/可审计走图，混合架构按查询类型路由是当前主流形态。
  4. KG 约束推理可白盒核验 LLM 幻觉：Think-on-Graph 中 Llama2-70B + KG 约束反超 GPT-4 无约束 CoT。
  5. Graph Engineering 概念晚于实践：它结构化的是「系统本身」（agent/路由/审批门拓扑），与结构化「数据」的 GraphRAG 回答不同问题、可共存；核心原则是代码定边、模型定节点内，用结构分离提升结果确定性。
