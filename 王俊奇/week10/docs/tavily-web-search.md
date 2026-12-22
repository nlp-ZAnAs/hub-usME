# 联网检索工具调研方案（含行情查询）

## 目标

让 Agent 通过 Tavily 在互联网上查找资料，并与已有的 `search_report`（本地年报）、`query_graph`（图谱）明确分工。除一般外部信息外，还要支持**联网查股价**：用 `topic=finance` 拿财经结果，并把发布时间一起返回，供模型判断时效。

## 接口调研（Tavily Search API）

- 地址：`POST https://api.tavily.com/search`
- 鉴权：`Authorization: Bearer <TAVILY_API_KEY>`，Key 从环境变量 `TAVILY_API_KEY` 读取，不写入代码。
- 请求体（JSON）：`query` 必填；`search_depth=basic`；`max_results` 默认 5（工具侧封顶 10）；`topic` 取 `general` / `news` / `finance`；`time_range` 可取 `day` / `week` / `month` / `year`；`include_published_date` 布尔；`include_answer` 可取 `false` / `basic`；`include_raw_content=false`。
- 响应：`results[]`，每条含 `title`、`url`、`content`（摘要）、`score`、`published_date`；另有顶层 `answer`。
- 失败：HTTP 非 2xx / 超时归为 `exec_error`；空 `results` 归为 `empty`，与接口故障区分。

## 设计要点

1. 工具名 `search_web`，参数 `query`、`max_results`、`search_depth`、`topic`、`time_range`。
2. 路由边界：年报单点事实用 `search_report`；多跳与否证用 `query_graph`；外部资料、近期动态、**行情数字**用 `search_web`。
3. 查行情时显式传 `topic="finance"`，并开启 `include_published_date` 与 `include_answer="basic"`，让模型拿到 concise 回答与来源时间。
4. 返回值沿用统一结构 `{ok, content, error_type, latency_ms, data}`；每条结果带标题、URL、发布时间，便于模型写出「来源 + 时间点」。
5. 摘要截断到 400 字，控制进入上下文的长度；`include_raw_content=false`，避免全文挤爆窗口。
6. 复用 `tools/http_utils.py` 的 Session 与错误分类；`retries=0`，避免失败重试重复计费。
7. 不新增依赖，沿用 `requirements.txt` 中已有的 `requests`。
8. 不提供投资建议、不预测涨跌；这条约束放在 Agent 提示词与工具描述里。

## 提示词分工

- `knowledge/pipeline.py` 的 `SYSTEM_PROMPT` 与 `eval/rag_eval.py` 的 `SYSTEM` 只服务于**年报 RAG**（`/ask`、评测），它们没有网页数据，继续保留「股价无法提供」。
- `harness/react.py` 的 `SYSTEM_PROMPT` 服务 Agent 循环，已允许工具取数；补充「行情用 search_web(topic=finance)、写明来源与发布时间、仍不做建议与预测」。

## 改动范围

- `tools/tavily.py`：增加 `topic`、`time_range`，行情场景返回发布时间与简要回答。
- `tools/registry.py`：更新 `search_web` 的参数与路由描述，修正 `search_report` 中「行情」的去向。
- `harness/react.py`：Agent 工作原则补充行情查询与来源时间要求。
- `service/static/index.html`：说明页把「行情」与「预测/建议」拆成两行，Agent 示例加入股价题。
- Function Call / CLI / MCP 三种模式都从 registry 读取，无需各自改动。
