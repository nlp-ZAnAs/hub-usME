# Week 12 · ReAct Agent 与工具调用

用 OpenAI Responses API 实现的最小 ReAct Agent：模型决定调工具 → 执行 → 结果喂回 → 直到给出最终回答。支持 `subagent` 把子任务委派给独立子 Agent，且子 Agent 不能再派生 subagent。

## 文件结构

```
week12/
├── agent.py            # Agent 主循环（ReAct）、工具分发、_run_subagent
├── llm_client.py       # Responses API 封装：chat() 返回 (output_text, tool_calls, usage)
├── trajectory.py       # Trajectory / Step 轨迹数据结构
├── tools/
│   ├── base.py         # ToolResult 统一返回结构
│   ├── web_search.py   # 联网搜索（已注册）
│   ├── subagent.py     # subagent 工具描述 + 子 Agent 系统提示词（已注册）
│   ├── weather.py      # 假天气
│   └── write_file.py   # 写文件到 outputs/（未注册）
├── tests/test_subagent.py    # subagent 机制离线测试
└── data/subagent_eval.jsonl  # 评测问题集
```

## 快速开始

在 `.env` 里配置（或 shell 导出）：

- `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` — 主模型（任何 OpenAI 兼容 Responses 网关）
- `DEEPSEEK_API_KEY` — `web_search` 用（可选）

```python
from agent import Agent

a = Agent()
t = a.run("启动 3 个 subagent，分别查询 2025 年诺贝尔三大科学奖获得者并汇总")
print(t.final_answer)   # 最终回答
print(t.steps)          # 每一步的工具调用记录
print(a.children)       # 子 Agent 的轨迹
```

## 关键设计

- **ReAct 循环**：`llm_client.chat()` 返回 `tool_calls`；`agent.py` 把模型的 `function_call` 原样回填，再跟上 `function_call_output`（`ToolResult.to_tool_message()`），没有 `tool_calls` 时结束。
- **工具**：`TOOL_SPECS`（给模型看的工具描述，Responses API 扁平格式）+ `HANDLERS`（执行函数），返回统一的 `ToolResult`；任何异常都变成失败结果喂回模型，不中断循环。
- **subagent 不能套娃**（两层）：
  1. 能力裁剪：子 Agent 的 `enabled_tools` 里直接去掉 `subagent`——模型看不到这个工具；
  2. 深度闸门：`depth >= max_depth` 时 `run()` 无条件 discard `subagent`，兜底「默认拿到全部工具」的情况。
- **轨迹**：`Trajectory(question, steps, final_answer, total_ms, total_tokens)`，子 Agent 轨迹记在 `agent.children`。

## 测试与评测

```bash
python -m pytest tests/test_subagent.py -q
```

离线测试用 monkeypatch 替换 `llm_client.chat`，不发真实 API 请求。

评测数据 `data/subagent_eval.jsonl` 每行一条：

| 字段 | 说明 |
|---|---|
| `id` | `sa-01` ~ `sa-16` |
| `category` | `delegate` 该委派 / `no_delegate` 不该委派 / `context_trap` 依赖对话上下文 / `boundary` 边界情况 |
| `question` | 问题；`context`（可选）是前置对话 |
| `expect_subagent` | 是否应调用 `subagent` |
| `expect_subagent_calls` | 期望主轨迹里 `tool == "subagent"` 的次数 |
| `answer_must_include` | 答案要点，`|` 表示任选其一 |
| `notes` | 预期理由与检查点 |
