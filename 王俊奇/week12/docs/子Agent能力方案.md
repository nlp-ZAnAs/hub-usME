# 子 Agent 能力 调研方案

## 一、目标与硬约束

给 CLI Agent 增加「派发子 agent」能力：父 agent 可把可独立拆分的子任务交给子 agent 并拿回结论。

硬约束（用户明确要求）：

1. 一次任务最多开 **3 个子 agent**；
2. 子 agent **不能再创建子 agent**。

## 二、现状与架构改动

现状：`main.py`（入口 + 流式对话 + 工具循环）、`tools.py`（工具 schema 与执行）、`config.py`（配置与 LLM 客户端）、`skill_registry.py`（skill 注册）。项目内无子 agent 实现。

改动（新增 2 个模块 + 2 个模块瘦身）：

| 文件 | 改动 |
| --- | --- |
| `llm.py`（新） | 从 `main.py` 抽出 `chat()` / `collect_stream()` 与 ANSI 颜色常量。加 `verbose` 参数：子 agent 用 `verbose=False`，过程输出不刷屏。 |
| `prompts.py`（新） | 从 `main.py` 抽出 `build_system_prompt()`；新增 `build_subagent_prompt()`。抽出是为了打断 `main → tools → subagent → main` 的循环依赖。 |
| `subagent.py`（新） | 角色定义、配额计数、子 agent 执行循环。 |
| `tools.py` | 新增 `spawn_subagent` 工具 schema + 实现；新增统一入口 `call_tool(name, raw_args)`。 |
| `main.py` | 改为从 `llm.py` / `prompts.py` 导入；启动时 `configure_subagent(...)` 注入工具与 skill；每轮用户提问开始时 `reset_budget()`。 |

依赖方向：`main → tools → subagent → llm/prompts → config`，无环。

## 三、角色与工具白名单

角色在代码里固定，模型只能选，不能自造：

| 角色 | 职责 | 可用工具 |
| --- | --- | --- |
| `researcher` | 资料调研，输出带来源的事实与要点 | `web_search`、`read_file`、`list_dir`、`current_time` |
| `coder` | 写代码、改文件、执行命令 | `read_file`、`write_file`、`run_command`、`list_dir`、`current_time` |
| `reviewer` | 审查已有产出，输出问题清单 | `read_file`、`list_dir`、`current_time` |

**深度限制靠工具白名单实现，不靠提示词**：子 agent 的 schema 是按角色白名单过滤出来的，`spawn_subagent` 永远不会出现在子 agent 的工具列表里，递归在机制上不可能发生。提示词里再补一句约束只是双保险。

**显示名**：派发时可给子 agent 起短名（如「上海调研」），终端日志按名字区分：`[子agent:上海调研] web_search {...}`；不填则用角色名。名字只影响显示，不影响角色与工具白名单。

## 四、配额（3 个/任务）

- 计数由 `subagent.py` 持有，`reset_budget()` 在**每轮用户提问开始时**重置，即「一次任务 = 一次用户提问」。
- 配额在**派发时**扣减，不因子 agent 失败而退还（避免失败重试把配额刷穿）。
- 超限时返回明确文本让父 agent 自己收尾，不抛异常。

## 五、需要注意的细节

1. **上下文隔离**：子 agent 用独立 `messages`（只有角色提示词 + 任务），不继承父对话历史；只把最终结论回传父 agent，防止上下文爆炸。
2. **只回传结论**：中间过程（模型思考、工具原始输出）不回传，仅结论（截断到 4000 字符）；子 agent 的流式输出用 `redirect_stdout` 收进缓冲区，主终端只打印结论摘要。
3. **失败不中断父流程**：子 agent 抛异常 → 转成错误文本回传（含最后几行过程输出便于排查），父 agent 可自行继续。
4. **轮次独立上限**：子 agent 最多 8 轮工具调用（父 agent 是 100 轮），避免子 agent 自己绕圈烧钱；超限时带着已有内容收尾。
5. **文件写入边界**：`coder` 有 `write_file`，但现有 `resolve_path` 已把相对路径锁在项目根目录内；提示词再约束「不要删改用户已有文件」。
6. **并行派发**：同一轮里多个 `spawn_subagent` **并发执行**（线程池），耗时从 sum 变成 max。配套约束：
   - 终端输出用全局打印锁（`console.emit`）串行化，避免并发花屏；子 agent 的实时工具调用日志仍逐条可见。
   - 配额计数（`_used`）的「检查 + 递增」必须原子化（`BUDGET_LOCK`），否则 3 个并发同时看到 `_used=0` 会一起放行。
   - `OpenAI` 客户端复用是线程安全的，可直接并发调用。
   - 除 `spawn_subagent` 外的工具（读写文件、执行命令）仍按原顺序串行执行，避免并发写同一文件。
7. **模型参数**：子 agent 复用同一个模型与客户端（`config.get_chat_client`），不额外引入模型配置项。
8. **成本放大**：3 个子 agent × 各自 20 轮 = 上百次模型调用；提示词里明确「只在任务真能拆成独立子任务时使用」，并要求模型给出完整任务描述（目标、上下文、期望输出格式），否则子 agent 会因缺上下文而返工。
9. **重复派发**：模型可能对同一任务反复 spawn；配额本身即是上限，提示词再提示「同一子任务只派发一次」。
10. **角色枚举暴露**：工具 schema 里 `role` 用 `enum` 限制，非法角色返回可用角色列表，让模型自我修正。
11. **不传 depth/count 参数**：模型无法通过参数绕过 3 个上限与深度限制。

## 六、可观测性：实时工具调用日志

需求：用户要实时关注子 agent 的工具调用信息。

调整点：

1. **子 agent 只打一行调用流水**：格式 `[子agent:角色] 工具名 参数前 100 字符 -> 结果前 80 字符`。`tools.py` 里各工具的详细块（读取文件全文、命令行输出、搜索结果全文）在子 agent 线程里**抑制**（`console.set_quiet` + `emit_detail`），父 agent 直接调工具时仍按原样详细打印。
2. **为什么不在子 agent 里打印详细块**：详细块是 3 次 `emit`（块头+内容+块尾），锁是逐次打印粒度，并发时 A 的块头与块尾之间会插入 B 的行 → 花屏；而且搜索结果全文会把终端刷爆。
3. **模型思考与正文仍不打印**：子 agent 调 `chat(..., verbose=False)`，思考过程和正文只在最后作为结论回传，避免刷屏。
4. **保留最近 20 条调用记录（trace）**：子 agent 异常时把 trace 尾部附在错误文本里，便于定位卡在哪一步。

## 七、搜索收敛策略（实测后追加）

实测一次「北京/上海/广州今日新闻」任务：3 个子 agent 合计发起 **~34 次 web_search**（每城 11 次），单次返回 5000~14000 字符，累计灌进子 agent 上下文 10 万字符以上，模型被迫反复核实日期，其中一个子 agent 搜完却没来得及产出结论。收敛成四条：

1. **限工具调用总数**：单个子 agent 最多 `SUBAGENT_MAX_TOOL_CALLS = 10` 次工具调用（与模型请求轮次是两个独立上限）。达到上限后：未执行的调用补一条「已达上限，未执行」的 tool 消息（保证 tool_calls 与 tool 消息配对），再追加一条 user 消息**强制收尾**——不带工具跑一次 chat，让它基于已有信息给出结论。
2. **角色 prompt 加搜索纪律**：`researcher` 明确「目标 4 次以内搜索、找到够用的信息就停、优先精确关键词、核对发布日期」。
3. **web_search 返回瘦身**：给模型的结果固定裁到 5 条、每条摘要 200 字、页面正文 1500 字、Tavily 综合答案 300 字。返回给模型的内容瘦身后，模型不用在噪音里翻找，轮次自然下降。
4. **深度默认 basic**：`config` 默认已是 `basic`；在角色纪律与父 agent 提示词里写明「结果明显不足时才升 advanced」。模型若仍频繁用 advanced，由第 3 条的体积裁剪兜住。

## 八、网页正文抓取与一轮内并发

1. **`web_extract` 工具**（Tavily extract）：搜索结果只有标题和链接时用它抓正文，避免子 agent 拿 URL 去调 `read_file`（只认本地路径）。一次最多 3 个 URL、每页正文 3000 字；放进 `researcher` 白名单。同时 `read_file` 对 `http://` / `https://` 开头的路径直接拦截并提示「这是网页链接，请用 web_extract」——消除误用场景，而不是加了兜底再报错。
2. **子 agent 一轮内的多个 tool_call 并发**：`READ_ONLY_TOOLS = {web_search, web_extract, read_file, list_dir, current_time}` 彼此无依赖，一轮里并发执行（`MAX_PARALLEL_TOOLS = 4`）；`write_file` / `run_command` 仍按顺序执行，避免并发写同一文件。结果与调用一一对应、顺序不变。
3. **线程池里的静音状态要继承**：worker 线程不会自动继承 `thread-local` 的 quiet 标记，`_run_one` 显式继承调用线程的状态，否则并发时又会把工具详细块刷到终端。

## 九、终端输出的统一截断

所有打印统一走 `console.py`，任何一条打印都有上限，避免刷屏影响日志分析：

| 通道 | 上限 | 说明 |
| --- | --- | --- |
| `emit()` / `emit_detail()` 单条内容 | `EMIT_MAX_CHARS = 300` | 超出部分截断并标注原长度；命令输出、搜索结果全文都走这里 |
| `emit_stream()` 思考过程 | 累计 `STREAM_MAX_CHARS = 8000` | 单块保持完整，累计超限后停止打印并提示一次 |
| `emit_stream()` 回答正文 | 累计 `ANSWER_MAX_CHARS = 50000` | **最终回答在终端完整打印**，这个上限只是异常兜底 |
| 工具调用日志 `[tool] ...` | 100 字符 | 保留原有逻辑 |
| 子 agent 调用流水 `[子agent:角色] ...` | 参数 100 + 结果 80 字符 | 见上一节 |

工具的**返回值**（进入对话历史）不受打印截断影响，截断只作用于终端显示。

## 十、明确不做

- 不做子 agent 再派生（硬约束）。
- 不做跨进程/分布式子 agent，一律同进程内执行。
- 不做任务队列与子 agent 的跨轮复用（每次派发都是全新上下文）。
- 不做旧接口兼容与多套兜底路径。
