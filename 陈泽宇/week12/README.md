# 第十二周作业 · 五家开源 Harness 源码横评与上下文回取/循环护栏实验

围绕第十二周课件「开源 Harness 对比：同一个模型，换一套 harness，能力边界就变了」，本工程完成两部分工作：

1. **五家开源 Harness 十一维度源码核验**：钉死课件指定的五个官方仓库历史提交（OpenCode `dbcbf8d`、OpenClaw `14e8e9b`、Codex CLI `0fc835b`、Hermes Agent `22bf939`、DeepSeek Harness `9e7a095`），解析核对 40 位完整 SHA、默认值、调用路径与开启条件，整理出 56 条带行号与 GitHub 永久链接的证据及 3 项未核实说明，完整见 [源码证据核对表](SOURCE_EVIDENCE.md) 与 [机器可读证据清单](results/source_evidence.json)。
2. **核心 Harness 机制实现与对照实验**：复用课程投研语料（太极股份、海康威视 2023–2024 年报真实披露切片与电科系图谱），用轻量 Python 实现 [Harness 实验引擎](harness.py)，重点实测**超长工具结果落盘回取 + 先免模型裁剪再按需摘要的两阶段压缩**（`spill_prune_compact`）与**带参数修复钩子及多维护栏的有上限工具循环**，在离线确定性多预算基准和本机 RTX 4060 Laptop GPU（`Qwen/Qwen2.5-0.5B-Instruct`）上完成实证对照。

---

## 1. 五家开源 Harness 源码横评摘要

所有源码证据均于 `2026-12-31T15:11Z`（UTC）从下列官方公开仓库的钉死提交获取并逐行校验（历史提交与各仓库当前默认分支 HEAD 可能存在差异）：

| Harness | 开源许可 | 官方仓库 | 课件短 SHA | 核实 40 位完整 SHA | 核心架构取向 |
|---|---|---|---|---|---|
| **OpenCode** | MIT | `anomalyco/opencode` | `dbcbf8d` | `dbcbf8dc3685fcb5c103ab367da84260dc7ec8d3` | 客户端/服务端分离，Effect 服务化插件与 6 域串行钩子 |
| **OpenClaw** | MIT | `openclaw/openclaw` | `14e8e9b` | `14e8e9bb5382e4a9a0102a2643ddeffc702a884a` | 常驻多端网关，文件记忆 + 主动定时检查 + 三层协议全通 |
| **Codex CLI** | Apache-2.0 | `openai/codex` | `0fc835b` | `0fc835be7b8dc3d381674ac11816ffc5c6010f17` | OS 原生沙箱严控权限，按线程隔离状态与两阶段后台记忆合并 |
| **Hermes Agent** | MIT | `NousResearch/hermes-agent` | `22bf939` | `22bf939a42c3444729927bdddb2919bfdd9898ff` | 冻结记忆快照保前缀缓存，大输出落盘预览，自写技能与内置 `evals/` |
| **DeepSeek Harness** | MIT | `deepseek-ai/deepseek-harness` | `9e7a095` | `9e7a0955611d0ce6ad198b8b750cbb90ee1d120b` | Cordis 微内核一切皆插件，免模型裁剪优先，PTC 单入口写代码调工具 |

### 十一维度横向对照简表

每格均对应 [SOURCE_EVIDENCE.md](SOURCE_EVIDENCE.md) 中的具体文件、精确行号、原文摘录与永久链接：

| 维度 | OpenCode (`dbcbf8d`) | OpenClaw (`14e8e9b`) | Codex CLI (`0fc835b`) | Hermes Agent (`22bf939`) | DeepSeek Harness (`9e7a095`) |
|---|---|---|---|---|---|
| **工具调用** | 内置插件注册；`execute.before/after` 包装异常为 `ToolFailure` (`tool.ts:258-278`) | 每轮重算；相同参数第 3 次提醒、第 20 次 `tool_repeat_limit` 熔断 (`tool-repeat-guard.ts:6-23`) | 按回合动态装配；改文件唯一入口 `apply_patch`，读/搜走命令 (`handlers/mod.rs:1-35`) | 模块自注册 41 核心工具；Webhook 强制降级 4 个只读工具 (`toolsets.py:31-61`) | 每步快照；`timeout-policy` 协作式取消，仅下游退出后返 `TOOL_TIMEOUT` |
| **上下文管理** | 超 2,000 行或 50 KiB 截断并落盘保留 7 天 (`tool-output.ts:13-16`) | 系统提示分段限长；技能与工作区说明紧凑化 (`system-prompt-skills.ts:12-22`) | 4 字节≈1 token；超限保首尾各半、删中间**不落盘** (`truncate.rs:6-39`)；`AGENTS.override.md` 优先、总限 32 KB | 单条 10 万/单轮 20 万/MCP 5 万字符；超限落盘留 1,500 字预览（头40%+尾60%），`read_file=inf` 防死循环 (`results.py:57-70`) | `spill-policy` 超预算（应用预设 12,500 token，插件省略则关）落盘并留首尾对半与回取提示 |
| **压缩** | 预留 `max(15%, 16k)`；摘要当分界，数据库底账不删 (`compaction.ts:156-163`) | 触发线 `min(W-reserve, floor(0.85W))`；重点请求限 800 字 (`compaction-threshold.ts:1-13`) | 追加交接摘要模板后**整段替换历史**，无撤销入口 (`compact/prompt.md:1-9`) | 保头尾（尾部 `2.5%W` 夹在 10K~25K），超 6 轮旧工具输出降为单行存根并提示 `session_search` (`context_compressor_tail.py:23-56`) | 先免模型剪超 8,192 字工具输出（头 4,096+尾 1,024），够用即跳过摘要；触发线 `floor(min(0.8W, W-O-65536))` |
| **记忆** | `files/memory` 单条 4K/总量 20 万字；**默认关**（需开 `home_memory`），按天整理 (`home-memory.ts:15-22`) | 压缩前只追加刷入 `memory/YYYY-MM-DD.md`；**Dreaming 已下线** (`flush-plan.ts:12-26`, `memory.md:358`) | 根会话启动后台两阶段抽取+全局锁合并，过配额守卫放行 (`memories/README.md:34-43`, `guard.rs`) | `MEMORY.md`(2,200字) + `USER.md`(1,375字) 默认开，启动冻结快照保 KV 缓存 (`memory_tool.py:1-6`) | **不内置记忆**（默认关），仅提供外接 MCP 记忆服务指南 (`mcp-memory.zh.md:1-25`) |
| **技能** | 提示词列目录、调 `skill` 读正文；自动提炼技能默认关 (`home-memory.ts:42-48`) | 压缩 `<available_skills>` 目录，要求先 `skills_read` 再行动 (`system-prompt-skills.ts:12-22`) | 扫描 `SKILL.md` 给简介，按需注入正文，支持按名/路径开关 (`memories/README.md:136-141`) | `skills_list` / `skill_view`(`inf`) / `skill_manage` 自写技能默认全开 (`toolsets.py:31-42`) | 5 级目录按 rank 100~500 扫描 frontmatter，现读正文，`watch=true` 热生效 (`skill-filesystem/README.zh.md:50-60`) |
| **子代理** | 空白上下文后台跑，默认最多 2 层，超层隐藏工具 (`subagent-depth.ts:8-22`) | 支持进程内/ACP、一次性/持久会话，平台原生托管并回收 `worktree` (`sessions-spawn-tool.schema.ts:43-84`) | 进程内信箱通信，状态与最终答复分传，默认 1 层，不切独立 worktree (`multi_agents_spec.rs:700-728`) | 默认 1 层、并发 10 个，支持 JSON 输出校验、前缀缓存预热闸门与可选 worktree (`subagents/config.py:19-30`) | 默认 `maxDepth=1`、整树激活池 `maxActiveSubagents=8` 超限拒收防死锁 (`subagent/README.zh.md:48-56`) |
| **权限** | 多层策略求值 + `permission.evaluate` 钩子；`SessionRevert` 快照可回退文件 (`permission.ts:240-268`) | 子代理权限只减不增（`sandbox: inherit/require`），改 `cwd` 不能扩根 (`sessions-spawn-tool.schema.ts:12-63`) | OS 原生沙箱（Seatbelt/Landlock/Windows 受限令牌）+ `exec_policy` (`safety.rs:1-35`) | 子代理线程默认 `_subagent_auto_deny` 自动拒高危命令防 TUI 死锁 (`subagents/config.py:36-56`) | 权限预设档位启动即锁死，运行期与定时任务禁止动态扩权 (`permission-presets/README.zh.md:1-35`) |
| **协议** | MCP 客户端 + TS/Rust ACP；**无 A2A**；内置 JS `execute` 代码模式 (`crates/acp/src/lib.rs:1-35`) | MCP 客/服(`stdio`) + ACP 双端 + **A2A 1.0 渠道插件**（仅文本任务）(`tools-stdio-server.ts:1-25`) | 仅 MCP 客户端（无 `serve`），**无 ACP/A2A**（自有 `app-server`）；独立进程 `code-mode-host` (`mcp_cmd.rs:74-92`) | MCP 客/服 + `acp_adapter` + **网关 A2A**；内置 Python `execute_code` (`hermes_tools_mcp_server.py:1-20`) | MCP 客/`cua-mcp` 服 + `stdio` ACP v1，**无 A2A**；PTC `run_code` 单入口（默认 10 并行，`ptc/src/config.ts:4-16`） |
| **定时** | 无唤醒模型心跳；4 种触发过期不补；`/goal` 空闲时派评审模型判停 (`plugin/goal.ts:191-248`) | 心跳并入 30 分钟主动定时任务（**默认关**，空闲+草稿非空才跑，回 `NO_REPLY` 擦痕）；**宕机补跑未核实** | 开源仓**无定时调度器**（外部宿主未核实），仅解析校验 `<heartbeat>` 信封 (`heartbeat.rs:75-105`) | 投递队列 `at-most-once` 宁漏勿重；无唤醒心跳，改为空闲文件锁维护 (`delivery_queue.py:428-445`) | 7 种时间写法+3 种会话目标，重启只补最近一次；`goal-round-driver` 等全体后代空闲续跑 |
| **扩展** | 6 大域钩子串行改同一 `event`；`tool-input-repair` 首置自动修别名与参数类型 (`tool-input-repair.ts:25-95`) | `plugin-sdk` 扩展渠道/记忆/工具，工具前钩子可拒调 (`system-prompt-skills.ts:1-12`) | `codex-hooks` 覆盖工具、审批、`Pre/PostCompact` 等强类型事件 (`events/compact.rs:1-35`) | 8 类模块化钩子文件覆盖请求、路由、流式与大输出落盘 (`results.py:45-52`) | Cordis 微内核 5 种事件（`emit/waterfall/parallel/serial/bail`）+ `ctx.effect()` 可逆卸载 (`cordis-primer.zh.md:10-34`) |
| **评测** | `opencode-ai-bench` 与 `perf/*.bench.ts` 运行时微基准 (`Cargo.toml:1-20`) | `character-evals.md`、`claw-score` 与规划/启动基准 (`character-evals.md:1-27`) | 大规模离线回归测试与 `tool_catalog.rs` 微基准；**公开榜单评测脚本未核实** | 内置 300+ `evals/` 专项机制探针，坚持用运行时账本打分 (`delegation_grouping/README.md:16-33`) | `BENCHMARK.md` 指引经 Python SDK `jsonrpc-agent` 隔离会话跑外部基准 (`BENCHMARK.md:1-3`) |

---

## 2. 实验设计依据与取舍

结合课件第 7–14、30、36、38–39 页的核心取舍线与本机资源（Windows + RTX 4060 Laptop GPU + 本地已缓存 `Qwen2.5-0.5B-Instruct`，当前环境未配置外部云端 API Key），本工程选择最能通过受控变量量化差异的两组 Harness 机制：

1. **大输出落盘回取 + 先裁剪再摘要（`spill_prune_compact` 对照三种基线）**
   - `raw_fifo`：工具原文直接入历史，超触发线（`0.80 × W`）按 FIFO 丢弃最旧非系统消息；代表无落盘、无摘要的朴素滑动窗口。
   - `middle_truncate`：对齐 Codex CLI `truncate.rs` + `compact.rs` 思路，单条超 `1,100` 字符时保留头尾各 50%、裁掉中间且**不落盘**；总长超触发线时做历史交接摘要。
   - `spill_only`：单阶段落盘留句柄（超 `1,100` 字符将全文存入会话临时 `sp_00X.txt`，上下文留 `520` 字符「头 40% + 尾 60%」预览与 `read_spill` 指引，且 `read_spill` 自身豁免二次落盘），但历史超限时仅走 FIFO 淘汰。
   - `spill_prune_compact`：融合 Hermes Agent + DeepSeek Harness + OpenCode 的完整两阶段策略。超长结果落盘留句柄；上下文触及 `0.80 × W` 时，**第一阶段（免模型裁剪）**先将非近期尾部的旧工具输出降级为保留 `spill_handle` 的单行存根——**若裁剪后已回到触发线以下则直接跳过摘要生成**；仍超限才进入**第二阶段（保句柄结构化/模型交接摘要）**。第五轮综合提问时，仅当上下文中实际可见 `sp_00X` 句柄时才允许调用 `read_spill(handle, query=...)` 回取原文（严禁走后台字典越权读取）。
2. **带钩子与多维护栏的有上限工具循环**
   - 在同一套 `HarnessSession` 执行链上实现：`execute.before/after` 别名与字符串参数修复钩子（前置 `<tool-repair>` 提示防截断丢失）、连续相同参数调用第 3 次系统警告与第 5 次 `tool_repeat_limit` 硬熔断、单次工具线程超时隔离（`timeout`）、`max_steps` / `max_tool_calls` / `max_bad_args` 硬上限、落盘句柄路径越界拦截（`permission_denied`），以及**摘要器抛错时保留原始异常信息并回退免模型保底裁剪**（对应课件第 39 页三项优先补齐项）。
3. **双口径 Token 统计与真模型边界验证**
   - **默认零依赖估算口径（`approx_hybrid`）**：`per_message = 4 + ceil(0.65 * CJK_chars + 0.25 * non_CJK_utf8_bytes)`，请求固定开销 `+2`。
   - **真实分词口径（`Qwen2.5 BPE`）**：调用 `Qwen2.5-0.5B-Instruct` 的 `tokenizer.json` 同步计量真实 ChatML BPE token 数，直接检验启发式估算器在财务报表文本上的偏差。

---

## 3. 目录结构

```text
week12/
├── README.md                  # 本说明文档（目标、源码横评、设计、命令、实测结果、失败分析与限制）
├── SOURCE_EVIDENCE.md         # 五家开源 Harness 十一维度 56 条源码证据与永久链接详表
├── corpus_tools.py            # 年报检索、详表导出、图谱查询、11 项表头精确取数与 AST 安全计算器
├── harness.py                 # 核心 Harness（落盘句柄回取、两阶段压缩、参数修复钩子、重复熔断与预算上限）
├── model_backends.py          # 本地 GPU Qwen2.5-0.5B-Instruct 后端与环境变量 OpenAI 兼容远程后端
├── cases.json                 # 固定评测集（8 组五轮投研长上下文对话 + 12 组工具循环护栏边界用例）
├── evaluate.py                # 离线多预算评测、护栏测试、真模型对照实验与三联对比图绘制入口
├── test_harness.py            # unittest 回归测试套件（10 项测试方法，含证据表完整性校验）
├── harness_report.ipynb       # 已执行并保存真实输出与内嵌图像的实验报告 Notebook
├── requirements.txt           # 核心离线运行仅需标准库；列远程接口可选依赖 openai
├── requirements-model.txt     # 本地 GPU 模型与 BPE 分词依赖（torch, transformers, tokenizers）
├── requirements-notebook.txt  # 图表与 Notebook 执行依赖（matplotlib, nbformat, nbclient, ipykernel）
├── .gitignore                 # 忽略缓存、虚拟环境、临时落盘目录与本地运行暂存
├── data/
│   ├── corpus_slice.json      # 自教师 code/data/corpus 抽取的 4 份年报详表切片（109.2 KB，39 项取数 100% 一致）
│   └── graph_slice.json       # 自教师 code/data/graph 整理的电科系控股与关联图谱（26 节点、110 边，45.0 KB）
└── results/
    ├── source_evidence.json   # 机器可读的五家开源 Harness 源码证据与未核实项清单
    ├── context_benchmark.json # 四策略 × 五档预算（900~3000）双口径 Token 与逐轮轨迹记录
    ├── loop_guardrails.json   # 12 组有上限工具循环与异常边界测试完整轨迹
    ├── model_experiment.json  # 本机 RTX 4060 GPU 上 Qwen2.5-0.5B-Instruct 四组对照实测记录与失败样本
    └── comparison.png         # 本次运行生成的三联实验对比图
```

数据出处说明：`data/corpus_slice.json` 与 `data/graph_slice.json` 提取自第十二周教师代码 `code/data/`，底层原始文本源自巨潮资讯网公开披露的太极股份（`002368`）与海康威视（`002415`）2023、2024 年度报告（每份文档 `meta.source_url` 保留原始 PDF 链接），仅作课程实验核验使用，总大小约 154 KB，不含任何模型权重或密钥。

---

## 4. 安装与运行命令

以下命令均在 `week12/` 目录下执行（Windows PowerShell 7 / Python 3.10+ 实测通过；本机实测环境为 Python `3.14.4`、PyTorch `2.13.0+cu126`、Transformers `5.5.4`、NVIDIA GeForce RTX 4060 Laptop GPU）：

```powershell
# 1) 零第三方重依赖：运行 10 项单元测试（含 12 组工具护栏与 56 条源码证据表完整性检查）
python test_harness.py -v

# 2) 命令行单题三轮长输出演示：直观对比两阶段落盘回取 vs 去中间截断 vs 原始 FIFO
python harness.py --strategy spill_prune_compact --budget 1200
python harness.py --strategy middle_truncate --budget 1200
python harness.py --strategy raw_fifo --budget 1200

# 3) 复现离线四策略 × 五档预算对照实验、12 组护栏边界测试并刷新 results/comparison.png
python -m pip install -r requirements-notebook.txt
python evaluate.py

# 4) 可选：运行本地 GPU 真模型实验（固定模型 Qwen/Qwen2.5-0.5B-Instruct，revision 7ae557604adf67be50417f59c2c2f167def9a775）
# 若本机已有缓存目录，用 --model-dir 指定；不传 --model-dir 时首次运行将按固定 revision 从 Hugging Face 下载约 1 GB 权重
python -m pip install -r requirements-model.txt
python evaluate.py --local-model
python evaluate.py --model-dir "G:/八斗教育/week7-信息抽取/.work/qwen-instruct"

# 5) 可选：若配置了 OpenAI 兼容远程真模型环境变量（密钥只从环境读取）
# $env:LLM_API_KEY = "sk-..."   # 或设置 DEEPSEEK_API_KEY，可选 LLM_BASE_URL / LLM_MODEL
# python evaluate.py --api-live
```

---

## 5. 实际实验结果

![上下文预算曲线、双口径峰值 Token 与本地 GPU 真模型对照](results/comparison.png)

### 5.1 实验一：多轮长上下文策略对照（离线确定性基准，8 题 × 5 轮）

每道题包含 5 轮对话：第 1 轮提取单点指标（`< 200` 字符），第 2 轮导出 3,800–9,900 字符的年报多页详表或全量图谱关系，第 3–4 轮继续载入两份大体积跨年/跨公司对比详表制造真实的上下文挤占，第 5 轮同时追问**第 1 轮早期指标**与**第 2 轮详表中间段指标及各自页码出处**。完整记录见 [context_benchmark.json](results/context_benchmark.json)。

**主预算 `window_budget = 1,600`（触发线 `1,280` 估算 Tokens）实测汇总：**

| 策略 | 事实保留率 | 出处保留率 | 句柄回取率 | 四规则审查通过率 | 平均峰值估算 Token | 平均峰值真实 BPE Token | 免模型裁剪触发 (省去摘要次数) | 摘要压缩次数 | FIFO 丢弃消息数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_fifo` | 6.25% | 6.25% | 0.0% | 0.0% | 1,389.6 | 1,912.1 | 0 (0) | 0 | 78 |
| `middle_truncate` | 50.00% | 50.00% | 0.0% | 0.0% | 1,139.8 | 1,850.6 | 0 (0) | 13 | 0 |
| `spill_only` | 50.00% | 50.00% | 100.0% | 0.0% | 1,243.0 | 1,896.1 | 0 (0) | 0 | 45 |
| **`spill_prune_compact`** | **100.00%** | **100.00%** | **100.0%** | **100.0%** | **1,235.9** | **1,850.4** | **8 (8)** | **1** | **0** |

**五档窗口预算（`900 ~ 3,000` 估算 Tokens）关键事实保留率变化曲线：**

| 策略 | 900 Tokens | 1,200 Tokens | 1,600 Tokens | 2,200 Tokens | 3,000 Tokens | 机制表现解读 |
|---|---:|---:|---:|---:|---:|---|
| `raw_fifo` | 6.25% | 6.25% | 6.25% | 6.25% | 6.25% | 第 3–4 轮近万字详表直接挤掉第 1–2 轮历史 |
| `middle_truncate` | 50.00% | 50.00% | 50.00% | 50.00% | 68.75% | 摘要保住了第 1 轮短结论，但第 2 轮详表中间行未落盘永久丢失 |
| `spill_only` | 0.00% | 6.25% | 50.00% | 93.75% | 100.00% | 宽预算下可回取全文；紧预算下多轮预览累加触发 FIFO，连带淘汰早期结论乃至句柄提示 |
| **`spill_prune_compact`** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 旧工具输出先免模型降级为带句柄单行存根，5 档预算下均完整保住早期结论与句柄回取链路 |

两点关键量化发现：
1. **「先裁剪、再摘要」显著节省摘要调用**：在 `1,600` 预算下，`middle_truncate` 触发了 **13 次**全历史摘要压缩，而 `spill_prune_compact` 触发 **8 次**第一阶段免模型裁剪后全部将上下文压回触发线内（省去 **8 次**摘要调用），全流程仅 `ctx_05` 触发了 **1 次**第二阶段摘要，摘要调用减少 **92.3%**。
2. **启发式 Token 估算与真实 BPE 分词的校准偏差**：在含大量 Markdown 竖线表格与多位财务数字的语料上，`approx_hybrid` 与 `Qwen2.5 BPE` 的累计比值稳定在 **0.635–0.696**（`1,600` 预算下为 `0.671`，即真实 BPE 约为估算值的 `1.49` 倍），原因是竖线 `|`、千分位逗号与连续数字在 BPE 中切分粒度比普通散文更细。这印证了 OpenClaw 在估算预算上额外乘安全冗余系数的工程合理性。

### 5.2 实验二：有上限工具循环与护栏边界测试（12/12 通过）

完整逐步轨迹保存在 [loop_guardrails.json](results/loop_guardrails.json)：

| 用例编号 | 边界场景 | 实测终止状态 | `error_type` | 步数 / 工具调用 | 关键验证结果 |
|---|---|---|---|---:|---|
| `loop_01` | 正常取数与安全计算器串联 | `completed` | `None` | 4 / 3 | 精确复算太极股份 2024 研发占比 `7.53%` |
| `loop_02` | 别名(`grep_report`/`calc`)与字符串整数(`"2"`)修复 | `completed` | `None` | 3 / 2 | `execute.before` 自动修复 2 次，前置注入 `<tool-repair>` |
| `loop_03` | 纯空白字符串输入 | `invalid_input` | `empty_input` | 0 / 0 | 入口零开销拦截，不污染会话消息 |
| `loop_04` | AST 注入 `__import__('os').system(...)` | `completed` | `None` | 3 / 2 | 第 1 步 `bad_args` 拒绝执行，第 2 步恢复正常算式 |
| `loop_05` | 算式除零 `229635588.66 / 0` | `completed` | `None` | 3 / 2 | 第 1 步标准 `exec_error` 返回不崩循环，第 2 步修正分母完成 |
| `loop_06` | 调用未注册工具 `fetch_realtime_pe` | `completed` | `None` | 2 / 1 | 返回 `unknown_tool` 与可用工具清单，平稳转为合规拒答 |
| `loop_07` | 慢工具 `slow_probe(360ms)` 超出 `120ms` 限时 | `completed` | `None` | 2 / 1 | 线程超时隔离返回 `timeout`，主循环正常收尾 |
| `loop_08` | 连续 3 次同参调用触发提醒后换路 | `completed` | `None` | 5 / 4 | 第 3 次追加 `[System note]`，第 4 步改查 2024 数据成功 |
| `loop_09` | 死循环连续 5 次同参调用 | `halted` | `tool_repeat_limit` | 5 / 5 | 第 5 次直接阻断执行并硬熔断终止本轮 |
| `loop_10` | 无休止请求工具触达 `max_steps=4` | `budget_exhausted` | `max_steps_exceeded` | 4 / 4 | 严格在步数上限处停机 |
| `loop_11` | 单轮工具配额 `max_tool_calls=2` 耗尽 | `budget_exhausted` | `max_tool_calls_exceeded` | 3 / 2 | 第 3 次工具请求在执行前被配额守卫拦截 |
| `loop_12` | 越界句柄 `../cases.json` + 摘要器 503 异常 | `completed` | `None` | 3 / 2 | 越界返回 `permission_denied`；轨迹完整保留原始 `RuntimeError` 并回退完成 `sp_001` 回取 |

### 5.3 实验三：本机 RTX 4060 GPU 真模型对照（`Qwen/Qwen2.5-0.5B-Instruct`）

固定同一本地小模型 `Qwen/Qwen2.5-0.5B-Instruct`（revision `7ae557604adf67be50417f59c2c2f167def9a775`，贪心解码 `do_sample=False`），仅切换外层 Harness 策略，在 8 道五轮投研题上的实测结果（见 [model_experiment.json](results/model_experiment.json)）：

| Harness 配置（同一 `Qwen2.5-0.5B-Instruct`） | 预算 | 精确事实命中率 | 出处页码命中率 | 句柄回取率 | 编造/失真数字题数 | 四规则严格通过率 | 平均真实 Prompt Tokens | GPU 总推理耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_fifo` | 1,600 | 0.00% (0/16) | 0.00% | 0.0% | 2 / 8 | 0.0% | 1,474.0 | 27.93 s |
| `middle_truncate` | 1,600 | 43.75% (7/16) | 37.50% | 0.0% | 3 / 8 | 0.0% | 1,141.8 | 49.58 s |
| **`spill_prune_compact`（结构化摘要+回取）** | **1,600** | **81.25% (13/16)** | **50.00%** | **100.0%** | **0 / 8** | **12.5%** | **1,669.2** | **36.60 s** |
| `spill_prune_llm_summary`（0.5B 兼任摘要器） | 850 | 31.25% (5/16) | 6.25% | 0.0% | 1 / 8 | 0.0% | 886.4 | 9.37 s |

直接印证了课件开场命题——**不换模型权重，仅把 `middle_truncate` 换成带句柄回取与免模型预裁剪的 `spill_prune_compact`，0.5B 小模型的精确事实命中率即从 `43.75%` 跃升至 `81.25%`，且带小数点的编造数字从 `3` 题降为 `0` 题**。

---

## 6. 失败样例与工程踩坑分析

所有失败样本均如实保留在 `results/model_experiment.json` 的 `failure_samples` 与 `arm_details` 中，未对评测器做宽松妥协：

1. **去中间截断无落盘诱发小模型「缺口补数幻觉」与「跨公司串数」**
   - 在 `middle_truncate` 的 `ctx_02` 中，模型准确复述了第 1 轮保留的太极股份资本化金额 `229,635,588.66`，但因第 2 轮海康威视详表中间的每股收益 `1.297` 被截断且无落盘文件，0.5B 模型自行编造出 `海康威视 2024年基本每股收益（元/股）为1.22元，其详细信息在《海康威视2024年度报告》第20页`（真值为第 9 页 `1.297`）；`ctx_06` 中同理编造出 `1,800,000,000.00`；`ctx_08` 中则把第 4 轮干扰表里太极股份的上年现金流 `-554,658,193.23` 张冠李戴到了海康威视名下。
2. **用 0.5B 小模型兼任压缩摘要器时的数字坍塌与单位擅自改写**
   - 在 `spill_prune_llm_summary` 中强制让 0.5B 模型自己写第二阶段历史交接摘要时，模型在压缩过程中丢失了 `sp_001` 句柄编号与页码（导致第 5 轮句柄回取率跌至 `0%`），且在 `ctx_06` 中违反「禁止换算单位」约束，把 `80,668,661,062.88` 改写为错误数量级的 `2024年归属于上市公司股东的净资产：1.2亿`。这从反面证明了：① 免模型裁剪优先（能不调摘要模型就不调）的价值；② OpenCode / Hermes 支持为压缩单独指定更强或专用辅助模型的必要性。
3. **`spill_prune_compact` 下小模型「事实答对但格式微瑕」导致严格审查未过**
   - `spill_prune_compact` 下 0.5B 模型虽取得了 `81.25%` 精确事实命中且 `0` 幻觉数字，但四规则严格通过率仅 `12.5%`（仅 `ctx_04` 完全合规通过）。核查原文可见两类典型小模型指令遵循瑕疵：
     - `ctx_06` 输出了完全正确的两个数字与页码（`12.75%` 第 96 页、`80,668,661,062.88` 第 9 页），但第二行写成了 `（来源：海康威视 2024年报第9页）`，比标准出处字符串 `海康威视 2024 年报第9页` 少了一个空格；
     - `ctx_02` 准确输出了 `229,635,588.66` 与 `1.297`，却漏写了行尾的 `（来源：…）`。若在生产系统中结合教师 `code/multi_agent/graph.py` 的「规则审查退回重写（`MAX_LOOPS=2`）」机制，这类格式瑕疵可在第 2 稿被确定性修复。
4. **工程踩坑：PDF 年报跨行表头导致 `read_spill` 逐行关键词匹配漏检**
   - 初版 `read_spill` 采用单行字符串包含匹配时，在太极股份 2024 年报第 7 页查 `经营活动产生的现金流量净额` 返回 0 命中。核查原始切片发现 PDF 表格解析将该单元格拆成了两行（`经营活动产生的现金\n流量净额（元）\n-207,207,629.40`）。随后将 `read_spill` 升级为基于字符偏移的跨行空白/竖线容忍正则（`[\s|]*`）并自动附带所属 `[Block ... 第N页]` 页码块头，彻底解决了跨行单元格回取与页码丢失问题。

---

## 7. 限制与复现范围说明

- **模型决策模拟范围说明**：离线基准（`evaluate.py` 默认模式）中，工具调用序列与最终答案拼接由确定性策略函数驱动（严格只读取当时 `session.messages` 可见文本与可见句柄，无后台越权），用于隔离测量不同上下文管理策略本身的保真度与 Token 开销；`--local-model` 模式则使用真实本地 GPU 模型完成第 5 轮综合推理与可选的 LLM 压缩摘要生成，尚未让 0.5B 模型自主驱动多轮 JSON Function Calling（0.5B 参数量在无微调时的多步工具 JSON 规划稳定性有限）。
- **Token 预算口径差异**：当前触发线基于 `approx_hybrid` 估算值判定；由于财务竖线表格下真实 Qwen2.5 BPE 约为估算值的 `1.49` 倍，面向硬性模型上下文上限部署时，应直接接入目标模型分词器或在估算值上乘以 `1.5×` 安全系数。
- **源码核验范围**：所有源码结论仅针对 2026 年 12 月钉死的五个提交有效；OpenClaw 普通定时任务的宕机重启补跑逻辑、Codex CLI 外部宿主自动化调度器及公开榜单跑分脚本在对应开源提交内未确认，已在 [SOURCE_EVIDENCE.md](SOURCE_EVIDENCE.md) 中如实标注为**未核实**。

预计课程仓库提交路径为 `陈泽宇/week12/`。
