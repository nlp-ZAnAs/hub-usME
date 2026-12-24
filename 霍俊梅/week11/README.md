# week11 · 记忆与技能

在 week10 的 ReAct Agent 上增加 **skills（渐进式披露）** 与 **交互式多轮会话**。

```
用户输入 → react() ReAct 循环（可多轮）
   ├─ system: 常驻 skill 索引（name + description）
   ├─ 模型调 load_skill(name)         → 读回 SKILL.md 正文
   ├─ 模型调 run_skill_script(...)    → 执行 skill 自带脚本
   ├─ 模型调 web_search / write_file  → 其他工具
   └─ 无 tool_calls → 最终回答（写入 history，供下一轮使用）
```

## 目录

```
week11/
├── agent.py            # ReAct 循环 + 交互式 REPL + 工具装配 + trace
├── skills.py           # skills 扫描 / system prompt / load_skill / run_skill_script
├── llm_client.py       # OpenAI 兼容客户端
├── trajectory.py       # Step / Trajectory
├── tools/
│   ├── base.py         # ToolResult
│   ├── web_search.py   # DeepSeek 联网搜索
│   └── write_file.py   # 写文件（限定 outputs/，默认不覆盖）
└── skills/
    ├── ai-news-daily/  # 示例 skill
    └── pptx-summary/   # pptx → 学习笔记（含 scripts/extract_pptx.py）
```

## 使用

```bash
python agent.py                       # 交互模式（多轮，保留上下文）
python agent.py --tools none          # 不带工具，纯 LLM 基线
python agent.py -p "..." --trace      # 单轮模式，trace 存 /tmp
python agent.py --tools web_search,load_skill   # 只启用部分工具
```

交互模式快捷键与命令：

| 输入 | 作用 |
|---|---|
| `/` + Tab | 补全内置命令与 skills |
| `/help` `/skills` | 查看命令 / 列出 skills |
| `/clear` | 清空对话历史（换新话题时用，避免旧上下文污染） |
| `/pptx-summary <file>` | 直接调用某个 skill |
| `/exit` 或 Ctrl-D | 退出 |

`--trace` 把轨迹写到 `/tmp/agent-trace-<时间>-<pid>[-turnN].json`。

## Skill 格式

```
skills/<name>/
├── SKILL.md          # YAML frontmatter: name, description（写清「何时用」）
└── scripts/...       # 可选：SKILL.md 里引用、由 run_skill_script 执行
```

- **渐进式披露**：system prompt 只放索引（几十~几百 tokens），正文调用 `load_skill` 才加载
- `run_skill_script` 只执行 skill 目录内的脚本（拒绝越界路径、无 shell、超时 60s）
- `--tools` 不含 `load_skill` 时不注入 skill 索引；`none` 为纯 LLM 对照

## 环境变量

`.env` 放在 week11/（复刻 week10）：

| 变量 | 说明 |
|---|---|
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | LLM 网关 |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` | `web_search` 用 |
| `SKILLS_DIR` | skill 目录，默认 `skills` |
| `AGENT_OUTPUT_DIR` | `write_file` 输出目录，默认 `outputs` |

## 设计要点

- **会话历史只追加**：多轮下所有 user/assistant/tool 消息留在 history 里；整段对话变长后 token 会线性增长（本讲主题，尚未做压缩）
- **工具边界**：`write_file` 只能写 `outputs/` 内，默认不覆盖；`run_skill_script` 只能跑 skill 内脚本
- **可观测**：每步记录 `thought/tool/args/observation/ok/latency_ms/tokens`，`--trace` 落盘
- **对照实验**：`--tools` 可逐个开关工具，方便消融
