# week10 · Agent 增加 web_search tool

实现 `web_search`（DeepSeek 联网搜索）工具。

```
用户 prompt → react()
     ▲          │ chat(messages, tools)              ← 只传本轮启用的 tool spec
     │          ├─ 无 tool_calls → 最终回答 + 轨迹
     │          └─ 有 tool_calls → 并发执行 run_tool_call（解析 → 执行）
     └────────── tool 消息（ToolResult JSON）按原序回填 ┘
```

## 目录

```
week10/
├── main.py          # ReAct 循环 + 工具装配 + CLI
├── llm_client.py    # OpenAI 兼容客户端（OpenRouter / GLM 等）
├── trajectory.py    # Step / Trajectory 轨迹结构
└── tools/
    ├── base.py      # ToolResult：统一工具返回
    ├── compare.py   # compare_texts：BERT CrossEncoder 相似度
    └── web_search.py# web_search：DeepSeek 联网搜索（权威来源过滤）
```

## 使用

```bash
pip install -r requirements.txt
```

`.env` 放在 week10/（自动加载；没装 python-dotenv 就 `set -a; source .env; set +a`）：

| 变量 | 必填 | 说明 |
| `WEB_SEARCH_MIN_AUTHORITY` | | 权威度门槛，默认 `3`；`-1` 关闭 |
| `WEB_SEARCH_ALLOWED_DOMAINS` | | 域名白名单，逗号分隔（如 `gov.cn,news.cn`） |

```bash
python main.py -p "..."                                # 默认启用全部工具
python main.py -p "..." --tools web_search             # 只用联网搜索
python main.py -p "..." --tools compare_texts          # 只用文本比对
python main.py -p "..." --tools none                   # 不提供工具（纯 LLM 基线）
python main.py -p "..." --max-steps 5 --trace          # 打印完整轨迹 JSON
```

`--tools` 也可传逗号分隔的多个工具名；启动时只校验已启用工具所需的配置。

## 设计要点

- 所有工具统一返回 `ToolResult`，`to_tool_message()` 转成 `role=tool` 消息；失败也回填给模型，不打断循环
- 同轮多个 `tool_calls` 用 `ThreadPoolExecutor` 并发执行，按 `tool_calls` 原序回填（`pool.map` 等价内置 `map`，保证输入序）
- 参数解析（协议层）与执行（执行层）分层：非法 JSON / 非对象参数不会进入 handler
- `web_search` 结果过滤权威来源：`authority >= 3`，可选域名白名单；检索接口无序过滤参数，先多取再截断
- `compare.py` 模型按路径缓存并加锁，并发首调只加载一次
- 每步记录 `thought/tool/args/observation/ok/latency_ms/tokens`，`to_dict()` 可落 JSON
