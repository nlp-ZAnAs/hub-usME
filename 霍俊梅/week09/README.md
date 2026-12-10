# week09 · 手写 ReAct Agent 与工具调用

不依赖 Agent 框架，用 OpenAI 兼容接口的 function calling 手写 ReAct 循环，
把 week08 的 CrossEncoder（句对语义相似度）包装成 agent 工具。

```
用户 prompt → react() → chat(messages, tools)
                ▲            ├─ 无 tool_calls → 最终回答 + 轨迹
                │            └─ 有 tool_calls → dispatch → compare_texts（BERT 推理）
                └────────── tool 消息（ToolResult JSON）回填 ┘
```

## 目录

```
week09/
├── main.py          # ReAct 循环 + 工具装配 + CLI
├── llm_client.py    # OpenAI 兼容客户端（OpenRouter / GLM 等）
├── trajectory.py    # Step / Trajectory 轨迹结构
└── tools/
    ├── base.py      # ToolResult：统一工具返回
    └── compare.py   # compare_texts：BERT CrossEncoder 相似度
```

## 使用

```bash
uv pip install -r requirements.txt
```

`.env` 放在 week09/（自动加载；没装 python-dotenv 就 `set -a; source .env; set +a`）：

| 变量 | 必填 | 说明 |
|---|---|---|
| `LLM_API_KEY` / `OPENROUTER_API_KEY` | ✅ | 网关 key |
| `LLM_BASE_URL` | | 默认 `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | | 模型名 |
| `COMPARE_BERT_PATH` | ✅ | 预训练 BERT 目录 |
| `COMPARE_CKPT` | ✅ | week08 的 `crossencoder_best.pt` |
| `COMPARE_THRESHOLD` | | 相似阈值，默认 `0.8` |

```bash
python main.py -p "判断 '如何办理护照' 和 '护照怎么申请' 是否语义相似"
python main.py -p "..." --max-steps 3
python main.py -p "..." --trace        # 打印完整轨迹 JSON
```

单独测试工具：

```bash
python tools/compare.py --bert_path /path/to/bert-base-chinese \
  --ckpt ../week08/outputs/checkpoints/crossencoder_best.pt "如何办理护照" "护照怎么申请"
```

## 设计要点

- 所有工具返回 `ToolResult`，`to_tool_message()` 直接转成 `role=tool` 消息
- `dispatch()` 永不抛异常，失败也回填给模型，不打断循环
- 工具是纯函数，配置在入口读取
- `compare.py` 按路径缓存模型，多次调用只加载一次
- 每步记录 `thought/tool/args/observation/ok/tokens`，`to_dict()` 可落 JSON

## TODO
- 只有一个工具，handler 直接写在 `main.py`；工具变多时再抽注册表
- `--trace` 与日志共用 stdout
