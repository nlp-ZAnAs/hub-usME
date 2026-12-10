# week09 · Agent 与工具（作业区）

> 对应课件：`D:\BaiduNetdiskDownload\week9-Agent与工具`（PPT 52 页 + `code/` 一套可跑的 harness + 自建评测）
> 本周主线：**Agent = Model + Harness —— 给它装一只手（工具 + 循环）**

---

## 目录说明

| 文件 / 目录 | 说明 |
|---|---|
| `第九周-Agent与工具-学习梳理.md` | 本周学习内容的完整梳理：Agent 判据、最小循环与三个坑、循环出口、四类病、失败三态、返回即提示词四规则、三种接法（FC/CLI/MCP）与选型、评测体系（四级 + 双轨 + 溯源率）、实测数字、badcase、踩坑、简历与面试、自测 30 题 |
| （待建）`code/` | 可运行代码快照，从课件 `code/` 复制，**去掉 `__pycache__`** |
| （待建）`outputs/` | 自己跑出来的评测结果与截图 |
| （待建）`代码详解/` | 逐行注讲解副本（只读，跑训练仍用 `code/`） |

---

## 待办清单（按顺序做，每步留一个产物）

1. **环境**：`conda activate py312` → 在 `code/` 里 `pip install -r requirements.txt`（`playwright` / `pymupdf` 不装也能跑 Agent）。
2. **不花钱先验证**：`python -m py_compile main.py`、`python agent_eval/judge/selftest.py`（必须 10/10）、`python modes/cli/toolcli.py quote --symbol 600519 --help`。
3. **配模型**：`LLM_API_KEY` / 可选 `LLM_BASE_URL`、`LLM_MODEL`、`LLM_EXTRA_HEADERS`、`LLM_DISABLE_THINKING=1`（只认环境变量，代码里不写死）。
4. **跑通三种接法（离线优先）**：`--mock` 各跑一次 FC / CLI / MCP，对照轨迹格式是否完全一致；把三条轨迹存成 `outputs/` 下的文本。
5. **亲眼复现失败三态**：查 `sh999999`（empty）、注入 503（exec_error）、注入超时（timeout）；再演一次 `rm -rf` 被白名单挡下。
6. **跑评测记基线**：`run_stage_eval.py` 四组各跑一遍（`function_call` / `cli` / `mcp` / `no_tools`），与课件 `final_20261130` 对比差异；至少跑三次看晃动区间。
7. **做一次自己的对照实验**（本周真正的作业点）：
   - 选一个变量，例如「删掉某个工具 description 里的『不要用历史 K 线』」或「`MESSAGE_STYLE` 三档」；
   - 先写**假设**（预期哪个指标变、往哪变），再跑，再写结论；
   - 结论必须能落到「代价 / 收益」上，而不是「好像变好了」。
8. **代码详解**：优先 `harness/react.py`（约 200 行，核心循环 60 行）+ `tools/messages.py`（四个构造器），逐行注释版放进 `代码详解/`。

---

## 做作业时的三个提醒

- **报告只写区间与整数百分比**：32 条题一题 3.1pp，同模式两次重跑差 3 题是常态，别盯着单次结果下结论。
- **离线回放换措辞无效**：fixture 存的是成品文案，绕过了 `messages.py`；要验证措辞必须走真实接口或失败注入。
- **交付前删 `__pycache__`**：字节码里会残留旧代码字符串，会让「全量扫描 0 命中」这类验收失效（课件 `code/` 里现在就带着）。