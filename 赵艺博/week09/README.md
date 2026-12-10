# 第九周作业：自研工具 + 大模型工具调用

> 本地暂无第九周课包；按作业要求「自己设计工具让大模型完成工具调用，可以用以前训练的模型」实现。

## 设计

| 工具 | 作用 | 后端 |
|------|------|------|
| `semantic_match` | 两句是否语义相似 | **第八周** BiEncoder（LCQMC 训） |
| `faq_search` | 本地 FAQ 检索 | BiEncoder 打分 + `data/faq.jsonl` |
| `calculator` | 安全四则运算 | AST 白名单求值 |
| `get_time` | 本机时间 | `datetime` |

编排模型：本地 **`Qwen3-0.6B`**（课包 `pretrain_models`），按官方 chat template 产出 `<tool_call>`，本地执行后再回填。

## 复现

```powershell
# 命令行样例
python d:\Agent开发作业\赵艺博\week09\scripts\run_hw.py

# 面向用户的 HTML 助手（浏览器打开提示的地址）
python d:\Agent开发作业\赵艺博\week09\scripts\server.py --preload
```

打开后按「投研助手」使用：输入问题即可；底层仍走工具调用，页面不强调开发者轨迹。

依赖：`flask`、`torch`（XPU）、`transformers`、第八周 `biencoder_cosine_lcqmc_bert_best.pt`。

## 产物

| 路径 | 说明 |
|------|------|
| `作业报告.md` | 设计说明与样例结论 |
| `web/index.html` | **面向用户**的投研助手页面 |
| `scripts/server.py` | 本地 Flask 服务 |
| `scripts/tools.py` | 工具 schema + 实现 |
| `scripts/agent.py` | 工具调用循环 |
| `scripts/run_hw.py` | 一键演示 |
| `outputs/case_*.json` | 每条样例的调用轨迹 |
| `outputs/results_summary.json` | 汇总 |
