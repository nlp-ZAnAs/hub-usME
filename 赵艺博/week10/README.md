# 第十周作业：联网搜索 Agent（按课包重做）

作业要求：**编写一个有联网搜索能力的 agent，其他能力自选。**

基于课包 `week10-RAG与图谱/code`：

- **联网搜索**：复用课包 `tools/news.py` 的 `search_news`（东方财富）
- **自选**：`search_report`（课包年报 BM25）、`calculator`、`get_time`
- **编排**：本地 `Qwen3-0.6B` 工具调用闭环（本机未配 DeepSeek Key）

## 复现

```powershell
python d:\Agent开发作业\赵艺博\week10\scripts\run_hw.py

# 面向用户页面
python d:\Agent开发作业\赵艺博\week10\scripts\server.py --preload --port 7870
```

说明：Windows 下 FAISS 读中文路径会失败，作业把索引拷到 `D:\dev\week10_index_qwen3`；因缺少 `Qwen3-Embedding`，年报检索默认走 **bm25**。

## 产物

| 路径 | 说明 |
|------|------|
| `作业报告.md` | 设计与结果 |
| `web/index.html` | 面向用户的投研助手 |
| `scripts/hw_tools.py` | 课包工具封装 |
| `scripts/agent.py` / `run_hw.py` / `server.py` | Agent / 演示 / 服务 |
| `outputs/*` | 冒烟与样例轨迹 |
