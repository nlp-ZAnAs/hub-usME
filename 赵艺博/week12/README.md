# 第十二周作业：可派发 subagent 的 harness

作业要求：自己写一套能派发 subagent 的 harness。subagent 本质是工具；派发后主链路不被卡住；只允许一轮派发。

本实现不使用 LangGraph / LangChain。主循环是自写 ReAct：模型产出工具调用，本地执行，结果回填后再继续。

## 复现

```powershell
python d:\Agent开发作业\赵艺博\week12\scripts\run_hw.py

# 面向用户页面
python d:\Agent开发作业\赵艺博\week12\scripts\server.py --port 7871
```

默认演示走脚本策略，用来稳定复现「派发 → 主代理继续干活 → 收取汇总」。本机未配置云端 API Key。若要看本地 `Qwen3-0.6B` 编排，可执行：

```powershell
python d:\Agent开发作业\赵艺博\week12\scripts\run_hw.py --qwen
```

## 产物

| 路径 | 说明 |
|------|------|
| `作业报告.md` | 设计与实测 |
| `scripts/harness.py` | 主循环、后台派发、一层限制 |
| `scripts/policy.py` | 脚本策略 / Qwen 策略 |
| `scripts/tools.py` | 计算、时间、本地资料检索 |
| `web/index.html` | 面向用户页面 |
| `outputs/*` | 检查与演示轨迹 |
