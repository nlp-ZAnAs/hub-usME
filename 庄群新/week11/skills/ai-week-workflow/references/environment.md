# 本机环境快照（2026-12-01 实测）

| 项 | 值 |
|---|---|
| 系统 | Windows 11 家庭版 中文版 10.0.26200 |
| Shell | PowerShell 7.6.4（`pwsh`）；本机 **Bash 工具不可用**，一律走 PowerShell |
| CPU/内存 | 见 `Get-CimInstance Win32_ComputerSystem`，训练瓶颈在显存不在 CPU |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop，**4096 MiB**，驱动 527.58 |
| Python | `C:\Users\Corey1016\.conda\envs\py312\python.exe` → **3.12.14**（base 是空环境，禁止用） |
| torch | 2.6.0+cu118（`torch.cuda.is_available() == True`） |
| transformers | 4.55.0 |
| sklearn / numpy / pandas / matplotlib | 1.5.1 / 1.26.4 / 2.2.2 / 3.9.2 |
| faiss | **未装** → 向量检索脚本退回 numpy 点积（慢、不报错） |
| openai | **未装** → 只影响 `llm_api_zero_shot/`，主链路不需要 |
| git | 不在 PATH；全路径 `C:\Program Files\Git\cmd\git.exe` |
| 中文字体 | `C:\Windows\Fonts\msyh.ttc`、`simhei.ttf` 都在（matplotlib 画中文可用） |
| 磁盘 | D 盘余量约 48 GB（2026-12-01） |

## 运行约定

- 命令统一：`& $py -X utf8 <script>`，`-X utf8` 解决 Windows 控制台中文乱码与 `UnicodeEncodeError`。
- 入口脚本用 `$PSScriptRoot` 定位，不依赖当前工作目录。
- 训练任务放后台跑并轮询 `outputs\logs\*_console.log` 尾部；4 GB 显存下 4 层 BERT + batch 32 峰值约 1.4~1.8 GB。
- 显存不够的处理顺序：batch 32 → 16 → 8，再 `num_hidden_layers=4`，再降 `max_length`。

## 已实测的可行性（week08）

| 项 | 结果 |
|---|---|
| 4 层 BERT 前向 8 条 | 峰值 391 MiB，BiEncoder 45.6M 参数 |
| BiEncoder-Cosine 1 epoch | 303 s/epoch，val F1(w) 0.6513（课件 ep1 0.6530） |
| 三条词面基线 | 与课件逐位一致（0.6210 / 0.6252 / 0.6305） |

> 结论：本机可以完整跑通 4 层 BERT 的训练/评测链路；12 层全量未测，预估显存紧张，需要降 batch。
