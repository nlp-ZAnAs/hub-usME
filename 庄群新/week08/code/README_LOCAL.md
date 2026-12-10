# week08 · code（第 8 周文本匹配，按本机环境适配）

> 来源：老师课件 `D:\BaiduNetdiskDownload\week8-文本匹配\code`（2026-11-25 版快照）
> 适配：2026-12-01，Python `C:\Users\Corey1016\.conda\envs\py312\python.exe`（3.12.14）
> 原则：**只改路径/环境，不改算法与超参**；对照课件结果时口径一致。

---

## 一、课件里有哪几种「文本匹配」的方法

先说清楚一个容易混的点：本周 code 里没有「单句多分类」的工程（那是第 6 周的分类任务），
这里全部是**句对二分类**——给两句话判「相似 / 不相似」。方法一共 **4 类 7 条**：

| 类 | 脚本 | 训练 | 决策方式 | 能否预计算 | 课件实测（AFQMC val 4,316） |
|---|---|---|---|---|---|
| 词面 · 编辑距离/字符 Jaccard | `baseline/edit_distance.py` | 否 | 阈值 0.45 / 0.46 | 能 | Acc 0.6569 / F1(w) 0.6210 / F1(pos) 0.2786 |
| 词面 · BM25 | `baseline/bm25.py` | 否 | 阈值 30.54（原始分） | 能（倒排） | Acc 0.6307 / F1(w) 0.6252 / F1(pos) 0.3739 |
| 弱训练 · TF-IDF + LinearSVC | `baseline/tfidf_svm.py` | 秒级 | decision > −0.066 | 否 | Acc 0.6490 / F1(w) 0.6305 / F1(pos) 0.3404 |
| **表示型 · BiEncoder + Cosine** | `biencoder/train.py --loss cosine` | 约 13 min | 阈值 0.55 | **能** | Acc 0.6830 / F1(w) **0.6685** / F1(pos) 0.4144 |
| 表示型 · BiEncoder + Triplet | `biencoder/train.py --loss triplet` | 约 9 min | 阈值 0.80 | 能 | Acc 0.6571 / F1(w) 0.6581 / F1(pos) **0.4527** |
| **交互型 · CrossEncoder** | `crossencoder/train.py` | 约 14 min | argmax | 不能 | Acc **0.6863** / F1(w) 0.6620 / F1(pos) 0.3760 |
| 生成式 · LLM API zero-shot | `llm_api_zero_shot/llm_compare.py` | 否 | 无阈值 | 不能 | 需 Key / 外网，课件未实测 |

系统层（不训练，靠上面几个拼）：`service/match_service.py` 的 `match / search / merge`，
`eval/` 的三路对比与 badcase，`tools/explore_data.py` 的数据探索。

---

## 二、本机适配改了什么

| # | 项 | 课件默认 | 本机适配 |
|---|---|---|---|
| 1 | 解释器 | `python`（假设在 PATH） | `python` 不在 PATH → 所有入口脚本写全路径 `C:\Users\Corey1016\.conda\envs\py312\python.exe`，并统一加 `-X utf8`（Windows 控制台中文不乱码） |
| 2 | 预训练权重 | `<项目>/pretrain_models/bert-base-chinese`（约 400 MB，课程提供） | 在 `week08/pretrain_models/bert-base-chinese` 建**硬链接**指向 `week4-语言模型\bert-base-chinese`（不复制 393 MB，删一边不影响另一边）|
| 3 | 数据 | 随包 `code/data` | 一并复制（AFQMC 全量 + LCQMC 30k + BQ 10k，14.6 MB） |
| 4 | 产物 | 课件自带的 `outputs/logs`、`outputs/figures`、checkpoint | **已清空**，避免和自己的结果混在一起；`outputs/logs/README.md` 保留（口径说明） |
| 5 | faiss | 未装也能跑 | 本机未装 → `service.search()` 自动退回 numpy 点积（慢一点，不报错） |
| 6 | openai | 可选 | 本机未装 → 只影响 `llm_api_zero_shot/`，主链路不受影响 |
| 7 | 一键入口 | `run_all_rerun.ps1`（老师全量重跑用） | 另写三个更小的：`run_baseline.ps1` / `run_train.ps1` / `run_eval.ps1`，带参数、只跑自己需要的那步 |

代码本身**没有硬编码绝对路径**：所有脚本用 `Path(__file__).parents` 定位项目根，
`common/model_paths.py` 从脚本位置向上一级级找 `pretrain_models/`，所以整个 `code/` 复制到哪里都能跑。

### 环境自检结果（2026-12-01 实跑）

```text
python 3.12.14 / torch 2.6.0+cu118 / transformers 4.55.0 / sklearn 1.5.1
cuda True (RTX 3050 Ti Laptop, 4 GB)
本地模型 → week08\pretrain_models\bert-base-chinese（393 MB）
BiEncoder(4层) 45.6M 参数，前向 8 条通过；CrossEncoder logits(8,2) 通过；峰值 391 MiB
faiss 未装（降级可用） / openai 未装（可选）
```

---

## 三、怎么跑

全部在 `week08` 目录下执行（PowerShell）：

```powershell
# 0) 先自检（不训练，30 秒内）
C:\Users\Corey1016\.conda\envs\py312\python.exe -X utf8 check_env.py

# 1) 三条基线（CPU，秒级，先定锚）
.\run_baseline.ps1

# 2) 训练（GPU，按需选一个）
.\run_train.ps1 cosine                # Bi 约 13 min
.\run_train.ps1 triplet               # Bi 约 9 min
.\run_train.ps1 cross                 # Cross 约 14 min
.\run_train.ps1 cosine -Epochs 1 -BatchSize 16   # 显存紧张时先冒烟

# 3) 三路对比 + 200 条同口径 + badcase（要三个 checkpoint 齐）
.\run_eval.ps1

# 4) 服务 demo（缺模型会自动降级，degraded=true）
cd code; C:\Users\Corey1016\.conda\envs\py312\python.exe -X utf8 service/demo.py
```

---

## 四、目录与产物

```text
week08/
├── 第八周-文本匹配-学习梳理.md      # 内容梳理（任务定义 → 范式 → 训练 → 系统 → 自测）
├── README.md                        # 作业目录说明与进度
├── check_env.py                     # 本机环境自检（依赖/模型/数据/前向）
├── run_baseline.ps1 / run_train.ps1 / run_eval.ps1
├── pretrain_models/bert-base-chinese/   # 硬链接，指向 week4 权重
└── code/                            # 课件代码（适配后可跑）
    ├── common/                      # 数据/模型/阈值/指标/日志/模型路径
    ├── baseline/  biencoder/  crossencoder/  llm_api_zero_shot/
    ├── service/   eval/   tools/   data/
    └── outputs/
        ├── checkpoints/             # 自己训出来的 *.pt（不随包）
        ├── figures/                 # 对比图 / 分布图 / badcase 图
        └── logs/                    # 训练三件套 + 评测 JSON
```

训练日志三件套（课后复看的唯一入口）：

| 文件 | 看什么 |
|---|---|
| `<method>_train.json` | 本次 `args`、环境、每 epoch 5 个指标、总耗时、参数量、峰值显存 |
| `<method>_steps.jsonl` | 每 50 步一行（loss/lr/elapsed），画 loss 曲线用 |
| `<method>_console.log` | 完整屏幕输出（含 DataLoader 规模、保存 checkpoint 提示） |

---

## 五、三条口径纪律（和课件一致，别破）

1. **同一批样本**：全量 val 4,316 与 200 条采样不能并列；要并列就 `eval_same_subset.py --n_samples 200 --seed 42`。
2. **同一字符串口径**：每行都写明 `F1(weighted)` 还是 `F1(正例)`（`f1_score` 不传 `average` 默认 binary）。
3. **同一点选口径**：写清按什么指标选 checkpoint（`weighted_f1` 还是 `pos_f1`）、阈值在哪份数据上搜的。

---

## 六、本机冒烟记录

| 项 | 结果 |
|---|---|
| `check_env.py` | 全部通过（模型/数据/两个模型前向） |
| 三条基线 | 与课件数字**逐位一致**：编辑距离 F1(w) 0.6210、BM25 0.6252、TF-IDF 0.6305 |
| `biencoder/train.py --loss cosine --epochs 1 --tag smoke` | 跑通，**303 s/epoch**；val Acc 0.6490 / F1(w) 0.6513 / F1(pos) 0.4477 / 阈值 0.54（课件 ep1 是 F1(w) 0.6530，差 0.0017；1 epoch 只验证链路，**不代表最终效果**） |

> 基线能逐位复现，说明数据、阈值搜索口径、sklearn 版本都没有偏差；后面 BERT 的差异只应来自
> 硬件/随机性，不来自环境。
