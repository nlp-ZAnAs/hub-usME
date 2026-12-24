---
name: ai-week-workflow
description: AI 课程每周学习与作业的标准流程（Windows 本地环境）。仅当用户在做某一周课件/作业的学习梳理、讲解老师课件代码、把课件代码适配本机、按课件实验方向做实验或写实验报告时使用；不用于通用编程、求职简历撰写、飞书办公或与本周课程无关的问题。触发词：第N周、学习梳理、作业目录、老师代码、课件代码、适配环境、跑实验、实验报告、badcase。
triggers: 第N周, 第几周, weekNN, weekN-, 学习梳理, 课件梳理, 本周内容, 作业目录, 老师代码, 课件代码, 适配环境, 跑实验, 实验报告, badcase, 自测题
---

# AI 课程 · 每周学习与作业流程

> **加载方式（渐进式披露）**：本文件只在判定命中「每周课件/作业」任务时才整体读入；
> 其中 `references/`（环境快照、实验模板）与 `scripts/`（建周脚本）、`assets/`（自检脚本）
> 属于按需引用层，做到对应阶段再去打开，不要一开始全读进上下文。

## 硬约束（违反就先停下）

1. **先梳理，后写码**：任何一周都先产出「学习内容梳理」，不允许一上来就写代码、跑训练。
2. **先讲代码，后适配**：适配前必须逐个文件讲清老师代码在做什么、为什么这么写。
3. **实验先讲意义，最后才是结果**：报告里每个实验的顺序固定为 意义 → 假设 → 做法 → 过程 → 结果 → 解读。结果排最后，且必须是本机实跑数字。
4. **没跑过的写「未实测」**，禁止把课件数字、估算值、别人的结果写成自己的结果。
5. **只动作业目录**：课件目录 `D:\BaiduNetdiskDownload\weekN-*` 保持原样（只读参考），所有新文件写进 `weekNN` 作业目录。
6. **Python 一律用全路径** `C:\Users\Corey1016\.conda\envs\py312\python.exe`，禁止裸 `python`（base 是空环境）。

## 目录约定

| 角色 | 路径 |
|---|---|
| 课件（只读） | `D:\BaiduNetdiskDownload\weekN-主题\`（如 `week8-文本匹配`，含 PPT/录播/code） |
| 作业（写入） | `D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新\weekNN\`（两位数字：week05、week06…week08） |
| 往期作业 | 同目录下 week03~week07，写法与命名以最近一周为模板 |
| 预训练权重 | `D:\BaiduNetdiskDownload\week4-语言模型\bert-base-chinese`（393 MB，硬链接复用，不复制） |
| 环境详情 | `references/environment.md`（版本、CUDA、字体、git、坑位） |

作业目录标准结构：

```text
week08/
├── 第八周-<主题>-学习梳理.md      # 阶段 0 产出（唯一主文档）
├── README.md                     # 目录说明 + 方法清单 + 进度表 + 口径纪律
├── check_env.py                  # 环境自检（依赖/模型/数据/前向，不训练）
├── run_baseline.ps1 / run_train.ps1 / run_eval.ps1
├── pretrain_models/bert-base-chinese/   # 硬链接
└── code/                         # 课件代码副本（已适配）+ README_LOCAL.md
    └── outputs/{checkpoints,figures,logs}
```

## 五阶段流程

### 阶段 0 · 内容梳理（不写代码、不跑训练）

输入：`weekN-*/` 下的 PPT、`README.md`、`code/ARCHITECTURE.md`、`code/USAGE_GUIDE.md`、`code/RESUME_GUIDE.md`、各子模块 README、`data/README.md`，以及 `code/outputs/logs/README.md`。

做法：

1. 先抽 PPT 文本（50 页级）：用 Python `zipfile` 读 `ppt/slides/slideN.xml` 里的 `<a:t>`，按页打印；不要靠猜。
2. 提炼「一句话主线」和「本周在课程项目数据链路里的位置」。
3. 按 PPT 页序搭骨架，但用**任务视角**重写：任务定义 → 范式对比 → 每条方法的训练目标 → 系统组合 → badcase → 评测与选型 → 简历口径 → 自测题。
4. 所有数字进表格，并标清口径（全量 val / 采样 200 条 / 阈值来源）。课件里互相矛盾的数（如阈值 0.53 与 0.55）要显式指出「以 checkpoint 为准」。
5. 结尾固定四件：与前后周的接线、关键结论、自测题（25~30 题，能答上算过关）、作业清单（标明是从哪几处交叉整理的）。

产出：`第八周-<主题>-学习梳理.md`（往期 40 KB 左右，表格为主，公式用行内代码块外的纯文本/LaTeX）。

### 阶段 1 · 详细讲解老师代码（只读、不跑）

顺序固定：**目录树 → 入口脚本 → 数据怎么流动 → 关键函数逐个过 → 设计取舍（为什么这么写）→ 已知坑**。

讲解要求：

- 每个文件一句话职责，每个关键函数讲「输入/输出/为什么需要它」，而不是逐行翻译。
- 特别讲清三类「教学设计」：为什么把模型/数据集放 `common/`、为什么把阈值搜到 checkpoint 里、为什么日志分三件套。
- 讲清代码里的**口径机关**：`f1_score` 的 `average` 默认值、`threshold` 搜索 101 点、`seed` 与采样函数的关系。
- 讲完给一张「方法 × 训练成本 × 决策方式 × 能否预计算」的表，这张表后面实验要用。

### 阶段 2 · 适配本机环境

用 `scripts/init_week.ps1`（见下），或手工做这七件事：

1. 复制课件 `code/` 到作业目录（`robocopy /E /XD __pycache__`）。
2. 清空课件自带的 `outputs/logs`、`outputs/figures`、`outputs/checkpoints`（保留 `logs/README.md` 口径说明），避免和自跑结果混淆。
3. 硬链接本地权重：`New-Item -ItemType HardLink` 指向 `week4-语言模型\bert-base-chinese` 的 `config.json / pytorch_model.bin / tokenizer.json / tokenizer_config.json / vocab.txt`。
4. 写 `check_env.py`：解释器与依赖版本 / 模型路径（走代码自己的 `resolve_model_path`）/ 数据条数 / 两个模型各一次前向（8 条句对）。**只前向，不训练。**
5. 写三个入口脚本（全路径 + `-X utf8` + `$PSScriptRoot` 定位）：`run_baseline.ps1`、`run_train.ps1`（带 `-Method/-Epochs/-BatchSize/-Layers` 参数）、`run_eval.ps1`。
6. 跑一次 `check_env.py`；再跑词面基线（CPU 秒级）验证数字能否复现课件（能逐位对上，说明数据与口径无偏差）。
7. 写 `code/README_LOCAL.md`：方法清单表 + 「改了什么」逐条对照表 + 命令 + 产物说明 + 冒烟记录。

只改路径与运行方式，**不改算法、不改超参**；确需改动时在 README_LOCAL 里单独记一条，写明原因。

### 阶段 3 · 按课件实验方向在本机做实验

从 PPT 的「实验方向 / 消融 / 选做」和 `ARCHITECTURE.md` 的「实验主表」里取实验清单，每个实验先写卡再跑：

```markdown
### 实验 N：<一句话标题>
- **意义**：这个实验回答什么问题？不做会误判什么？（最重要，写在最前）
- **假设**：预期谁高谁低，为什么，出现什么结果算「反直觉」。
- **变量**：唯一改动项（其他全部固定：数据、seed、epoch、max_len、选点口径）。
- **做法**：命令原文 + 改了哪一行。
- **过程**：耗时、显存、异常、日志路径。
- **结果**：表格（含口径列），标「本机实跑」。
- **解读**：结论是否支持假设；若不支持，给出可能原因（数据/阈值/预算/随机性）。
```

硬性要求：

- 一次只改一个变量；`seed` 固定并写明。
- 每个实验都要有**能对照的行**（同表里放基线或旧设置）。
- 便宜的先跑（词面基线秒级），贵的后跑（BERT 训练 9~15 分钟）；先用 `--tag smoke --epochs 1` 验证链路，再跑正式配置。
- 长任务用后台跑 + 轮询日志尾部，不要空等；日志写进 `code/outputs/logs/`。
- 显存 4 GB：OOM 时先降 batch（32→16→8），再降层数（4 层）、再降 `max_length`。

### 阶段 4 · 汇总与交付

产出两份：`README.md`（目录/方法/进度/口径/命令）与（按需）`第N周-作业报告.md`（实验卡合集 + 汇总表 + 踩坑 + 简历口径）。

报告必备的收尾：

1. 汇总表：方法 × Acc × F1(w) × F1(正例) × 阈值 × 耗时 × 口径。
2. 踩坑表：现象 → 根因 → 处理（真踩过的才写）。
3. 「未实测」清单：哪些实验没跑、为什么（时间/显存/需 Key）。
4. 三个数留给简历：主指标、对比提升、成本（延迟或训练时长）。

## 口径三条纪律（每周都写进 README）

1. **同一批样本**：全量 val 与采样集不能并列；要并列就用固定 `--n_samples/--seed` 的评测脚本。
2. **同一字符串口径**：每行标 `F1(weighted)` 还是 `F1(正例)`（`f1_score` 不写 `average` 默认是 binary）。
3. **同一点选口径**：写清按什么指标选 checkpoint、阈值在哪份数据上搜的。

## 常用命令

```powershell
$py = 'C:\Users\Corey1016\.conda\envs\py312\python.exe'
cd D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新\week08
& $py -X utf8 check_env.py
.\run_baseline.ps1
.\run_train.ps1 cosine -Epochs 1 -BatchSize 16      # 冒烟
.\run_train.ps1 cosine                              # 正式
.\run_eval.ps1
```

## 复用脚本与资源

- `scripts/init_week.ps1 -Week 09 -Course "week9-xxx"`：建 `weekNN`、复制 code、清老师产物、硬链接权重、放 `check_env.py`。加 `-DryRun` 只看计划不落盘。（已用 week99 空跑验证：复制/清空/硬链接/自检全通过）
- `assets/check_env.py`：通用环境自检（依赖 → 模型路径 → 数据条数 → 两个模型前向），`init_week.ps1` 会复制到作业根目录。
- `references/environment.md`：本机环境快照（版本、CUDA、字体、git 全路径、4 GB 显存下的可行配置）。
- `references/experiment-template.md`：实验卡模板、报告骨架、汇总表头、合格判定四条。

## 反例（出现即判定走偏）

- 还没梳理就开始装环境、写训练脚本。
- 直接 `python train.py` 复制课件命令，没检查模型路径、编码、显存。
- 报告先堆结果表，意义/过程一句话带过。
- 把课件 `outputs/logs` 里的数字当自己的结果。
- 换了模型或数据却沿用旧阈值，然后解释「效果变差」。
- 改算法改超参却不在 README_LOCAL 记录，导致结果无法归因。
