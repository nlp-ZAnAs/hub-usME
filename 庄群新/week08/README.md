# 第八周作业 · 文本匹配（去重与相似）

> 课件目录：`D:\BaiduNetdiskDownload\week8-文本匹配`
> 上课：2026-11-29；适配与梳理：2026-12-01
> 当前状态：**环境已适配、基线已跑通；BERT 训练只做过 1 epoch 冒烟**

## 目录

| 路径 | 说明 |
|---|---|
| `第八周-文本匹配-学习梳理.md` | 本周全部学习内容：任务定义 → 两大范式 → Bi/Cross 训练 → BM25 → LLM → L5 系统 → badcase → 评测 → 简历 → 自测 30 题 |
| `第八周-老师代码讲解.md` | 阶段 1 产出：7 条方法的调用链路、公共底座、系统层与评测层逐个讲，含设计取舍与坑位对照表 |
| `第八周-逐行讲解-BiEncoder.md` | `biencoder/train.py` 一行一解释，附 shape 变化链与易错 10 行 |
| `代码详解/` | 带 `# ▶ L行号` 注释的代码副本（train.py + 4 个 common 文件），只读讲解版 |
| `exp_bq_mini/` | 换 BQ Corpus 小数据集的双范式实验：BiEncoder vs CrossEncoder 训练、权重、日志与成本测量，见其 `README.md` |
| `check_env.py` | 本机环境自检：依赖版本 / 本地 BERT / 数据条数 / 两个模型前向（不训练） |
| `run_baseline.ps1` | 三条词面基线（CPU，秒级） |
| `run_train.ps1` | 训练 BiEncoder(cosine/triplet) 或 CrossEncoder，参数可传 |
| `run_eval.ps1` | 三路同 val 对比 + 200 条同口径 + badcase |
| `pretrain_models/bert-base-chinese/` | 硬链接到 week4 的 393 MB 权重，不占额外空间 |
| `code/` | 课件代码（已适配），细节见 `code/README_LOCAL.md` |

## 课件里的 4 类方法（都是句对二分类，不是单句多分类）

| 类 | 方法 | 训练成本 | 课件 F1(w) |
|---|---|---|---|
| 词面 | 编辑距离 / 字符 Jaccard | 0 | 0.6210 |
| 词面 | BM25 | 0 | 0.6252 |
| 弱训练 | TF-IDF + LinearSVC | 秒级 | 0.6305 |
| 表示型 | BiEncoder + Cosine / Triplet | 9~13 min | 0.6685 / 0.6581 |
| 交互型 | CrossEncoder | 14 min | 0.6620（Acc 0.6863） |
| 生成式 | LLM API zero-shot | 0（需 Key） | 未实测 |

> 第 6 周才是「一段文本 → 多选一」的文本分类（规则 / TF-IDF / BERT 三路），作业在 `week06`。

## 进度

| # | 阶段 | 状态 |
|---|---|---|
| 0 | 学习内容梳理 | ✅ |
| 1 | 环境适配（py312 / 本地 BERT / 数据 / 入口脚本） | ✅ `check_env.py` 全绿 |
| 2 | 三条基线 | ✅ 与课件逐位一致 |
| 3 | Bi/Cross 训练链路 | 🟡 只跑 1 epoch 冒烟（`--tag smoke`），正式 3 epoch 未跑 |
| 4 | 三路同口径复评 + badcase | ⬜ 等正式 checkpoint |
| 5 | 选做：换小数据集做范式对比（BQ Corpus） | ✅ `exp_bq_mini/`：两模型各 3 epoch，含 test 指标与推理成本 |
| 6 | 简历段 + 面试四问 | ⬜ |

## 三条不能破的口径纪律

1. **同一批样本**：全量 val 4,316 与 200 条采样不能并列，要并列就用 `eval/eval_same_subset.py` 固定 seed。
2. **同一字符串口径**：每行标清 `F1(weighted)` 还是 `F1(正例)`（`f1_score` 不写 `average` 默认是 binary）。
3. **同一点选口径**：写清按什么指标选 checkpoint、阈值在哪份数据上搜的。

## 下一步

```powershell
cd D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新\week08
.\run_train.ps1 cosine      # 跑完再补 triplet / cross
.\run_eval.ps1              # 三个 checkpoint 齐了再跑
```
