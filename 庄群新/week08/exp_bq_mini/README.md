# 小数据集双范式实验：BiEncoder（表示型） vs CrossEncoder（交互型）

第八周课件在 AFQMC（34,334 条）上给了 7 种方法。这里换一套更小的、**不同领域**的数据，只跑两种最核心的神经网络范式，目的是把「两种范式的差别到底在哪」讲清楚，而不是刷分。

## 0. 三句话结论

1. **准确率几乎打平**：test 2000 条上 CrossEncoder 0.7480、BiEncoder 0.7346（F1 weighted），差 1.3 个点，在 2000 条样本的统计噪声内，不足以判定谁更强。
2. **工程成本差三个数量级**：库建好之后，BiEncoder 每条新 query 0.93 ms，CrossEncoder 需 4.16 s（实测值线性外推），约 **4470 倍**。
3. **交互型少一个调参环节**：CrossEncoder 用 argmax 直接出结果，BiEncoder 必须额外搜一个相似度阈值（本次 0.63），阈值每换一个域就得重标。

---

## 1. 为什么换一套数据

课件用的 AFQMC 是金融问答域、34,334 条、正例 30.8%。直接在上面做范式对比有两个问题：

- 跑一次 3 epoch 要 15 分钟，改一个参数等的成本太高，不适合"反复试"；
- 只有一个域，看不出"方法迁移到新域会掉多少"，而这是实际业务里最常遇到的问题。

所以选了课件 `code/data/bq_corpus` 里现成的 **BQ Corpus**（银行客服问句对）：

| 维度 | AFQMC（课件原用） | BQ Corpus（本次） |
|---|---|---|
| 领域 | 金融问答 | 银行客服 |
| 原始训练量 | 34,334 | 10,000（课程已采样） |
| 正例率 | 0.308（不均衡） | 0.499（均衡） |
| 句长 p99 | 46 字 | 39 字 |

好处是不用联网下载，且正负均衡，省掉了"类别不均衡"这个额外变量——这次只想比较范式，不想混入配比因素。

## 2. 数据集怎么切出来的（可复现）

脚本 `prepare_data.py`，seed=42：

| 分割 | 条数 | 正例率 | 来源 |
|---|---|---|---|
| train | 6,000 | 0.500 | train_sample_10k 分层抽样 |
| validation | 1,500 | 0.500 | validation 分层抽样 |
| test | 2,000 | 0.500 | test 分层抽样 |

两个必要处理：

- **截断到 128 字符**。原 validation/test 里各有 1~2 行是 2 万~4 万字符的异常拼接（`maxlen=43885`），不截断会直接把显存打爆。实际只截断了 2 句（val）+ 3 句（test），对指标无影响。
- **按 label 分层抽样**，保证三个集合正例率都是 0.5，避免"训练集和测试集正例率不同"导致的阈值漂移。

`data/stats.json` 记录了来源、抽样量、截断次数。

## 3. 两个实验分别在验证什么

### 实验 A：表示型（BiEncoder + CosineEmbeddingLoss）

**做法**：两个句子各自过一次 BERT，池化成两个 768 维向量，用余弦相似度判断是否同义。两句之间**没有任何交互**，直到最后一刻才做点积。

**它验证的假设**：语义相似性可以被压缩进一个定长向量里。

**意义**：只有"句子能独立编码"这件事成立，才能把全库向量**离线算好存起来**，线上用 FAISS 一次检索。这是语义搜索、召回、聚类、去重能落地的前提。代价是向量容量有限，细粒度的词级差异（否定词、"不"字）容易被平均掉。

### 实验 B：交互型（CrossEncoder）

**做法**：`[CLS] 句1 [SEP] 句2 [SEP]` 拼成一个序列，过 BERT，取 `[CLS]` 过一个线性层输出二分类。

**它验证的假设**：让两句的 token 在每一层注意力里互相看见，能捕捉到单向量表达不了的信息。

**意义**：它是精排（rerank）的标准做法——先召回 100 条，再用它逐对精算。代价是无法预计算，每来一条 query 都要和候选逐对过模型，复杂度是 O(候选数)。

**两个实验合起来回答的问题**：多花 4000 倍算力，能在 2000 条 test 上多买到几个点的 F1？答案是 **1.3 个点**。

## 4. 实验过程

### 4.1 目录

```
week08\exp_bq_mini\
├── prepare_data.py              切数据（可复现）
├── data\                        6000 / 1500 / 2000 + stats.json
├── pretrain_models\bert-base-chinese   硬链接到 week4 权重，不占空间
├── code\                        课件代码副本（common / biencoder / crossencoder）
│   └── outputs\                 ← 权重和日志实际落在这里（见 4.3）
├── bench_infer_speed.py         批量打分速度
├── bench_retrieval_cost.py      检索场景成本
└── outputs\                     两个 bench 的 json + 原始运行日志
```

### 4.2 命令

```powershell
$py = 'C:\Users\Corey1016\.conda\envs\py312\python.exe'
$e  = 'D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新\week08\exp_bq_mini'

# 表示型
& $py -X utf8 "$e\code\biencoder\train.py" --loss cosine --data_dir "$e\data" `
    --epochs 3 --batch_size 32 --max_length 64 --num_hidden_layers 4 --seed 42 --tag bqmini

# 交互型
& $py -X utf8 "$e\code\crossencoder\train.py" --data_dir "$e\data" `
    --epochs 3 --batch_size 32 --max_length 128 --num_hidden_layers 4 --seed 42 --tag bqmini

# 评估（test 口径，阈值读自 checkpoint，不在测试集重搜）
& $py -X utf8 "$e\code\biencoder\evaluate.py" --ckpt "$e\code\outputs\checkpoints\biencoder_cosine_bqmini_best.pt" --data_dir "$e\data" --split test --tag bqmini
& $py -X utf8 "$e\code\crossencoder\evaluate.py" --ckpt "$e\code\outputs\checkpoints\crossencoder_bqmini_best.pt" --data_dir "$e\data" --split test --tag bqmini
```

### 4.3 一个必须知道的路径事实

两个 train 脚本里 `ROOT = Path(__file__).parent.parent`，而脚本位于 `exp_bq_mini\code\biencoder\`，所以 **ROOT 解析成 `exp_bq_mini\code`**，权重和日志落在 `code\outputs\`，不是 `exp_bq_mini\outputs\`。这是课件代码的原有约定（与 `code\` 平级），没有改动，查产物时注意。

### 4.4 超参（两者尽量对齐，只改必须改的）

| 项 | BiEncoder | CrossEncoder | 说明 |
|---|---|---|---|
| BERT 层数 | 4 | 4 | 只加载前 4 层，约全量 1/3 时间 |
| max_length | 64（单句） | 128（句对） | 交互型两句拼一起，必须给更大 |
| batch_size | 32 | 32 | 4 GB 显存下的安全值 |
| epochs | 3 | 3 | |
| lr / head_lr | 2e-5 / ×5 | 2e-5 / ×5 | 分层学习率，骨干小头大 |
| warmup | 10% | 10% | 564 步里 56 步 |
| margin | 0.3 | — | 交互型无此参数 |
| seed | 42 | 42 | |

两边都是 45.6M 参数（4 层 BERT + 极小的头），参数量几乎相同——**差距不在模型大小，在信息流动方式**。

## 5. 结果

### 5.1 训练曲线（validation）

| epoch | Bi F1(w) | Bi F1(正) | Bi 阈值 | Cross F1(w) | Cross F1(正) |
|---|---|---|---|---|---|
| 1 | 0.7175 | 0.7359 | 0.64 | 0.6904 | 0.6514 |
| 2 | 0.7400 | 0.7533 | 0.62 | 0.7321 | 0.7098 |
| 3 | **0.7469** | **0.7572** | 0.63 | **0.7350** | **0.7260** |

两条曲线都还在上升，未被选中的 epoch 是 3——说明 3 epoch 只是"够用"，不是"收敛"。

训练耗时：Bi 160.9 s（57.0 / 51.3 / 52.6），Cross 157.6 s（54.8 / 51.1 / 51.7）。**训练成本几乎一样**，差异全在推理阶段。
峰值显存：1402 MiB / 1441 MiB。

### 5.2 test 集（2000 条，主口径）

| 指标 | BiEncoder | CrossEncoder | 差 |
|---|---|---|---|
| Accuracy | 0.7355 | **0.7480** | +1.25 |
| F1 (weighted) | 0.7346 | **0.7480** | +1.34 |
| F1 (正例) | **0.7504** | 0.7472 | −0.32 |
| AUC | 0.8050 | — | 交互型无连续分数 |
| 决策方式 | 相似度 ≥ 0.63 | argmax | |

BiEncoder 的阈值取自 checkpoint（验证集搜出的 0.63），**没有在 test 上重搜**。若在 test 上重搜阈值 0.66，F1(w) 会变成 0.7388——那是偏乐观的口径，不能拿去比较。

### 5.3 推理成本（同一张 3050 Ti，batch 64）

| 场景 | BiEncoder | CrossEncoder |
|---|---|---|
| 从零给 2000 对打分 | 2.171 ms/对（460.6 对/s） | 2.226 ms/对（449.2 对/s） |
| 库已建好，1 条新 query | **0.93 ms** | 4,158 ms（外推） |

第一行会让人误判"两者一样快"。原因是：BiEncoder 虽然只需 1 次点积，但每对仍要编码 2 个句子（2000 对 = 4000 次编码，实际去重后 3578 句）；CrossEncoder 每对 1 次前向，但序列长 128 token。所以**离线批量打分**两者持平。

真正的差距在第二行：库（1868 句）编码一次只要 1.35 s，之后每条新 query 只编码 1 句 + 一次 200×1868 的矩阵乘法（0.006 s）。而 CrossEncoder 每条 query 都要和全库逐对过模型：200 条 query × 1868 句 = 373,600 对，按实测 2.226 ms/对 外推约 **831.6 s，即单条 query 4.16 s**。

Ratio ≈ 4470×。这就是"表示型能不能上生产"的分水岭。

## 6. 三个反直觉的地方

**① 一个 epoch 内 Bi 一直领先，到 test 上却输了**

val 上 Bi 领先 1.2 个点，test 上落后 1.3 个点。这不是"训练技巧"问题，而是 **test 集只有 2000 条，1.3 个点 ≈ 26 条样本**。2000 条样本、准确率 0.74 时，95% 置信区间约 ±1.9 个点。也就是说这个差距**统计上不显著**，正确结论是"两者在这个规模上打平"，而不是"交互型更好"。

**② CrossEncoder 训练 loss 掉到 0.44，val 却只到 0.735**

train_acc 0.8003 vs val_acc 0.7353，gap 6.5 个点，已经开始过拟合（6000 条训 45.6M 参数）。而 BiEncoder 的 "loss 0.218" 完全不可比——`cosine_embedding_loss` 的量纲和 `CrossEntropyLoss` 不是一回事，两张 loss 曲线不能叠在一张图上比高低。**跨范式只比最终指标，不比 loss。**

**③ 分类 73%，做 top1 检索只有 12%**

顺手测的：200 条 query 在 1868 句的库里检索，正例排第一的只有 12/99。原因不是模型差，而是**"判断一对是否同义"和"从一堆近义句里挑出唯一正确的那句"是两个任务**：BQ 库里有大量语义高度重叠的客服问句（"怎么查余额"/"余额怎么查询"），top1 天然会撞车。

这条观察直接对应课件 L5 的系统设计：`service/search` 必须先召回 TopK 再重排，不能指望单塔向量一步到位。

## 7. 局限与可以接着做的

- **只跑了 3 epoch**，两条曲线都还在涨，结论对"训练更久"是否稳定未知；
- **只跑了一个 seed**，没有做 seed 方差，1.3 个点的差异不能当结论；
- **4 层 BERT**，全量 12 层可能拉大差距（交互型通常更吃深度）；
- **CrossEncoder 的 4158 ms/query 是外推值**，不是实测，真实数字会因 batch 组织方式变化；
- 想继续做的话，最有价值的三条：① 同数据上跑 BM25 / TF-IDF 基线，看神经网络比传统方法多买几个点；② BiEncoder 加 triplet 损失，看能不能把 1.3 个点补回来；③ 把 Bi 召回 Top50 + Cross 精排的两阶段流水线搭起来，看能否超过任一单模型。

## 8. 产物清单

| 类型 | 路径 |
|---|---|
| 训练代码 | `code\biencoder\train.py`、`code\crossencoder\train.py`、`code\common\` |
| 权重 | `code\outputs\checkpoints\biencoder_cosine_bqmini_best.pt`（178 MB）<br>`code\outputs\checkpoints\crossencoder_bqmini_best.pt`（178 MB） |
| 训练日志 | `code\outputs\logs\*_train.json`（每轮指标）、`*_steps.jsonl`（每 50 步）、`*_console.log` |
| 评估结果 | `code\outputs\logs\*_eval.json`、`code\outputs\figures\biencoder_test_sim_dist.png` |
| 成本测量 | `outputs\infer_speed.json`、`outputs\retrieval_cost.json` |
| 原始输出 | `outputs\logs\_run_biencoder_cosine.out`、`_run_crossencoder.out` |