# BiEncoder + CosineEmbeddingLoss：逐行讲解（`biencoder/train.py`）

> 目标：一行代码对一行解释，读完能自己改、能自己排错。
> 行号 = `week08\code\biencoder\train.py` 的真实行号；空行只标「空行」不解释。
> 先看第 0 节的执行顺序，再按段落读表。

---

## 0. 先看执行顺序：`python biencoder/train.py` 究竟按什么顺序跑

| 顺序 | 做什么 | 对应行 |
|---|---|---|
| 1 | `os.environ` 设 `KMP_DUPLICATE_LIB_OK`（防 Intel MKL 重复加载崩溃） | 44-45 |
| 2 | `sys.path` 插入项目根，之后才能 `import common` | 62-67 |
| 3 | 从 `common/` 导入数据、模型、指标、日志、路径解析 | 69-73 |
| 4 | 定四个路径常量（数据、权重、checkpoint、日志） | 78-83 |
| 5 | `main()`：解析参数 → 固定种子 → 建日志器 → 建 tokenizer/DataLoader | 188-222 |
| 6 | 建模型（4 层）→ 分层学习率 → 线性 warmup 调度 | 233-259 |
| 7 | `for epoch in 1..3`：训练一个 epoch → 在 val 上评估（搜阈值）→ 记日志 → 更好就存 ckpt | 268-317 |
| 8 | 写训练总结（总耗时/最优 epoch/峰值显存） | 320-331 |

一句话：**参数 → 种子 → 日志 → 数据 → 模型 → 优化器 → 三轮「训练+评估+存档」→ 总结。**

---

## 1. 文件头与 import（第 1-60 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 1 | `"""` | 文件 docstring 开始（交作业时这段就是你的方法论摘要）。 |
| 2 | `BiEncoder 训练脚本（表示型文本匹配，Sentence-BERT 架构）` | 声明这是「表示型」而非「交互型」。 |
| 4-12 | 教学重点 1~4 条 | 说明本文件覆盖：余弦损失、三元组损失、阈值搜索、限层加速。 |
| 14-21 | Loss 对比总结 | 告诉你两种损失的取舍：余弦省数据、三元组约束更明确但需构造。 |
| 23-32 | 使用方式 | CLI 示例，等价于本机 `run_train.ps1`。 |
| 34-38 | 产物清单 | ckpt / train.json / steps.jsonl / console.log 四件套。 |
| 42 | `"""` | docstring 结束。 |
| 44 | `import os` | 只为下一行服务。 |
| 45 | `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` | 防止 MKL 与 torch 各自加载 OpenMP 导致 `OMP: Error #15` 直接崩；**必须在 import torch 之前**执行。 |
| 47 | `import argparse` | 命令行参数解析。 |
| 48 | `import json` | 本文件其实没直接用，给日志/调试留的（无害）。 |
| 49 | `import random` | 控制 `random.seed`，它影响 DataLoader 的打乱与三元组负采样。 |
| 50 | `import sys` | 下一段要改 `sys.path`。 |
| 51 | `import time` | 统计每个 epoch 耗时。 |
| 52 | `from pathlib import Path` | 路径用对象而不是字符串拼接，Windows 下更安全。 |
| 54 | `import numpy as np` | 只在设种子时用（`np.random.seed`）。 |
| 55 | `import torch` | 张量、设备、保存模型。 |
| 56 | `import torch.nn as nn` | 用 `nn.utils.clip_grad_norm_`。 |
| 57 | `import torch.nn.functional as F` | **核心**：`F.cosine_embedding_loss`。 |
| 58 | `from torch.optim import AdamW` | 带权重衰减解耦的 Adam（BERT 微调标准选择）。 |
| 59 | `from tqdm import tqdm` | 进度条；非终端环境会自动关闭（`disable=None`）。 |
| 60 | `from transformers import BertTokenizer, get_linear_schedule_with_warmup` | 分词器 + 「先升后降」的学习率调度器。 |

---

## 2. 路径与导入本地模块（第 62-84 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 62-65 | 注释：为什么需要 sys.path | 说明直接 `python biencoder/train.py` 时 `sys.path[0]` 是 `biencoder/`，`import common` 会失败。 |
| 66 | `PROJECT_ROOT = Path(__file__).resolve().parents[1]` | `train.py` 的上一级 = 项目根（`code/`）。 |
| 67 | `sys.path.insert(0, str(PROJECT_ROOT))` | 插到最前面，保证 `import common` 命中本项目的 `common/`。 |
| 69 | `from common.data import build_pair_loaders, build_triplet_loader` | 两个 DataLoader 工厂；本文件按 `--loss` 二选一。 |
| 70 | `from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak` | 日志、参数量、显存峰值三件工具。 |
| 71 | `from common.metrics import eval_biencoder` | 每个 epoch 的评估函数（内部含阈值搜索）。 |
| 72 | `from common.model import build_biencoder` | 模型工厂。 |
| 73 | `from common.model_paths import BERT_MODEL_DIR, resolve_model_path` | 本地权重定位。 |
| 78 | `ROOT = Path(__file__).parent.parent` | 与 `PROJECT_ROOT` 同义；历史写法，保留以免大改。 |
| 79 | `DATA_DIR = ROOT / "data" / "afqmc"` | 默认用 AFQMC（金融同义句对）。 |
| 80 | `BERT_PATH = resolve_model_path(BERT_MODEL_DIR)` | 向上逐级找 `pretrain_models/bert-base-chinese`；找不到就在导入期直接报错并列出候选路径。 |
| 81 | `OUTPUT_DIR = ROOT / "outputs"` | 产物根目录。 |
| 82 | `CKPT_DIR = OUTPUT_DIR / "checkpoints"` | 最优权重。 |
| 83 | `LOG_DIR = OUTPUT_DIR / "logs"` | 日志三件套。 |

---

## 3. `train_one_epoch_cosine()`（第 88-131 行）——一个 epoch 的全部动作

| 行 | 代码 | 解释 |
|---:|---|---|
| 88-89 | `def train_one_epoch_cosine(model, loader, optimizer, scheduler, device, epoch, total_epochs, margin, grad_accum, logger=None):` | 参数即依赖：模型、数据、优化器、调度器、设备、显示用 epoch 号、margin、累积步数、日志器。 |
| 90 | `"""CosineEmbeddingLoss 训练 loop（logger 只做日志，不参与任何计算）"""` | 明确日志器无副作用，方便你断点验证。 |
| 91 | `model.train()` | 切训练模式：启用 dropout、BatchNorm 更新统计量。**忘了这行，dropout 不生效，指标会虚高。** |
| 92 | `total_loss, total_samples = 0.0, 0` | 用来算「按样本数加权的平均 loss」，而不是按 batch 平均（末批不满时更准）。 |
| 93 | `optimizer.zero_grad()` | 清空上一轮梯度；配合下面的累积逻辑，一 epoch 开始时也要清一次。 |
| 95 | `pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Cosine]", leave=False, disable=None)` | 进度条；`disable=None` 表示「非 tty 自动关闭」，避免日志里刷几千行 `\r`。 |
| 96 | `for step, batch in enumerate(pbar):` | `batch` 来自 `PairDataset` 的 collate：6 个张量 + 1 个 label。 |
| 97-101 | `batch_a = {...}`（input_ids / attention_mask / token_type_ids） | 把句子 A 的三件套搬到 GPU；键名去掉 `_a` 后缀，直接对齐 `BertModel.forward` 的形参。 |
| 102-106 | `batch_b = {...}` | 同上，句子 B。 |
| 107 | `labels = batch["label"].to(device)` | 0/1 的 LongTensor，形状 `[B]`。 |
| 109 | `emb_a, emb_b = model(batch_a, batch_b)` | 一次前向编码两句；内部共用同一个 BERT。返回各 `[B, 768]`，**已 L2 归一化**。 |
| 111-112 | 注释 + `cos_target = (labels.float() * 2 - 1)` | 把 0/1 映射成 −1/+1：`cosine_embedding_loss` 只认 ±1。浮点转换是必须的，否则 dtype 不匹配。 |
| 113 | `loss = F.cosine_embedding_loss(emb_a, emb_b, cos_target, margin=margin)` | 正例 `1−cos`；负例 `max(0, cos−margin)`。**负例余弦已低于 0.3 时梯度为 0**，不再浪费算力。 |
| 115 | `(loss / grad_accum).backward()` | 梯度累积：先把 loss 缩小再反传，等价于「大 batch 但小显存」。 |
| 116 | `if (step + 1) % grad_accum == 0:` | 攒够 `grad_accum` 个 step 才真正更新一次。 |
| 117 | `nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` | 梯度裁剪到范数 1.0，防 BERT 微调偶发梯度爆炸。 |
| 118 | `optimizer.step()` | 按梯度更新参数。 |
| 119 | `scheduler.step()` | 学习率前进一步（线性 warmup + 线性衰减）。**顺序不能反**：先 step 优化器再 step 调度器。 |
| 120 | `optimizer.zero_grad()` | 清梯度，进入下一轮累积。 |
| 122 | `total_loss += loss.item() * labels.size(0)` | `loss` 是 batch 平均，乘样本数还原成「总 loss」。 |
| 123 | `total_samples += labels.size(0)` | 累计样本数。 |
| 124 | `pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")` | 进度条后缀显示「目前平均 loss」，比单 batch loss 稳。 |
| 127 | `if logger is not None:` | 允许不传日志器（调试时）。 |
| 128-129 | `logger.log_step(epoch=epoch, step=step, loss=loss.item(), lr=scheduler.get_last_lr()[0])` | 每 `log_every` 步往 `steps.jsonl` 写一行 `{epoch, step, loss, lr}`；`get_last_lr()` 取当前学习率。 |
| 131 | `return total_loss / total_samples` | 返回本 epoch 平均训练 loss，写进 `train.json` 画曲线。 |

> **一行一段的 shape 变化**：`input_ids [B,64]` → BERT `last_hidden [B,64,768]` → mean pool `[B,768]` → L2 后仍是 `[B,768]` → `u·v` 逐元素乘再 `sum(-1)` → `[B]` → 与 `cos_target [B]` 一起进 loss → 标量。

---

## 4. `main()` 前半：从参数到数据（第 188-231 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 188 | `def main():` | 入口，所有副作用都在这里。 |
| 189 | `args = parse_args()` | 见第 6 节；默认值就是「课堂标准配置」。 |
| 191-194 | 注释：为什么固定种子 | 说明 dropout / shuffle / 负采样都吃随机数，不固定就无法区分「真提升」和「随机波动」。 |
| 195 | `random.seed(args.seed)` | 管 `random`（三元组负采样、`shuffle` 的 Python 层随机）。 |
| 196 | `np.random.seed(args.seed)` | 管 numpy 随机。 |
| 197 | `torch.manual_seed(args.seed)` | 管 CPU 侧张量初始化与 dropout。 |
| 198 | `if torch.cuda.is_available():` | 有卡才设 CUDA 种子。 |
| 199 | `torch.cuda.manual_seed_all(args.seed)` | 管所有 GPU 的随机源；单卡也写上，换机器时不用改。 |
| 201 | `CKPT_DIR.mkdir(parents=True, exist_ok=True)` | 目录不存在就建，已存在不报错。 |
| 202 | `LOG_DIR.mkdir(parents=True, exist_ok=True)` | 同上。 |
| 205 | `suffix = f"_{args.tag}" if args.tag else ""` | 加 `--tag smoke` 时产物变成 `biencoder_cosine_smoke_*`，**不覆盖正式结果**。 |
| 206 | `method = f"biencoder_{args.loss}{suffix}"` | 决定日志与 ckpt 的命名前缀。 |
| 207 | `logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)` | 建日志器；**从这行起 stdout 被同时写进 console.log**。 |
| 209 | `reset_gpu_peak()` | 清零显存峰值统计，只算本进程的数据。 |
| 211 | `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` | 自动选设备。 |
| 212 | `print(f"设备: {device}")` | 日志里第一眼确认有没有用上 GPU。 |
| 213-214 | `print(f"Loss 类型: ... 池化策略: ... 层数: ... Epochs: ...")` | 把关键超参打印出来，事后翻日志能知道这次跑的什么。 |
| 217 | `tokenizer = BertTokenizer.from_pretrained(args.bert_path)` | 用本地词表，不联网。 |
| 218 | `print("\nDataLoader 构建中...")` | 提示下一步可能慢（要读 3.4 万条 jsonl）。 |
| 220 | `if args.loss == "cosine":` | 按损失选数据集类型。 |
| 221-225 | `train_loader, val_loader, _ = build_pair_loaders(args.data_dir, tokenizer, max_length=..., batch_size=..., balance_train=...)` | 返回三个 loader，test 用 `_` 丢弃（AFQMC test 无正样本，评估只用 val）。 |
| 226-231 | `else: train_loader, val_loader = build_triplet_loader(...)` | 三元组只有两个 loader：train 是三元组，val 仍是句对。 |
| 233-234 | `print("\n构建模型...")` | — |
| 235-239 | `model = build_biencoder(bert_path=..., pool=args.pool, num_hidden_layers=args.num_hidden_layers).to(device)` | 4 层 BERT + mean pool + dropout；工厂函数顺带打印参数量。 |
| 240 | `logger.params = count_params(model)` | 可训练参数量写进 `train.json`（本次 45.6M）。 |
| 242-243 | 注释：分层学习率的原因 | 骨干 lr 小、防止预训练知识被破坏。 |
| 244 | `bert_params = list(model.bert.parameters())` | 骨干参数组。 |
| 245 | `head_params = list(model.dropout.parameters())` | 头部参数组；Bi 的「头」只有 dropout 里那几个可训练权重（PyTorch 的 Dropout 无参数，这里实际是空列表，代码保留是为了与 Cross 对称）。 |
| 247-250 | `optimizer = AdamW([{...lr: args.lr}, {...lr: args.lr * args.head_lr_mult}], weight_decay=0.01)` | 两组学习率：骨干 2e-5、头 1e-4；weight_decay 0.01。 |
| 252 | `total_steps = len(train_loader) * args.epochs // args.grad_accum` | 优化器真正更新的次数（不是 batch 数）。 |
| 253 | `warmup_steps = int(total_steps * args.warmup_ratio)` | 前 10% 步数做线性升温。 |
| 254-258 | `scheduler = get_linear_schedule_with_warmup(...)` | 先线性升到峰值，再线性衰减到 0。 |
| 259 | `print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")` | 本机实测：1073 步 / 107 步 warmup。 |
| 262 | `ckpt_name = f"biencoder_{args.loss}{suffix}_best.pt"` | 与日志前缀一致，方便对照。 |
| 263 | `ckpt_path = CKPT_DIR / ckpt_name` | 完整路径。 |
| 264 | `best_val_f1 = 0.0` | 最优指标初值。 |
| 265 | `best_epoch = 0` | 记住最优轮次。 |
| 266 | `best_thresh = 0.5` | 记住最优轮次对应的阈值。 |

---

## 5. `main()` 后半：训练循环与存档（第 268-331 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 268 | `for epoch in range(1, args.epochs + 1):` | 1 起始，方便日志里读「第几轮」。 |
| 269 | `t0 = time.time()` | 本轮计时起点。 |
| 271 | `if args.loss == "cosine":` | 分派训练函数。 |
| 272-275 | `train_loss = train_one_epoch_cosine(model, train_loader, optimizer, scheduler, device, epoch, args.epochs, args.margin, args.grad_accum, logger=logger)` | 见第 3 节。 |
| 276-281 | `else: train_loss = train_one_epoch_triplet(...)` | 三元组版本，接口一致。 |
| 283 | `val_metrics = eval_biencoder(model, val_loader, device)` | **每个 epoch 都在 val 上搜阈值**；返回 acc/f1/f1_pos/threshold/auc/similarities。 |
| 284 | `elapsed = time.time() - t0` | 本轮总耗时（训练 + 评估）。 |
| 286 | `val_acc = val_metrics["accuracy"]` | 取 Acc。 |
| 287 | `val_f1 = val_metrics["f1"]` | 取 F1(weighted)，**存 ckpt 的判据**。 |
| 288 | `val_f1p = val_metrics["f1_pos"]` | 取 F1(正例)，用来判断「少数类学没学会」。 |
| 289 | `val_thr = val_metrics["threshold"]` | 本轮在 val 上搜出的最优阈值。 |
| 290-294 | `print(f"Epoch {epoch}/{args.epochs} \| train_loss=... val_acc=... val_f1=... val_f1_pos=... threshold=... \| ...s")` | 一行日志同时给 5 个量，避免「只报 Acc 看不出问题」。 |
| 297-302 | `logger.log_epoch(epoch=..., train_loss=..., epoch_time_s=..., val_acc=..., val_f1_weighted=..., val_f1_pos=..., extra={threshold, lr})` | 写进 `train.json` 的 epochs 数组；`extra` 里塞阈值和学习率。 |
| 304 | `if val_f1 > best_val_f1:` | **按 F1(weighted) 严格大于**才更新；平手不覆盖，保证可复现。 |
| 305 | `best_val_f1 = val_f1` | 更新最优值。 |
| 306 | `best_epoch = epoch` | 记录轮次。 |
| 307 | `best_thresh = val_thr` | 记录阈值。 |
| 308-316 | `torch.save({epoch, state_dict, threshold, val_acc, val_f1, val_f1_pos, args}, ckpt_path)` | **六个键就是「可复现」的全部信息**：结构参数（args 里的 pool/层数/max_len）、权重、阈值、当时的指标。 |
| 317 | `print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_f1=...")` | 日志可见存档动作。 |
| 320 | `train_s = sum(r["epoch_time_s"] for r in logger.epochs)` | 累加各轮耗时（不含初始化的数据加载时间，故与 wall clock 略有差）。 |
| 321-328 | `logger.finalize(train_elapsed_s=..., best_epoch=..., best_val_f1=..., threshold=..., ckpt=..., peak_gpu_mb=peak_gpu_mb())` | 写训练总结：总耗时、最优轮次、最优值、阈值、路径、显存峰值。 |
| 329 | `print(f"\n训练完成。最优 val_f1=...（epoch ...）")` | — |
| 330 | `print(f"最优 checkpoint → {ckpt_path}")` | — |
| 331 | `print(f"\n运行评估：python biencoder/evaluate.py --ckpt {ckpt_path}")` | 下一步命令，省得你翻文档。 |

---

## 6. `parse_args()`（第 336-366 行）——每个参数影响什么

| 行 | 参数 | 默认 | 影响 |
|---:|---|---|---|
| 338 | `--bert_path` | 自动解析 | 本地权重目录，换模型只改这里。 |
| 339 | `--data_dir` | `data/afqmc` | 换 LCQMC 做域迁移就用它。 |
| 340-342 | `--loss` | `cosine` | 二选一：`cosine` / `triplet`，决定数据集与损失。 |
| 343-345 | `--pool` | `mean` | `cls/mean/max`；mean 对短句最稳。 |
| 346-347 | `--num_hidden_layers` | `4` | 只加载前 4 层，训练时间约为 12 层的 1/3。 |
| 348 | `--epochs` | `3` | 少于 3 轮容易得到「欠训练」的反向结论。 |
| 349 | `--batch_size` | `32` | 4 GB 显存下 32 已接近上限，OOM 就降到 16/8。 |
| 350 | `--max_length` | `64` | 单句 token 上限；AFQMC p95 是 46，64 够。 |
| 351 | `--lr` | `2e-5` | 骨干学习率，BERT 微调常用区间 1e-5~3e-5。 |
| 352 | `--head_lr_mult` | `5.0` | 头部学习率倍数（×5 = 1e-4）。 |
| 353 | `--warmup_ratio` | `0.1` | 前 10% 步数线性升温。 |
| 354 | `--grad_accum` | `1` | 梯度累积；显存不够时用它换「等效大 batch」。 |
| 355-356 | `--margin` | `0.3` | 余弦损失与三元组损失共用。 |
| 357-359 | `--balance_train` | `0` | >0 时训练集正负各半（总数=该值），用于配比消融。 |
| 360-361 | `--tag` | `""` | 产物后缀，冒烟实验必加，防覆盖。 |
| 362-363 | `--seed` | `42` | 影响 dropout/shuffle/负采样。 |
| 364-365 | `--log_every` | `50` | 每 50 步写一行 steps.jsonl。 |
| 369-370 | `if __name__ == "__main__": main()` | — | 被 import 时不执行训练。 |

---

## 7. 被调用的关键代码（不逐行读会误判的地方）

### 7.1 `common/model.py` 的 `encode()`（第 72-87 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 79-84 | `out = self.bert(input_ids=..., attention_mask=..., token_type_ids=..., return_dict=True)` | 一次前向拿 `last_hidden_state [B,L,768]`。 |
| 85 | `vec = self._pool(out.last_hidden_state, attention_mask)` | 按 mask 池化，PAD 不参与。 |
| 86 | `vec = self.dropout(vec)` | 训练时随机置零，防过拟合。 |
| 87 | `return F.normalize(vec, p=2, dim=-1)` | **L2 归一化**：之后 `cos = u·v`，FAISS 用内积就等价余弦。 |

`_pool()` 的 mean 分支（第 101-104 行）：`sum_h = (last_hidden * mask).sum(1)` → 分母 `mask.sum(1).clamp(min=1e-9)` → 相除。`clamp` 是防空句除零。

### 7.2 `F.cosine_embedding_loss` 到底算什么

```text
target = +1：loss = 1 − cos(x1, x2)
target = −1：loss = max(0, cos(x1, x2) − margin)
```

两个含义要记住：① 正例的 loss 上限是 2（cos=−1 时），不是 1；② 负例**分得够开就没有梯度**，所以训练后期 loss 降得慢是正常的，不代表没学。

### 7.3 `common/metrics.py` 的 `eval_biencoder()`（第 59-118 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 60-61 | `def eval_biencoder(model, loader, device, find_threshold=True, threshold=0.5)` | 默认每轮重搜阈值；评测已有 ckpt 时传 `find_threshold=False` 固定口径。 |
| 80 | `model.eval()` | 关 dropout，指标才稳定。 |
| 83-96 | 循环：拼两个 batch dict → `model(...)` → `F.cosine_similarity(...)` 收集 | 注意这里用 `cosine_similarity` 再算一次（虽然向量已归一化，两者数值相同）。 |
| 101-102 | `threshold = find_best_threshold(sims, labels)` | 101 个候选点，取 F1(weighted) 最高。 |
| 104 | `preds = (sims >= threshold).astype(int)` | **`>=` 而不是 `>`**，与阈值搜索时的判定保持一致。 |
| 105 | `result = binary_metrics(labels, preds)` | Acc / F1(w) / F1(正)。 |
| 108-111 | `try: result["auc"] = roc_auc_score(...) except ValueError: nan` | AFQMC test 全是 0 类，AUC 无定义，不能让它把整个评估搞崩。 |

### 7.4 `common/threshold.py` 的 `find_best_threshold()`（第 25-51 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 46 | `for t in np.linspace(low, high, n_candidates):` | 0~1 等距 101 点，步长 0.01。 |
| 47 | `preds = (scores >= t).astype(int)` | 与评估时的判定方向一致。 |
| 48 | `f1 = f1_score(labels, preds, average="weighted", zero_division=0)` | 用 weighted F1 选点；`zero_division=0` 防「全判负例」时报 warning 或 NaN。 |
| 49-50 | `if f1 > best_f1: 更新` | 严格大于，平手保留更小的阈值（更保守）。 |

### 7.5 `common/data.py` 的 `PairDataset.__getitem__()`（第 107-119 行）

| 行 | 代码 | 解释 |
|---:|---|---|
| 109-110 | `enc_a = encode_single(tok, r["sentence1"], self.max_length)` 等 | 两句各自编码，**互不影响**（这正是「表示型」的含义）。 |
| 111-118 | 返回 6 个张量 + label | 键名带 `_a/_b` 后缀，是为了在 collate 后仍能区分两句；训练里再改回 BERT 的形参名。 |
| 68-80 | `encode_single()`：`padding="max_length"` + `squeeze(0)` | 定长 64，batch 内不需要动态 padding，代价是短句有浪费。 |

---

## 8. 最容易被误读的 10 行（排错先看这里）

| 行 | 表面在做什么 | 实际坑点 |
|---:|---|---|
| 45 | 设一个环境变量 | 必须在 `import torch` 前；放到后面等于没设 |
| 91 | `model.train()` | 漏了它 dropout 不生效，val 指标会虚高几个点 |
| 111 | `labels.float() * 2 - 1` | 不转 float 会 dtype 报错；忘了 ×2−1 则负例 target=0，loss 全错 |
| 113 | `margin=margin` | margin 变大 → 负例要推更远，阈值整体抬高，评测口径跟着变 |
| 116 | `(step+1) % grad_accum` | `grad_accum=1` 时每步都更新；改成 4 时总步数要同步除 4，否则 scheduler 走不完 |
| 240 | `logger.params = count_params(model)` | 这是属性赋值，日志器在 `finalize` 时才写盘；不赋值就是 null |
| 283 | `eval_biencoder(model, val_loader, device)` | 默认会**重搜阈值**，所以每轮 threshold 都可能变；对比实验里这是「口径漂移」的来源 |
| 304 | `if val_f1 > best_val_f1` | 用 F1(w) 选点；若改 `--balance_train`，F1(w) 会被多数类托底，应改看 F1(正例) |
| 308-316 | `torch.save({...})` | 少存 `args` 或 `threshold`，后面 `evaluate.py`/`service` 会重建失败或阈值错配 |
| 350 | `--max_length 64` | 改大不只是变慢：位置编码、显存、阈值分布都会变，必须重跑基线 |

---

## 9. 用一张表串起来：一次 `train.py` 调用产生的所有东西

| 产物 | 由哪行产生 | 里面有什么 | 后面谁用 |
|---|---|---|---|
| `biencoder_cosine_best.pt` | 308-316 | state_dict + threshold + args + val 指标 | `evaluate.py`、`compare_methods.py`、`service` |
| `biencoder_cosine_train.json` | 297-302、321-328 | 每轮 5 指标 + 总耗时 + 显存峰值 | 画曲线、写报告 |
| `biencoder_cosine_steps.jsonl` | 128-129 | 每 50 步 loss/lr | 画 step 级 loss 曲线 |
| `biencoder_cosine_console.log` | 207（日志器初始化后） | 全部屏幕输出 | 排错、交作业截图 |

> 读代码到这一步，你应该能回答：**为什么阈值要存在 ckpt 里**（283 行每轮都变）、**为什么 F1(正例) 要单独报**（288 行专门取它）、**为什么 4 层**（346 行）、**为什么 `--tag`**（205 行）。
