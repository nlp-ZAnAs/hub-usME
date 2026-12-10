# ============================================================================
# 逐行讲解版（代码逻辑与 `code/biencoder\train.py` 完全一致，只是每行上方多了注释）
# 注释格式： # ▶ L<源行号> | 一句话解释
# 行号指向原始文件 biencoder\train.py；本文件因插入注释而错行，改代码时以 L 标记为准。
# ============================================================================
"""
BiEncoder 训练脚本（表示型文本匹配，Sentence-BERT 架构）

教学重点：
  1. CosineEmbeddingLoss — 直接优化余弦相似度：
       正例对 (label=1) → cosine_sim 趋向 +1
       负例对 (label=0) → cosine_sim 低于 margin（默认 0.3），超出才计入 loss
  2. TripletLoss — 约束三角关系：
       sim(anchor, positive) > sim(anchor, negative) + margin
       无需标签，只需正/负样本的相对关系
  3. 评估时的阈值搜索 — BiEncoder 输出连续相似度，需在 val 上搜最优分类阈值
  4. num_hidden_layers 限层 — 4 层约为全量的 1/3 时间，适合课堂快速演示

Loss 对比总结（供学生参考）：
  CosineEmbeddingLoss：
    - 直接用已有 (s1, s2, label) 对，无需额外构造
    - 负样本到一定距离后梯度归零（margin 起到边界作用）
  TripletLoss：
    - 需构造 (anchor, positive, negative) 三元组
    - 更明确地告诉模型"相对远近"关系，适合检索/排序场景
    - 负样本质量影响训练效果（随机 vs 难负样本）

使用方式（在项目根目录下执行，脚本自己会 sys.path 到项目根）：
  # CosineEmbeddingLoss（默认）
  python biencoder/train.py

  # TripletLoss
  python biencoder/train.py --loss triplet

  # 自定义参数（课堂标准配置：3 epoch / 4 层 BERT / batch 32 / seed 42）
  python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 \
      --batch_size 32 --seed 42 --log_every 50

产物（都在 outputs/ 下）：
  outputs/checkpoints/biencoder_<loss>_best.pt    最优 checkpoint（含阈值与训练参数）
  outputs/logs/biencoder_<loss>_train.json        每 epoch 的 loss/验证指标/耗时 + 总结
  outputs/logs/biencoder_<loss>_steps.jsonl       每 --log_every 步一行，画 loss 曲线用
  outputs/logs/biencoder_<loss>_console.log       本次运行的全部屏幕输出

依赖：
  pip install torch transformers scikit-learn tqdm
"""

# ▶ L44 | 只为下一行服务。
import os
# ▶ L45 | 防止 MKL 与 torch 各自加载 OpenMP 导致 `OMP: Error #15` 直接崩；**必须在 import torch 之前**执行。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ▶ L47 | 命令行参数解析。
import argparse
# ▶ L48 | 本文件其实没直接用，给日志/调试留的（无害）。
import json
# ▶ L49 | 控制 `random.seed`，它影响 DataLoader 的打乱与三元组负采样。
import random
# ▶ L50 | 下一段要改 `sys.path`。
import sys
# ▶ L51 | 统计每个 epoch 耗时。
import time
# ▶ L52 | 路径用对象而不是字符串拼接，Windows 下更安全。
from pathlib import Path

# ▶ L54 | 只在设种子时用（`np.random.seed`）。
import numpy as np
# ▶ L55 | 张量、设备、保存模型。
import torch
# ▶ L56 | 用 `nn.utils.clip_grad_norm_`。
import torch.nn as nn
# ▶ L57 | **核心**：`F.cosine_embedding_loss`。
import torch.nn.functional as F
# ▶ L58 | 带权重衰减解耦的 Adam（BERT 微调标准选择）。
from torch.optim import AdamW
# ▶ L59 | 进度条；非终端环境会自动关闭（`disable=None`）。
from tqdm import tqdm
# ▶ L60 | 分词器 + 「先升后降」的学习率调度器。
from transformers import BertTokenizer, get_linear_schedule_with_warmup

# ▶ L62-65 | 说明直接 `python biencoder/train.py` 时 `sys.path[0]` 是 `biencoder/`，`import common` 会失败。
# ── 把项目根加进 sys.path，才能 `import common` ────────────────────────────
# 为什么需要：脚本是 `python biencoder/train.py` 直接执行的，此时 sys.path[0]
# 是 biencoder/ 而不是项目根，`import common.data` 会 ModuleNotFoundError。
# parents[1] = <项目根>（本文件在 <项目根>/biencoder/train.py）。
# ▶ L66 | `train.py` 的上一级 = 项目根（`code/`）。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# ▶ L67 | 插到最前面，保证 `import common` 命中本项目的 `common/`。
sys.path.insert(0, str(PROJECT_ROOT))

# ▶ L69 | 两个 DataLoader 工厂；本文件按 `--loss` 二选一。
from common.data import build_pair_loaders, build_triplet_loader
# ▶ L70 | 日志、参数量、显存峰值三件工具。
from common.log_utils import TrainLogger, count_params, peak_gpu_mb, reset_gpu_peak
# ▶ L71 | 每个 epoch 的评估函数（内部含阈值搜索）。
from common.metrics import eval_biencoder
# ▶ L72 | 模型工厂。
from common.model import build_biencoder
# ▶ L73 | 本地权重定位。
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

# ── 默认路径 ──────────────────────────────────────────────────────────────
# 本文件与原来的 src/train_biencoder.py 处于同一层级（项目根的直接子目录），
# 所以 parent.parent 依旧等于项目根，下面这些路径照旧成立。
# ▶ L78 | 与 `PROJECT_ROOT` 同义；历史写法，保留以免大改。
ROOT       = Path(__file__).parent.parent
# ▶ L79 | 默认用 AFQMC（金融同义句对）。
DATA_DIR   = ROOT / "data" / "afqmc"
# ▶ L80 | 向上逐级找 `pretrain_models/bert-base-chinese`；找不到就在导入期直接报错并列出候选路径。
BERT_PATH  = resolve_model_path(BERT_MODEL_DIR)
# ▶ L81 | 产物根目录。
OUTPUT_DIR = ROOT / "outputs"
# ▶ L82 | 最优权重。
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
# ▶ L83 | 日志三件套。
LOG_DIR    = OUTPUT_DIR / "logs"


# ── 训练一个 epoch ────────────────────────────────────────────────────────

# ▶ L88-89 | 参数即依赖：模型、数据、优化器、调度器、设备、显示用 epoch 号、margin、累积步数、日志器。
def train_one_epoch_cosine(model, loader, optimizer, scheduler, device,
                           epoch, total_epochs, margin, grad_accum, logger=None):
# ▶ L90 | 明确日志器无副作用，方便你断点验证。
    """CosineEmbeddingLoss 训练 loop（logger 只做日志，不参与任何计算）"""
# ▶ L91 | 切训练模式：启用 dropout、BatchNorm 更新统计量。**忘了这行，dropout 不生效，指标会虚高。**
    model.train()
# ▶ L92 | 用来算「按样本数加权的平均 loss」，而不是按 batch 平均（末批不满时更准）。
    total_loss, total_samples = 0.0, 0
# ▶ L93 | 清空上一轮梯度；配合下面的累积逻辑，一 epoch 开始时也要清一次。
    optimizer.zero_grad()

# ▶ L95 | 进度条；`disable=None` 表示「非 tty 自动关闭」，避免日志里刷几千行 `\r`。
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Cosine]", leave=False, disable=None)
# ▶ L96 | `batch` 来自 `PairDataset` 的 collate：6 个张量 + 1 个 label。
    for step, batch in enumerate(pbar):
# ▶ L97-101 | 把句子 A 的三件套搬到 GPU；键名去掉 `_a` 后缀，直接对齐 `BertModel.forward` 的形参。
        batch_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            "token_type_ids": batch["token_type_ids_a"].to(device),
        }
# ▶ L102-106 | 同上，句子 B。
        batch_b = {
            "input_ids":      batch["input_ids_b"].to(device),
            "attention_mask": batch["attention_mask_b"].to(device),
            "token_type_ids": batch["token_type_ids_b"].to(device),
        }
# ▶ L107 | 0/1 的 LongTensor，形状 `[B]`。
        labels  = batch["label"].to(device)

# ▶ L109 | 一次前向编码两句；内部共用同一个 BERT。返回各 `[B, 768]`，**已 L2 归一化**。
        emb_a, emb_b = model(batch_a, batch_b)

# ▶ L111-112 | 把 0/1 映射成 −1/+1：`cosine_embedding_loss` 只认 ±1。浮点转换是必须的，否则 dtype 不匹配。
        # label 0→-1，1→+1（cosine_embedding_loss 要求 target ∈ {-1, +1}）
        cos_target = (labels.float() * 2 - 1)
# ▶ L113 | 正例 `1−cos`；负例 `max(0, cos−margin)`。**负例余弦已低于 0.3 时梯度为 0**，不再浪费算力。
        loss = F.cosine_embedding_loss(emb_a, emb_b, cos_target, margin=margin)

# ▶ L115 | 梯度累积：先把 loss 缩小再反传，等价于「大 batch 但小显存」。
        (loss / grad_accum).backward()
# ▶ L116 | 攒够 `grad_accum` 个 step 才真正更新一次。
        if (step + 1) % grad_accum == 0:
# ▶ L117 | 梯度裁剪到范数 1.0，防 BERT 微调偶发梯度爆炸。
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# ▶ L118 | 按梯度更新参数。
            optimizer.step()
# ▶ L119 | 学习率前进一步（线性 warmup + 线性衰减）。**顺序不能反**：先 step 优化器再 step 调度器。
            scheduler.step()
# ▶ L120 | 清梯度，进入下一轮累积。
            optimizer.zero_grad()

# ▶ L122 | `loss` 是 batch 平均，乘样本数还原成「总 loss」。
        total_loss    += loss.item() * labels.size(0)
# ▶ L123 | 累计样本数。
        total_samples += labels.size(0)
# ▶ L124 | 进度条后缀显示「目前平均 loss」，比单 batch loss 稳。
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")

        # 每 --log_every 步往 steps.jsonl 写一行（学生画 loss 曲线就读它）
# ▶ L127 | 允许不传日志器（调试时）。
        if logger is not None:
# ▶ L128-129 | 每 `log_every` 步往 `steps.jsonl` 写一行 `{epoch, step, loss, lr}`；`get_last_lr()` 取当前学习率。
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

# ▶ L131 | 返回本 epoch 平均训练 loss，写进 `train.json` 画曲线。
    return total_loss / total_samples


def train_one_epoch_triplet(model, loader, optimizer, scheduler, device,
                            epoch, total_epochs, margin, grad_accum, logger=None):
    """TripletLoss 训练 loop（logger 只做日志，不参与任何计算）"""
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Triplet]", leave=False, disable=None)
    for step, batch in enumerate(pbar):
        enc_a = {
            "input_ids":      batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            "token_type_ids": batch["token_type_ids_a"].to(device),
        }
        enc_p = {
            "input_ids":      batch["input_ids_p"].to(device),
            "attention_mask": batch["attention_mask_p"].to(device),
            "token_type_ids": batch["token_type_ids_p"].to(device),
        }
        enc_n = {
            "input_ids":      batch["input_ids_n"].to(device),
            "attention_mask": batch["attention_mask_n"].to(device),
            "token_type_ids": batch["token_type_ids_n"].to(device),
        }

        emb_a = model.encode(**enc_a)
        emb_p = model.encode(**enc_p)
        emb_n = model.encode(**enc_n)

        # triplet_margin_loss 默认用欧氏距离；
        # 由于 encode() 已 L2 归一化，向量在单位球上，欧氏距离与余弦距离单调相关
        loss = F.triplet_margin_loss(emb_a, emb_p, emb_n, margin=margin)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        bs = emb_a.size(0)
        total_loss    += loss.item() * bs
        total_samples += bs
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")

        if logger is not None:
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

    return total_loss / total_samples


# ── 主训练流程 ────────────────────────────────────────────────────────────

# ▶ L188 | 入口，所有副作用都在这里。
def main():
# ▶ L189 | 见第 6 节；默认值就是「课堂标准配置」。
    args = parse_args()

# ▶ L191-194 | 说明 dropout / shuffle / 负采样都吃随机数，不固定就无法区分「真提升」和「随机波动」。
    # ── 固定随机种子（--seed）────────────────────────────────────────────
    # 为什么必须固定：dropout、DataLoader 的 shuffle、TripletDataset 的负采样
    # 都要吃随机数。不固定时"同配置重跑"会得到不同 F1，就无法判断一次改动
    # 到底是真提升还是随机波动 —— 这是所有对比实验的前提。
# ▶ L195 | 管 `random`（三元组负采样、`shuffle` 的 Python 层随机）。
    random.seed(args.seed)
# ▶ L196 | 管 numpy 随机。
    np.random.seed(args.seed)
# ▶ L197 | 管 CPU 侧张量初始化与 dropout。
    torch.manual_seed(args.seed)
# ▶ L198 | 有卡才设 CUDA 种子。
    if torch.cuda.is_available():
# ▶ L199 | 管所有 GPU 的随机源；单卡也写上，换机器时不用改。
        torch.cuda.manual_seed_all(args.seed)

# ▶ L201 | 目录不存在就建，已存在不报错。
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
# ▶ L202 | 同上。
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # ── 日志三件套（从这一行起，所有 print 都会同步进 console.log）──────────
# ▶ L205 | 加 `--tag smoke` 时产物变成 `biencoder_cosine_smoke_*`，**不覆盖正式结果**。
    suffix = f"_{args.tag}" if args.tag else ""
# ▶ L206 | 决定日志与 ckpt 的命名前缀。
    method = f"biencoder_{args.loss}{suffix}"
# ▶ L207 | 建日志器；**从这行起 stdout 被同时写进 console.log**。
    logger = TrainLogger(method=method, args=args, root=ROOT, log_every=args.log_every)
    # 峰值显存只统计"本脚本开跑之后"的分配，不吃无关进程的历史峰值
# ▶ L209 | 清零显存峰值统计，只算本进程的数据。
    reset_gpu_peak()

# ▶ L211 | 自动选设备。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ▶ L212 | 日志里第一眼确认有没有用上 GPU。
    print(f"设备: {device}")
# ▶ L213-214 | 把关键超参打印出来，事后翻日志能知道这次跑的什么。
    print(f"Loss 类型: {args.loss}  池化策略: {args.pool}  "
          f"BERT 层数: {args.num_hidden_layers}  Epochs: {args.epochs}")

    # ── Tokenizer & DataLoader ────────────────────────────────────────────
# ▶ L217 | 用本地词表，不联网。
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
# ▶ L218 | 提示下一步可能慢（要读 3.4 万条 jsonl）。
    print("\nDataLoader 构建中...")

# ▶ L220 | 按损失选数据集类型。
    if args.loss == "cosine":
# ▶ L221-225 | 返回三个 loader，test 用 `_` 丢弃（AFQMC test 无正样本，评估只用 val）。
        train_loader, val_loader, _ = build_pair_loaders(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
            balance_train=args.balance_train,
        )
# ▶ L226-231 | 三元组只有两个 loader：train 是三元组，val 仍是句对。
    else:  # triplet
        train_loader, val_loader = build_triplet_loader(
            args.data_dir, tokenizer,
            max_length=args.max_length, batch_size=args.batch_size,
            balance_train=args.balance_train,
        )

# ▶ L233-234 | —
    # ── 模型 ─────────────────────────────────────────────────────────────
    print("\n构建模型...")
# ▶ L235-239 | 4 层 BERT + mean pool + dropout；工厂函数顺带打印参数量。
    model = build_biencoder(
        bert_path=args.bert_path,
        pool=args.pool,
        num_hidden_layers=args.num_hidden_layers,
    ).to(device)
# ▶ L240 | 可训练参数量写进 `train.json`（本次 45.6M）。
    logger.params = count_params(model)      # 可训练参数量写进 train.json

# ▶ L242-243 | 骨干 lr 小、防止预训练知识被破坏。
    # ── 分层学习率 ────────────────────────────────────────────────────────
    # BERT 骨干用较小 lr，防止预训练知识被过度破坏
# ▶ L244 | 骨干参数组。
    bert_params = list(model.bert.parameters())
# ▶ L245 | 头部参数组；Bi 的「头」只有 dropout 里那几个可训练权重（PyTorch 的 Dropout 无参数，这里实际是空列表，代码保留是为了与 Cross 对称）。
    head_params = list(model.dropout.parameters())

# ▶ L247-250 | 两组学习率：骨干 2e-5、头 1e-4；weight_decay 0.01。
    optimizer = AdamW([
        {"params": bert_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=0.01)

# ▶ L252 | 优化器真正更新的次数（不是 batch 数）。
    total_steps  = len(train_loader) * args.epochs // args.grad_accum
# ▶ L253 | 前 10% 步数做线性升温。
    warmup_steps = int(total_steps * args.warmup_ratio)
# ▶ L254-258 | 先线性升到峰值，再线性衰减到 0。
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
# ▶ L259 | 本机实测：1073 步 / 107 步 warmup。
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")

    # ── 训练循环 ──────────────────────────────────────────────────────────
# ▶ L262 | 与日志前缀一致，方便对照。
    ckpt_name = f"biencoder_{args.loss}{suffix}_best.pt"
# ▶ L263 | 完整路径。
    ckpt_path = CKPT_DIR / ckpt_name
# ▶ L264 | 最优指标初值。
    best_val_f1  = 0.0
# ▶ L265 | 记住最优轮次。
    best_epoch   = 0
# ▶ L266 | 记住最优轮次对应的阈值。
    best_thresh  = 0.5

# ▶ L268 | 1 起始，方便日志里读「第几轮」。
    for epoch in range(1, args.epochs + 1):
# ▶ L269 | 本轮计时起点。
        t0 = time.time()

# ▶ L271 | 分派训练函数。
        if args.loss == "cosine":
# ▶ L272-275 | 见第 3 节。
            train_loss = train_one_epoch_cosine(
                model, train_loader, optimizer, scheduler, device,
                epoch, args.epochs, args.margin, args.grad_accum, logger=logger,
            )
# ▶ L276-281 | 三元组版本，接口一致。
        else:
            train_loss = train_one_epoch_triplet(
                model, train_loader, optimizer, scheduler, device,
                epoch, args.epochs, args.margin, args.grad_accum, logger=logger,
            )

        # 每个 epoch 末评估 val（BiEncoder：相似度 + 阈值搜索）
# ▶ L283 | **每个 epoch 都在 val 上搜阈值**；返回 acc/f1/f1_pos/threshold/auc/similarities。
        val_metrics = eval_biencoder(model, val_loader, device)
# ▶ L284 | 本轮总耗时（训练 + 评估）。
        elapsed = time.time() - t0

# ▶ L286 | 取 Acc。
        val_acc = val_metrics["accuracy"]
# ▶ L287 | 取 F1(weighted)，**存 ckpt 的判据**。
        val_f1  = val_metrics["f1"]
# ▶ L288 | 取 F1(正例)，用来判断「少数类学没学会」。
        val_f1p = val_metrics["f1_pos"]
# ▶ L289 | 本轮在 val 上搜出的最优阈值。
        val_thr = val_metrics["threshold"]
# ▶ L290-294 | train_loss=... val_acc=... val_f1=... val_f1_pos=... threshold=... \| ...s")` | 一行日志同时给 5 个量，避免「只报 Acc 看不出问题」。
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_f1_pos={val_f1p:.4f} "
              f"threshold={val_thr:.2f} | "
              f"{elapsed:.0f}s")

        # 五件套写进 <method>_train.json：每 epoch 一行，便于课后画曲线
# ▶ L297-302 | 写进 `train.json` 的 epochs 数组；`extra` 里塞阈值和学习率。
        logger.log_epoch(
            epoch=epoch, train_loss=train_loss, epoch_time_s=elapsed,
            val_acc=val_acc, val_f1_weighted=val_f1, val_f1_pos=val_f1p,
            extra={"threshold": round(float(val_thr), 4),
                   "lr": scheduler.get_last_lr()[0]},
        )

# ▶ L304 | **按 F1(weighted) 严格大于**才更新；平手不覆盖，保证可复现。
        if val_f1 > best_val_f1:
# ▶ L305 | 更新最优值。
            best_val_f1 = val_f1
# ▶ L306 | 记录轮次。
            best_epoch  = epoch
# ▶ L307 | 记录阈值。
            best_thresh = val_thr
# ▶ L308-316 | **六个键就是「可复现」的全部信息**：结构参数（args 里的 pool/层数/max_len）、权重、阈值、当时的指标。
            torch.save({
                "epoch":      epoch,
                "state_dict": model.state_dict(),
                "threshold":  val_thr,
                "val_acc":    val_acc,
                "val_f1":     val_f1,
                "val_f1_pos": val_f1p,
                "args":       vars(args),
            }, ckpt_path)
# ▶ L317 | 日志可见存档动作。
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_f1={val_f1:.4f})")

    # ── 训练完成：写日志总结（总耗时/参数量/峰值显存）──────────────────────
# ▶ L320 | 累加各轮耗时（不含初始化的数据加载时间，故与 wall clock 略有差）。
    train_s = sum(r["epoch_time_s"] for r in logger.epochs)
# ▶ L321-328 | 写训练总结：总耗时、最优轮次、最优值、阈值、路径、显存峰值。
    logger.finalize(
        train_elapsed_s=round(train_s, 1),
        best_epoch=best_epoch,
        best_val_f1=round(best_val_f1, 4),
        threshold=round(float(best_thresh), 4),
        ckpt=str(ckpt_path),
        peak_gpu_mb=peak_gpu_mb(),
    )
# ▶ L329 | —
    print(f"\n训练完成。最优 val_f1={best_val_f1:.4f}（epoch {best_epoch}）")
# ▶ L330 | —
    print(f"最优 checkpoint → {ckpt_path}")
# ▶ L331 | 下一步命令，省得你翻文档。
    print(f"\n运行评估：python biencoder/evaluate.py --ckpt {ckpt_path}")


# ── 参数解析 ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="BiEncoder 训练（表示型文本匹配）")
# ▶ L338 | 自动解析 | 本地权重目录，换模型只改这里。
    parser.add_argument("--bert_path",         default=str(BERT_PATH),   type=str)
# ▶ L339 | `data/afqmc` | 换 LCQMC 做域迁移就用它。
    parser.add_argument("--data_dir",          default=str(DATA_DIR),    type=str)
# ▶ L340-342 | `cosine` | 二选一：`cosine` / `triplet`，决定数据集与损失。
    parser.add_argument("--loss",              default="cosine",
                        choices=["cosine", "triplet"],
                        help="训练损失类型：cosine（CosineEmbeddingLoss）或 triplet（TripletLoss）")
# ▶ L343-345 | `mean` | `cls/mean/max`；mean 对短句最稳。
    parser.add_argument("--pool",              default="mean",
                        choices=["cls", "mean", "max"],
                        help="句向量池化策略（Sentence-BERT 论文推荐 mean）")
# ▶ L346-347 | `4` | 只加载前 4 层，训练时间约为 12 层的 1/3。
    parser.add_argument("--num_hidden_layers", default=4,    type=int,
                        help="BERT Transformer 层数（默认 4 层快速验证；全量 12 层留给学生）")
# ▶ L348 | `3` | 少于 3 轮容易得到「欠训练」的反向结论。
    parser.add_argument("--epochs",            default=3,    type=int)
# ▶ L349 | `32` | 4 GB 显存下 32 已接近上限，OOM 就降到 16/8。
    parser.add_argument("--batch_size",        default=32,   type=int)
# ▶ L350 | `64` | 单句 token 上限；AFQMC p95 是 46，64 够。
    parser.add_argument("--max_length",        default=64,   type=int,  help="单句最大 token 数")
# ▶ L351 | `2e-5` | 骨干学习率，BERT 微调常用区间 1e-5~3e-5。
    parser.add_argument("--lr",                default=2e-5, type=float, help="BERT 层学习率")
# ▶ L352 | `5.0` | 头部学习率倍数（×5 = 1e-4）。
    parser.add_argument("--head_lr_mult",      default=5.0,  type=float, help="dropout 层学习率倍数")
# ▶ L353 | `0.1` | 前 10% 步数线性升温。
    parser.add_argument("--warmup_ratio",      default=0.1,  type=float)
# ▶ L354 | `1` | 梯度累积；显存不够时用它换「等效大 batch」。
    parser.add_argument("--grad_accum",        default=1,    type=int)
# ▶ L355-356 | `0.3` | 余弦损失与三元组损失共用。
    parser.add_argument("--margin",            default=0.3,  type=float,
                        help="CosineEmbeddingLoss 的 margin；TripletLoss 的 margin 同参数")
# ▶ L357-359 | `0` | >0 时训练集正负各半（总数=该值），用于配比消融。
    parser.add_argument("--balance_train",     default=0,    type=int,
                        help="训练集正负平衡采样（总数），0=用原始不均衡数据。"
                             "用于「类别配比 vs 训练范式」的对照消融，见 ARCHITECTURE §4.1 表三")
# ▶ L360-361 | `""` | 产物后缀，冒烟实验必加，防覆盖。
    parser.add_argument("--tag",               default="",   type=str,
                        help="输出后缀，避免覆盖默认配置的 checkpoint/日志")
# ▶ L362-363 | `42` | 影响 dropout/shuffle/负采样。
    parser.add_argument("--seed",              default=42,   type=int,
                        help="随机种子（影响 dropout / shuffle / 三元组负采样）；默认 42")
# ▶ L364-365 | `50` | 每 50 步写一行 steps.jsonl。
    parser.add_argument("--log_every",         default=50,   type=int,
                        help="每 N 步往 <method>_steps.jsonl 写一行（画 loss 曲线用）")
    return parser.parse_args()


# ▶ L369-370 | — | 被 import 时不执行训练。
if __name__ == "__main__":
    main()
