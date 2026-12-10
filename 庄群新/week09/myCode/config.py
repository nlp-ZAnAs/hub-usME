# -*- coding: utf-8 -*-
"""week09 作业 · 全局路径与运行开关

设计原则：
  1. 权重一律引用已有文件，不复制、不改动原始作业目录。
  2. 所有路径集中在这里，别散落到各工具里（换机器只改一个文件）。
  3. 所有开关走环境变量，命令行参数只做覆盖。
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # ...\week09\myCode

# 个人作业区根目录（week01~week09 都在里面）
SHARED = Path(r"D:\BaiduNetdiskDownload\AILearningSpace\Python\hub-usME\庄群新")

# ── 三个模型的权重 ────────────────────────────────────────────────
CKPT_LANGID = Path(os.getenv("W9_CKPT_LANGID", SHARED / "week03" / "langid_rnn_v12.pt"))
CKPT_CLASSIFY = Path(os.getenv("W9_CKPT_CLASSIFY", SHARED / "week06" / "models" / "bert_ckpt.pt"))
CKPT_MATCH = Path(os.getenv(
    "W9_CKPT_MATCH",
    SHARED / "week08" / "exp_bq_mini" / "code" / "outputs" / "checkpoints"
    / "biencoder_cosine_bqmini_best.pt",
))

# 分类模型的骨干：优先用 ckpt 里记的 model_dir，这里只是兜底
BERT_DIR = Path(os.getenv("W9_BERT_DIR", r"D:\BaiduNetdiskDownload\week4-语言模型\bert-base-chinese"))

# ── 运行设备 ──────────────────────────────────────────────────────
def pick_device() -> str:
    d = (os.getenv("W9_DEVICE") or "").strip().lower()
    if d in ("cpu", "cuda"):
        return d
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


DEVICE = pick_device()

# ── LLM 网关（OpenAI 兼容）────────────────────────────────────────
# 优先 LLM_API_KEY，其次 DEEPSEEK_API_KEY；没有 Key 时只能用 --mock-llm
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or ""
LLM_BASE_URL = (os.getenv("LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL") or "deepseek-chat"

DEFAULT_MAX_STEPS = int(os.getenv("W9_MAX_STEPS", "8"))

WEB_HOST = os.getenv("W9_HOST", "127.0.0.1")
WEB_PORT = int(os.getenv("W9_PORT", "8031"))


def check_model_files() -> list[str]:
    """启动前自检，返回缺失文件的清单（空=齐全）。"""
    missing = []
    for p in (CKPT_LANGID, CKPT_CLASSIFY, CKPT_MATCH):
        if not Path(p).is_file():
            missing.append(str(p))
    if not (BERT_DIR / "config.json").is_file():
        missing.append(str(BERT_DIR / "config.json"))
    return missing