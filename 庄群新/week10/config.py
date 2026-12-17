# -*- coding: utf-8 -*-
"""week10 作业 · 全局配置（路径 / Key / 服务端口全在这里）

原则和 week09 一致：所有开关走环境变量，路径集中一处，换机器只改一个文件。
唯一的例外是 Key：为了「拿到就能跑」，允许放 week10/secret.env（不进版本库）；
环境变量优先，secret.env 只是兜底。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_secret_env() -> None:
    """把 secret.env 里没在环境变量中的项补进来。格式：KEY=VALUE，一行一条。"""
    path = ROOT / "secret.env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_secret_env()

# ── 模型网关（OpenAI 兼容）──────────────────────────────────────────
DEEPSEEK_API_KEY = (os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
LLM_BASE_URL = (os.getenv("LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL") or "deepseek-flash"
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "90"))

# ── 联网搜索（DeepSeek 工具 API，就是文档里的「网页搜索」）───────────
SEARCH_URL = (os.getenv("DEEPSEEK_SEARCH_URL")
              or f"{LLM_BASE_URL}/v1/tools/search")
SEARCH_TIMEOUT = int(os.getenv("SEARCH_TIMEOUT", "60"))

# ── 本地知识库 ────────────────────────────────────────────────────
KNOWLEDGE_DIR = ROOT / "knowledge"
INDEX_DIR = KNOWLEDGE_DIR / "index"
EMBEDDING_DIR = Path(os.getenv("QWEN3_EMBEDDING_PATH",
                               r"D:\BaiduNetdiskDownload\Qwen3-Embedding-0.6B"))

# ── Agent ────────────────────────────────────────────────────────
DEFAULT_MAX_STEPS = int(os.getenv("W10_MAX_STEPS", "6"))
MODES = ("local", "web", "auto")

# ── Web ──────────────────────────────────────────────────────────
WEB_HOST = os.getenv("W10_HOST", "127.0.0.1")
WEB_PORT = int(os.getenv("W10_PORT", "8032"))


def check() -> list[str]:
    """启动自检：返回缺什么（空 = 齐全）。"""
    missing = []
    if not (EMBEDDING_DIR / "config.json").is_file():
        missing.append(f"embedding 模型：{EMBEDDING_DIR}")
    if not (INDEX_DIR / "embeddings.npy").is_file():
        missing.append(f"向量索引：{INDEX_DIR / 'embeddings.npy'}（先跑 knowledge/build_index.py）")
    if not DEEPSEEK_API_KEY:
        missing.append("DEEPSEEK_API_KEY（写在环境变量或 week10/secret.env）")
    return missing
