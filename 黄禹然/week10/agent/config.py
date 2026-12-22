"""
配置：密钥从 .env 文件或环境变量读取，代码库里不出现任何真实 key 值。

为什么这样：
  - key 写进代码/笔记/对话就可能泄露；.env 在本地、被 .gitignore 排除，不进版本库。
  - 读 .env 用零依赖解析（不装 python-dotenv），省事。

读取优先级：环境变量 > .env 文件 > 无（不设就报错，绝不内嵌假 key）。

用法（用户自己填，不要发给助手）：
  1. 把 agent/.env.example 复制成 agent/.env
  2. 在 .env 里填入自己的 key（见模板注释）
     LLM 用 DeepSeek：base_url=https://api.deepseek.com，model=deepseek-flash
  3. 运行 `python agent/config.py` 自检（不显示 key 值）
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = Path(__file__).resolve().parent / ".env"


def _load_dotenv(path: Path) -> None:
    """极简 .env 解析：KEY=VALUE，# 注释，忽略空行。已存在的环境变量优先。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)  # 环境变量优先，.env 兜底


_load_dotenv(ENV_PATH)

# ---------- LLM ----------
LLM_API_KEY = os.getenv("NETAGENT_LLM_API_KEY")
LLM_BASE_URL = os.getenv("NETAGENT_LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("NETAGENT_LLM_MODEL", "deepseek-flash")

# ---------- 搜索 ----------
SEARCH_PROVIDER = os.getenv("NETAGENT_SEARCH_PROVIDER", "tavily")
SEARCH_API_KEY = os.getenv("NETAGENT_SEARCH_API_KEY")

# ---------- 路径 ----------
EVAL_DIR = ROOT / "eval"
SNAPSHOTS_DIR = EVAL_DIR / "snapshots"
QUESTIONS_PATH = EVAL_DIR / "questions.json"
INDEX_TMP = ROOT / "data" / "index_tmp"


def check(need_llm: bool = True, need_search: bool = True) -> list[str]:
    """返回缺失的变量名列表；空列表代表齐全。"""
    missing = []
    if need_llm and not LLM_API_KEY:
        missing.append("NETAGENT_LLM_API_KEY")
    if need_search and not SEARCH_API_KEY:
        missing.append("NETAGENT_SEARCH_API_KEY")
    return missing


if __name__ == "__main__":
    miss = check()
    if miss:
        print("缺少配置：", ", ".join(miss))
        print("把 agent/.env.example 复制成 agent/.env 并填入；不要发给任何人。")
    else:
        print(f"配置齐全：model={LLM_MODEL}, base={LLM_BASE_URL}, search={SEARCH_PROVIDER}")
        print(f".env 来源：{ENV_PATH}（key 值不显示）")
