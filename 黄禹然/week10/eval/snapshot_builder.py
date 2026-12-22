"""
快照构建：联网抓一批网页 → 冻结成快照池（不可变）

为什么需要：评测时不用实时网（网页会变、gold 会过期），
改用冻结快照 → 分数可复现（week10 第一铁律）。

每个 snapshot 是一组预抓好的页面，评测时 orchestrator 用 mode="snapshot" 直接读。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
import config
import search as search_mod
import fetch as fetch_mod

SNAPSHOTS_DIR = config.SNAPSHOTS_DIR

# 每个快照：搜索查询（用来抓页面）
SNAPSHOT_QUERIES = {
    "szse_2025_h1": "萤石网络 2025 年半年度报告 营业收入",
    "szse_2025_q3": "萤石网络 2025 年第三季度报告 净利润",
    "szse_2025_annual": "萤石网络 2025 年年度报告 营业收入",
    "hik_2025_h1": "海康威视 2025 年半年度报告 营业收入",
    "ezviz_product": "萤石 S10 视频通话摄像机 像素 Y5000FVX 掌静脉",
    "ezviz_history": "萤石 发展历程 蓝海大模型 品牌诞生",
    "cross_2024": "萤石网络 2024 年营业收入 净利润 年报",
    "cross_2025_q3": "萤石网络 2025 前三季度营业收入",
    "cross_2025_annual": "萤石网络 2025 年报 营业收入 59.01亿",
    "ezviz_news": "萤石 2025 发布 启明 AI 人脸视频锁 Y5000FVX",
    "shareholder": "萤石网络 控股股东 海康威视 持股",
    "no_2030": "萤石网络 2030 年 营收 预测",
    "no_realtime": "萤石网络 股价",
}


def build_one(name: str, query: str, top_k: int = 5) -> dict:
    """抓一个快照：搜索 top_k 条 → 抓正文 → 冻结。"""
    pages = []
    for c in search_mod.search(query, top_k=top_k):
        try:
            page = fetch_mod.fetch(c["url"])
            page["title"] = c.get("title", "")
            pages.append(page)
        except Exception as e:
            print(f"  [跳过] {c['url']}: {e}")
    return {"name": name, "query": query, "pages": pages}


def build_all(force: bool = False) -> None:
    """建全部快照。已存在的跳过（冻结不可变），除非 force。"""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, query in SNAPSHOT_QUERIES.items():
        out = SNAPSHOTS_DIR / f"{name}.json"
        if out.exists() and not force:
            print(f"[跳过] {name}（已冻结）")
            continue
        print(f"[抓取] {name}: {query}")
        snap = build_one(name, query)
        out.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  → {len(snap['pages'])} 页")


def load_snapshot(name: str) -> dict:
    """评测时加载一个快照。"""
    path = SNAPSHOTS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"快照不存在：{path}，先跑 snapshot_builder.build_all()")
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    if config.check(need_llm=False, need_search=True):
        print("搜索 key 未配置")
        raise SystemExit(1)
    build_all()
