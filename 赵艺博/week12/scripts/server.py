"""面向用户的本地页面：提问后由主 harness 决定是否分头调研。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import Harness  # noqa: E402
from policy import QwenPolicy, ScriptedPolicy  # noqa: E402

WEB = ROOT / "web"
app = Flask(__name__, static_folder=str(WEB), static_url_path="")
QWEN = None


def get_policy(mode: str):
    global QWEN
    if mode == "qwen":
        if QWEN is None:
            QWEN = QwenPolicy()
        return QWEN
    return ScriptedPolicy()


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"ok": True})


@app.post("/api/ask")
def ask():
    body = request.get_json(silent=True) or {}
    query = str(body.get("query") or "").strip()
    mode = str(body.get("mode") or "scripted")
    if not query:
        return jsonify({"ok": False, "error": "请先输入问题"}), 400
    events = []
    harness = Harness(get_policy(mode), emit=events.append, work_delay=0.25)
    log = harness.run(query)
    return jsonify({"ok": True, "final": log.final, "jobs": log.jobs, "events": log.events, "trace": log.to_dict()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7871)
    parser.add_argument("--preload-qwen", action="store_true")
    args = parser.parse_args()
    if args.preload_qwen:
        get_policy("qwen")
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
