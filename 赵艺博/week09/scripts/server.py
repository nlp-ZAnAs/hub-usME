"""第九周 HTML 工具台：Flask 本地服务。"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools import openai_tools  # noqa: E402

app = Flask(__name__, static_folder=str(WEB), static_url_path="")

_agent = None
_agent_error: str | None = None
_lock = threading.Lock()
_device = "xpu"


def _ensure_agent():
    global _agent, _agent_error
    if _agent is not None:
        return _agent
    with _lock:
        if _agent is not None:
            return _agent
        try:
            from agent import ToolAgent

            print(f"[server] loading ToolAgent on {_device} ...", flush=True)
            _agent = ToolAgent(device=_device, max_new_tokens=256)
            _agent_error = None
            print("[server] model ready", flush=True)
        except Exception as e:
            _agent_error = str(e)
            print("[server] load failed:", e, flush=True)
            raise
    return _agent


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/api/health")
def health():
    tools = [
        {"name": t["function"]["name"], "description": t["function"]["description"]}
        for t in openai_tools()
    ]
    return jsonify(
        {
            "ok": _agent_error is None,
            "model_loaded": _agent is not None,
            "device": _device,
            "tools": tools,
            "error": _agent_error,
        }
    )


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"ok": False, "error": "query 为空"}), 400
    try:
        agent = _ensure_agent()
        log = agent.run(query, max_rounds=3)
        return jsonify(
            {
                "ok": True,
                "query": query,
                "final": log.final,
                "steps": log.steps,
            }
        )
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def main():
    import argparse

    global _device
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7869)
    p.add_argument("--device", default="xpu")
    p.add_argument("--preload", action="store_true", help="启动时预加载 Qwen")
    args = p.parse_args()
    _device = args.device
    if args.preload:
        try:
            _ensure_agent()
        except Exception:
            pass
    print(f"[server] open http://{args.host}:{args.port}/", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
