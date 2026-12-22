# -*- coding: utf-8 -*-
"""网页服务：发一张页面 + 把循环事件流推过去（标准库，无 FastAPI 依赖）。

    python web/server.py            # http://127.0.0.1:8032
    python web/server.py --open
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import config                              # noqa: E402
from agent.loop import run                 # noqa: E402
from tools import registry                 # noqa: E402


class ClientGone(Exception):
    pass


def _index_info() -> dict:
    p = config.INDEX_DIR / "index_meta.json"
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
        return {"count": meta.get("count"), "dim": meta.get("dim"),
                "built_at": meta.get("built_at"), "model": Path(meta.get("model_dir", "")).name}
    except Exception:                                          # noqa: BLE001
        return {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"          # 用关闭连接表示结束，省掉 chunked 编码
    server_version = "week10-rag-agent/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/health":
            missing = config.check()
            self._send_json({
                "ok": not missing, "missing": missing,
                "llm_key": bool(config.DEEPSEEK_API_KEY),
                "model": config.LLM_MODEL,
                "search_url": config.SEARCH_URL,
                "index": _index_info(),
                "tools": {"local": registry.names("local"),
                          "web": registry.names("web"),
                          "auto": registry.names("auto")},
            })
            return

        self.send_error(404)

    def do_POST(self):
        if self.path != "/run":
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self.send_error(400, "body 不是 JSON")
            return

        question = (req.get("question") or "").strip()
        mode = (req.get("mode") or "auto").strip()
        if mode not in config.MODES:
            mode = "auto"
        max_steps = int(req.get("max_steps") or config.DEFAULT_MAX_STEPS)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(event: dict) -> None:
            try:
                self.wfile.write(("data: " + json.dumps(event, ensure_ascii=False) + "\n\n")
                                 .encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise ClientGone()

        try:
            if not question:
                raise ValueError("问题不能为空")
            from agent.llm import ChatLLM, LLMError
            try:
                llm = ChatLLM()
            except LLMError as e:
                raise ValueError(str(e))
            run(question, llm, emit=emit, max_steps=max_steps, mode=mode)
        except ClientGone:
            return
        except Exception as e:                                 # noqa: BLE001
            try:
                emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
                emit({"type": "end"})
            except ClientGone:
                return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=config.WEB_HOST)
    ap.add_argument("--port", type=int, default=config.WEB_PORT)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    missing = config.check()
    if missing:
        print("启动失败，缺这些：", *missing, sep="\n  ")
        return 2

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    url = f"http://{args.host}:{args.port}"

    # 预热：0.6B 的 embedding 模型第一次编码要十几秒（加载权重），
    # 不预热的话「服务刚起来的第一问」会莫名其妙慢 10 秒，看起来像服务有问题。
    print("预热 embedding 模型…", end="", flush=True)
    try:
        from knowledge.retrieve import get_retriever
        get_retriever().search("预热", top_k=1)
        print(" 完成")
    except Exception as e:                                     # noqa: BLE001
        print(f" 失败（{type(e).__name__}: {e}），本地问答可能不可用")

    print(f"服务已启动：{url}")
    print(f"  模型 {config.LLM_MODEL}   词库 {_index_info().get('count')} 条   "
          f"Key {'已配置' if config.DEEPSEEK_API_KEY else '缺失'}")
    print("Ctrl+C 停止")
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
