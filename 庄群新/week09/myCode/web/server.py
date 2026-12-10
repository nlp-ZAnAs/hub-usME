# -*- coding: utf-8 -*-
"""网页服务：只做两件事——发一张页面、把循环事件流推过去。

刻意不用 FastAPI：这台机器的 py312 里没装，而 SSE 本来就是「一个 chunked 响应」，
标准库足够。少一层依赖，作业在别人机器上也更容易跑起来。

    python web/server.py            # http://127.0.0.1:8031
    python web/server.py --open
"""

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


class ClientGone(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"          # 用关闭连接表示结束，省掉 chunked 编码
    server_version = "week9-agent/1.0"

    def log_message(self, fmt, *args):      # 别把每条请求都打到 stderr
        pass

    # ── 静态页 ────────────────────────────────────────────────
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
            payload = json.dumps({
                "ok": not config.check_model_files(),
                "missing": config.check_model_files(),
                "device": config.DEVICE,
                "llm_key": bool(config.LLM_API_KEY),
                "model": config.LLM_MODEL,
            }, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_error(404)

    # ── 跑一次循环，边跑边推 ──────────────────────────────────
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
        use_mock = bool(req.get("mock"))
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

            if use_mock:
                from agent.llm import MockLLM
                llm = MockLLM(ROOT / "eval" / "mock_plan.json")
                question = llm.question if not question else question
                if question != llm.question:
                    # 剧本是固定的：只允许跑示例问题，免得界面显示的动作和问题对不上
                    raise ValueError("剧本模式只支持示例问题；换个问题请关掉 mock、用真实模型")
            else:
                from agent.llm import ChatLLM, LLMError
                try:
                    llm = ChatLLM()
                except LLMError as e:
                    raise ValueError(str(e))

            run(question, llm, emit=emit, max_steps=max_steps)
        except ClientGone:
            return
        except Exception as e:
            try:
                emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
                emit({"type": "end"})
            except ClientGone:
                return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=config.WEB_HOST)
    ap.add_argument("--port", type=int, default=config.WEB_PORT)
    ap.add_argument("--open", action="store_true", help="启动后打开浏览器")
    args = ap.parse_args()

    missing = config.check_model_files()
    if missing:
        print("缺少模型文件：", *missing, sep="\n  ")
        return 2

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    url = f"http://{args.host}:{args.port}"
    print(f"服务已启动：{url}   设备 {config.DEVICE}   "
          f"{'有 Key' if config.LLM_API_KEY else '无 Key（用剧本模式）'}")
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