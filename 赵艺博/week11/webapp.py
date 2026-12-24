import asyncio, json, sys, webbrowser, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import run

HOST="127.0.0.1:18761"
URL="http://"+HOST
BOOK=run.BOOK if run.BOOK.exists() else run.BASE/"sample.html"
catalog={i:s.h2.get_text() for i,s in run.chapters(BOOK).items()}
lock=threading.Lock()

class Handler(BaseHTTPRequestHandler):
    def send_data(self,data,status=200):
        html=isinstance(data,bytes)
        body=data if html else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host")!=HOST: return self.send_error(403)
        if self.path=="/": return self.send_data((run.BASE/"index.html").read_bytes())
        if self.path=="/catalog": return self.send_data(dict(chapters=catalog,model=run.MODEL.is_dir()))
        self.send_error(404)

    def do_POST(self):
        if self.path!="/run" or self.headers.get("Host")!=HOST or self.headers.get("Origin")!=URL:
            return self.send_error(403)
        try:
            n=int(self.headers["Content-Length"])
            if not 0<n<=4096: raise ValueError()
            d=json.loads(self.rfile.read(n))
            q=d["question"].strip()
            if not 0<len(q)<=400: raise ValueError()
        except (ValueError,TypeError,KeyError,AttributeError):
            return self.send_data(dict(error="请填写 1 至 400 字的复习需求"),400)
        try:
            with lock:
                result=asyncio.run(run.run(q,BOOK,d.get("model") is True))
        except Exception as e:
            return self.send_data(dict(error="运行失败，请检查讲义或模型环境。"+str(e)[:180]),500)
        self.send_data(result)

if __name__=="__main__":
    try:
        server=ThreadingHTTPServer(("127.0.0.1",18761),Handler)
    except OSError:
        import urllib.request
        with urllib.request.urlopen(URL+"/catalog",timeout=3) as r:
            if "chapters" not in json.load(r): raise
        webbrowser.open(URL)
        sys.exit()
    print(URL,"  Ctrl+C 停止服务",flush=True)
    if "--silent" not in sys.argv: webbrowser.open(URL)
    server.serve_forever()
