"""
统一入口：在终端里跑一次 Agent 问答，并打印轨迹。

用法：
  python main.py "茅台现在多少钱？"
  python main.py "茅台现价换算成美元是多少" --mode cli
  python main.py "宁德时代最近有什么新闻" --mode mcp

三种模式共用同一套工具、同一个循环、同一份轨迹，只是接入方式不同。

运行结果
C:\Users\cpt\Desktop\DL\week10-RAG与图谱\code>python main.py "萤石网络2024年的营业收入是多少" --mode function_call

[模式] function_call    [工具] search_report, query_graph, web_search

  → 第 1 步  search_report  {'query': '营业收入是多少', 'company': '萤石网络', 'year': '2024', 'top_k': 5}
    [ERR(exec_error)]   192ms  检索失败：RuntimeError: Error in __cdecl faiss::FileIOReader::FileIOReader(const char *) at D:\a\faiss\faiss\faiss\impl\io.cpp:71: Error: 'f' failed: could not open
  → 第 2 步  search_report  {'query': '营业收入', 'company': '萤石网络', 'year': '2024', 'top_k': 5, 'mode': 'bm25'}
    [ERR(exec_error)]    61ms  检索失败：RuntimeError: Error in __cdecl faiss::FileIOReader::FileIOReader(const char *) at D:\a\faiss\faiss\faiss\impl\io.cpp:71: Error: 'f' failed: could not open
  → 第 3 步  web_search  {'query': '萤石网络 2024年年度报告 营业收入 同比增长', 'count': 5}
    [OK ]   452ms  联网搜索到 5 条结果（DeepSeek Search）： | [1] 杭州萤石网络股份有限公司2024年度业绩快报公告 |     URL: https://www.sse.com.cn/disclosure/listedinfo/announcement/c/new/2025-02-22/688475_202502

[答案] **先说一句工具情况**：本课年报语料检索工具目前报错（`faiss.bin` 索引文件找不到，错误为 `No such file or directory`），我试了 hybrid 和 bm25 两路都失败，因此**无法给出带「公司 年份 页码」引用的语料库答案**。下面改用公开披露文件核对， 数据同样可靠，但它可追溯到公告原文，无法追溯到页码：

## 萤石网络（688475）2024 年营业收入

- **营业总收入：544,193.99 万元，约 54.42 亿元**
- 同比 **+12.41%**（上年同期调整后为 484,106.56 万元）
- 同期归母净利润 50,392.77 万元，同比 **−10.52%**

**来源**：
- 2024 年度业绩快报公告（2025-02-22，上交所）：https://www.sse.com.cn/disclosure/listedinfo/announcement/c/new/2025-02-22/688475_20250222_O4HG.pdf —— 其中列示营业总收入 544,193.99 万元，增幅 12.41%；快报注明这是未经审计的初步核算数，最终 以年报为准。
- 中金公司 2024 年度持续督导现场检查报告（2025-04-26）：http://static.cninfo.com.cn/finalpage/2025-04-26/1223300585.PDF —— 其中写明「公司 2024 年实现营业收入 544,193.99 万元，较上年同期增长 12.41%」。
- 证券时报（2025-04-11 年报发布报道）：https://stcn.com/article/detail/1657505.html —— 「实现营业收入 54.42 亿元，同比增长 12.41%；净利润 5.04 亿元，同比下降 10.52%」。

依据年报口径的公司解释，营收增长主要来自持续推出有竞争力的产品、拓展和优化境内外渠道建设；净利润下降则与新品前期市场建设期营销费用投入加大有关（见上述持续督导报告与年报问询回复类文件 https://static.cninfo.com.cn/finalpage/2025-04-22/1223189384.PDF）。

口径上有一点要注意：上年同期数据因同一控制下企业合并及《企业会计准则解释第18号》进行过重述，因此调整前为 483,974.49 万元、调整后为 484,106.56 万元；12.41% 的增速按调整后口径计算。以上仅为数据核对陈述，不含任何投资判断；如需语料库的页码级引 用，建议先修复索引文件后再查一次。

[统计] 3 步 / 失败 2 次 / 5786ms / token {'prompt': 3530, 'completion': 657}
[墙钟] 5930ms
"""

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ['LLM_API_KEY']=''

MODES = ("function_call", "cli", "mcp")


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            print(f"  → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="投研 Agent 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mock", action="store_true",
                        help="离线模式：工具改为回放录制好的真实响应，不联网")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # mock 由一个环境变量控制，放在这里设置，registry 在调用时读取，
    # 所以不需要把 mock 开关一路透传到每个工具里。
    if args.mock:
        import os
        os.environ["TOOLS_MOCK"] = "1"
        print("[离线模式] 工具将回放 tools/fixtures.json 中的录制样例，不联网\n")

    # 先确认模型配置有没有配好。
    # 客户端是懒加载的：不预检的话，「没配 Key」会在十几层调用栈之后才炸，
    # 学生看到的是 traceback —— 其实只需要一句「去设环境变量」。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        if args.mode == "function_call":
            from modes.function_call.runner import run as run_fc
            traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
        elif args.mode == "cli":
            from modes.cli.runner import run as run_cli
            traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
        else:
            from modes.mcp.runner import run as run_mcp
            traj = run_mcp(args.question, emit=emit, max_steps=args.max_steps)
    except Exception as e:
        # 网络类错误单独给提示：公司网络对 api.deepseek.com 做 TLS 中间人时，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 是否能访问（公司网络可能对 api.deepseek.com 做 TLS 中间人）；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 只想验证流程可以先加 --mock（工具走离线样例，但模型调用仍需联网）。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
