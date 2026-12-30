"""终端输出：并发打印锁 + 统一截断。

两条约束：
- 并发：子 agent 并发执行时，用全局锁把每次打印串行化，避免输出交错花屏；
- 截断：任何打印内容都有上限，避免刷屏影响日志分析。
"""

import threading

PRINT_LOCK = threading.RLock()
_LOCAL = threading.local()

EMIT_MAX_CHARS = 300      # 单条打印内容的最大字符数
STREAM_MAX_CHARS = 8000   # 思考过程流式打印累计上限
ANSWER_MAX_CHARS = 50000  # 回答正文流式打印累计上限（兜底，正常回答不会触顶）


def _clip(text: str, limit: int) -> str:
    """截断过长的内容，并标注原长度"""
    if len(text) <= limit:
        return text
    return text[:limit] + f"...（已截断，原长 {len(text)} 字符）"


def emit(*args, sep: str = " ", end: str = "\n", flush: bool = False,
         max_chars: int = EMIT_MAX_CHARS) -> None:
    """带锁打印：每个参数统一截断"""
    with PRINT_LOCK:
        print(*[_clip(str(arg), max_chars) for arg in args], sep=sep, end=end, flush=flush)


def emit_stream(text: str, state: dict, limit: int) -> None:
    """流式打印：单块保持完整，累计超过上限后停止打印"""
    if state.get("stopped"):
        return
    printed = state.get("printed", 0)
    if printed + len(text) > limit:
        with PRINT_LOCK:
            print(f"\n...（流式输出超过 {limit} 字符，已停止打印）")
        state["stopped"] = True
        return
    state["printed"] = printed + len(text)
    with PRINT_LOCK:
        print(text, end="", flush=True)


def set_quiet(quiet: bool) -> None:
    """设置当前线程是否抑制详细输出（子 agent 线程用）"""
    _LOCAL.quiet = quiet


def is_quiet() -> bool:
    """当前线程是否处于抑制详细输出的状态"""
    return getattr(_LOCAL, "quiet", False)


def emit_detail(*args, sep: str = " ", end: str = "\n", flush: bool = False,
                max_chars: int = EMIT_MAX_CHARS) -> None:
    """详细输出：子 agent 线程里抑制，只留一行调用流水"""
    if is_quiet():
        return
    emit(*args, sep=sep, end=end, flush=flush, max_chars=max_chars)
