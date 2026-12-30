"""与模型的流式交互。

边生成边打印，累积成一条完整的 assistant 消息。
父 agent 用 verbose=True 实时打印；子 agent 用 verbose=False，
把过程输出留在自己的缓冲区里，只把结论回传。
"""

from config import MODEL_NAME, REASONING_PREVIEW_CHARS, get_chat_client
from console import ANSWER_MAX_CHARS, STREAM_MAX_CHARS, emit, emit_stream

# ANSI 颜色：Windows 控制台默认不解析转义序列，需在 main() 里先 enable_ansi()
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.1,
    verbose: bool = True,
) -> dict:
    """流式调用模型：边生成边打印，返回组装好的一条 assistant 消息 dict。

    返回结构：{"role": "assistant", "content": str, "tool_calls": [...]}（无工具调用时不含 tool_calls）
    """
    kwargs = {"model": MODEL_NAME, "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
    stream = get_chat_client().chat.completions.create(stream=True, **kwargs)
    return collect_stream(stream, verbose=verbose)


def collect_stream(stream, verbose: bool = True) -> dict:
    """把流式响应累积成完整的 assistant 消息：文本边收边打印，tool_calls 按 index 拼接"""
    content_parts: list[str] = []
    tool_calls: list[dict] = []
    reasoning_chars = 0
    reasoning_ellipsis = False
    reasoning_started = False
    answering_started = False
    stream_state = {"printed": 0, "stopped": False}  # 思考过程的流式打印累计上限
    answer_state = {"printed": 0, "stopped": False}  # 回答正文的流式打印累计上限

    for chunk in stream:
        if not chunk.choices:
            continue  # 末尾可能发来只带 usage 统计的块
        delta = chunk.choices[0].delta

        # 推理模型的思考过程：只打印开头一小段当进度提示，不进对话历史
        reasoning = getattr(delta, "reasoning_content", "") or ""
        if reasoning:
            if not reasoning_started:
                if verbose:
                    emit(f"{DIM}[思考]{RESET} ", end="", flush=True)
                reasoning_started = True
            reasoning_chars += len(reasoning)
            if reasoning_chars <= REASONING_PREVIEW_CHARS:
                if verbose:
                    emit_stream(reasoning, stream_state, STREAM_MAX_CHARS)
            elif not reasoning_ellipsis:
                if verbose:
                    emit(f"{DIM}...{RESET}", end="", flush=True)
                reasoning_ellipsis = True

        if delta.content:
            if not answering_started:
                if reasoning_started:
                    if verbose:
                        emit(f"{DIM}（思考共 {reasoning_chars} 字符）{RESET}")
                        emit(f"{GREEN}[回答]{RESET} ", end="", flush=True)
                answering_started = True
            content_parts.append(delta.content)
            if verbose:
                emit_stream(delta.content, answer_state, ANSWER_MAX_CHARS)
        for piece in delta.tool_calls or []:
            # 同一条 tool_call 会分成多片到达，用 index 归位后逐片拼接
            while len(tool_calls) <= piece.index:
                tool_calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call = tool_calls[piece.index]
            if piece.id:
                call["id"] = piece.id
            if piece.function and piece.function.name:
                call["function"]["name"] = piece.function.name
            if piece.function and piece.function.arguments:
                call["function"]["arguments"] += piece.function.arguments

    message: dict = {"role": "assistant", "content": "".join(content_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message
