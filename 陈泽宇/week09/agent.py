"""Run local Qwen function calling with tool results passed back as tool messages."""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolbox import ROOT, Toolbox, failure

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
BASE_SYSTEM = (
    "你是中文购物和算术助手。答案简明，只写最终结果和单位。"
    "文具目录是本地演示数据，缺少单价就说明查不到或请用户补充，不猜价格。"
    "题意不清时先问清数量、商品或单价。常识题直接回答。"
)
TOOL_SYSTEM = (
    "\n用户询问目录商品价格时，先调用 lookup_price。每次只能查一个商品。"
    "有四则运算时调用 calculator，expression 只含数值和运算符。"
    "需要用目录价格计算总价时先查齐单价，再把返回的数值代入 calculator。"
    "查价响应中的 price 是单价，unit 是计量单位。收到单价后如果用户问总价或找零，"
    "下一条助手消息继续发 calculator 调用，拿到 value 后才回答。"
    "例如用户买 5 件，工具返回 price=2.40，就继续调用 calculator，参数 expression 为 2.40*5。"
    "工具返回除零或缺少单价时说明原因。只问单价时，直接回答查到的价格和单位。"
    "表达式必须保留题目中的括号。"
)


class InvalidCall(ValueError):
    pass


def parse_response(text):
    matches = list(CALL_BLOCK.finditer(text))
    prose = CALL_BLOCK.sub("", text).strip()
    if "<tool_call" in prose or "</tool_call>" in prose:
        raise InvalidCall("工具调用标签不完整。")
    calls = []
    for match in matches:
        try:
            obj = json.loads(match[1])
        except ValueError as exc:
            raise InvalidCall("工具参数不是合法 JSON。") from exc
        if (not isinstance(obj, dict) or set(obj) != {"name", "arguments"}
                or not isinstance(obj["name"], str) or not isinstance(obj["arguments"], dict)):
            raise InvalidCall("工具调用应包含字符串 name 和对象 arguments。")
        calls.append(obj)
    return prose, calls


class Qwen:
    def __init__(self, path=None, device="auto", adapter=None):
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else "cpu" if device == "auto" else device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        kwargs = {"revision": REVISION} if path is None else {}
        source = str(path) if path is not None else MODEL
        dtype = (torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                 else torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=dtype, attn_implementation="sdpa", **kwargs).to(self.device).eval()
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        if "<tool_call>" not in self.tokenizer.chat_template:
            raise ValueError("需要一个带 Qwen 工具调用模板的 tokenizer")

    @torch.inference_mode()
    def reply(self, messages, specs):
        rendered = self.tokenizer.apply_chat_template(messages, tools=specs or None,
                                                       tokenize=False, add_generation_prompt=True)
        model_input = self.tokenizer(rendered, return_tensors="pt",
                                     add_special_tokens=False).to(self.device)
        if model_input["input_ids"].shape[1] > 4096:
            raise ValueError("对话超过 4096 输入 token")
        start = time.perf_counter()
        output = self.model.generate(**model_input, max_new_tokens=128, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=self.tokenizer.pad_token_id)
        generated = output[0, model_input["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, {"seconds": time.perf_counter()-start,
                      "prompt_tokens": model_input["input_ids"].shape[1], "new_tokens": len(generated)}


def run_agent(model, question, toolbox, *, tools=True, max_rounds=7, max_calls=8):
    if not question.strip() or len(question) > 600:
        raise ValueError("请提供 1–600 字的问题")
    specs = toolbox.specs if tools else []
    messages = [{"role":"system", "content": BASE_SYSTEM + (TOOL_SYSTEM if tools else "")}]
    messages.append({"role":"user", "content":question})
    trace = []
    seen = {}
    executed = 0
    for step in range(1, (max_rounds if tools else 1) + 1):
        raw, usage = model.reply(messages, specs)
        record = {"round": step, "model_output": raw, "usage": usage, "calls":[]}
        trace.append(record)
        try:
            prose, calls = parse_response(raw)
        except InvalidCall as exc:
            record["error"] = str(exc)
            return finish(question, trace, "invalid_call", "模型返回的工具调用格式不完整。")
        if not calls:
            return finish(question, trace, "answered" if prose else "empty_answer", prose)
        if not tools:
            return finish(question, trace, "tools_disabled", prose)
        if executed + len(calls) > max_calls:
            return finish(question, trace, "call_limit", "工具调用次数已到上限。")
        messages.append({"role":"assistant", "content":prose,
                         "tool_calls":[{"type":"function","function":call} for call in calls]})
        for ordinal, call in enumerate(calls, 1):
            key = json.dumps(call, sort_keys=True, ensure_ascii=False)
            call_id = f"{step}.{ordinal}"
            repeated = key in seen
            if repeated:
                previous_id, previous = seen[key]
                result = {**previous, "repeat_of": previous_id}
            else:
                result = toolbox.call(call["name"], call["arguments"])
                seen[key] = (call_id, result)
            executed += 1
            record["calls"].append({"id":call_id, **call, "result":result, "repeated":repeated})
            messages.append({"role":"tool", "name":call["name"],
                             "content":json.dumps(result, ensure_ascii=False)})
    return finish(question, trace, "round_limit", "模型在轮次上限内没有生成最终答案。")


def finish(question, trace, status, answer):
    return {"question":question, "status":status, "answer":answer, "trace":trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--model-dir", type=Path, help="Optional local snapshot of the same Qwen model")
    parser.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter")
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print the complete trace")
    args = parser.parse_args()
    model = Qwen(args.model_dir, args.device, args.adapter)
    result = run_agent(model, args.question, Toolbox(), tools=not args.no_tools)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["answer"])


if __name__ == "__main__":
    main()
