"""Optional local model. Import the ML runtime only after a skill has matched."""
import json
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


class Reviewer:
    def __init__(self, directory=None, prompt_style="examples"):
        self.prompt_style = prompt_style
        self.directory = directory
        self.model = None

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        source = str(self.directory or MODEL)
        kwargs = {} if self.directory else {"revision":REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
            attn_implementation="sdpa", **kwargs).to(self.device).eval()

    def review(self, question, index, body, reference, report):
        import torch
        if self.model is None:
            self.load()
        # Exclude paths, file contents and the checker's own verdict from the prompt.
        facts = {"errors":report["counts"]["errors"], "reviews":report["counts"]["reviews"],
                 "issues":[f["code"] for f in report["findings"][:15]]}
        system = "你是课程作业复核助手。请按照加载的技能，复核工具返回的结构化检查结果。"
        decision = ("只输出一个英文单词。errors 大于 0 输出 fix；"
                    "errors 为 0 且 reviews 大于 0 输出 review；两者都为 0 输出 pass。")
        context = "\n".join([system, index, body, reference])
        messages = [{"role":"system","content":context},
                    {"role":"user","content":question+"\n检查证据 "+json.dumps(facts,ensure_ascii=False)+"\n"+decision}]
        if self.prompt_style == "examples":
            messages = [{"role":"system","content":context + "\n" + decision}]
            for errors, reviews, label in ((0, 0, "pass"), (0, 4, "review"), (2, 1, "fix"),
                                           (0, 3, "review"), (3, 0, "fix"), (0, 0, "pass")):
                messages.extend([{"role":"user","content":f"errors={errors}, reviews={reviews}"},
                                 {"role":"assistant","content":label}])
            messages.append({"role":"user",
                             "content":f"errors={facts['errors']}, reviews={facts['reviews']}"})
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                         temperature=None, top_p=None, top_k=None,
                                         pad_token_id=self.tokenizer.pad_token_id)
        reply = self.tokenizer.decode(output[0,inputs.input_ids.size(1):],skip_special_tokens=True).strip()
        counts = {name:len(self.tokenizer.encode(text, add_special_tokens=False)) for name,text in
                  (("index",index),("body",body),("reference",reference))}
        return {"stage":"model","prompt_style":self.prompt_style,"model":MODEL,"revision":REVISION,"device":str(self.device),
                "section_tokens":counts,"prompt_tokens":inputs.input_ids.size(1),
                "reply":reply,"agrees":reply.lower().strip(" .。") == report["status"],
                "seconds":round(time.perf_counter()-start,3)}
