import os
import threading
import time

import torch
import torch.nn as nn
import transformers
from transformers import BertConfig, BertModel, BertTokenizer

try:
    from .base import ToolResult
except ImportError:  # 允许 `python tools/test_compare.py` 直接运行
    from base import ToolResult



class CrossEncoder(nn.Module):
    """
    交互型文本匹配：Cross-Encoder

    结构：
      BertModel([CLS] s1 [SEP] s2 [SEP]) → CLS 向量 → Dropout → Linear(H, 2) → logits

    对比 BiEncoder：
      优点：两句在每一层都交互，表达能力更强，精度更高
      缺点：无法预计算向量，每对句子都要完整过 BERT，不适合大规模检索
      典型用途：Reranker（对召回的 Top-K 候选精排），即 rag_annual_report 中的做法

    参数：
      bert_path         : 预训练权重路径
      dropout           : 分类头 Dropout 比例
      num_hidden_layers : 同 BiEncoder，限层数加速
    """

    def __init__(self, bert_path, dropout=0.1, num_hidden_layers=None):
        super().__init__()

        config = BertConfig.from_pretrained(bert_path)
        if num_hidden_layers is not None:
            config.num_hidden_layers = num_hidden_layers

        _prev = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        self.bert = BertModel.from_pretrained(bert_path, config=config)
        transformers.logging.set_verbosity(_prev)

        hidden_size  = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids):
        """返回 logits [B, 2]，未经 softmax（CrossEntropyLoss 内部处理）"""
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        cls_vec = out.last_hidden_state[:, 0, :]  # [B, H]
        cls_vec = self.dropout(cls_vec)
        return self.classifier(cls_vec)            # [B, 2]


DEFAULT_MAX_LENGTH = 128

# key = (bert_path, ckpt_path)，同一个工具会被 agent 反复调用，权重只加载一次
_MODEL_CACHE: dict[tuple[str, str], tuple["CrossEncoder", BertTokenizer, torch.device, int]] = {}
# agent 并发执行同轮多个 tool_call 时，首个调用只加载一次权重
_LOAD_LOCK = threading.Lock()


def _pick_device() -> torch.device:
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


def _load_model(bert_path: str, ckpt_path: str):
    """加载并缓存 (model, tokenizer, device, max_length)。"""
    key = (os.path.abspath(bert_path), os.path.abspath(ckpt_path))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    with _LOAD_LOCK:
        if key in _MODEL_CACHE:  # 双检：并发首调时等锁的线程直接用已加载的权重
            return _MODEL_CACHE[key]

        device = _pick_device()
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        saved = ckpt.get("args", {})

        # 层数从 checkpoint 的 args 读，和评估脚本一致，避免结构不一致导致 load_state_dict 报错
        model = CrossEncoder(
            bert_path,
            num_hidden_layers=saved.get("num_hidden_layers"),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        tokenizer = BertTokenizer.from_pretrained(bert_path)
        max_length = saved.get("max_length", DEFAULT_MAX_LENGTH)

        _MODEL_CACHE[key] = (model, tokenizer, device, max_length)
        return _MODEL_CACHE[key]


TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "compare_texts",
        "description": (
            "比较两段文本的语义相似度。"
            "返回相似概率 probability（0~1，越大越相似）和布尔判定 similar（是否达到相似阈值）。"
            "用于判断两个句子是否表达相同或相近的意思，而不是比较字面上的字词重合。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text1": {"type": "string", "description": "第一段文本"},
                "text2": {"type": "string", "description": "第二段文本"},
            },
            "required": ["text1", "text2"],
            "additionalProperties": False,
        },
    },
}


def compare_text(bert_path: str, ckpt: str, text1: str, text2: str,
                 threshold: float = 0.8) -> ToolResult:
    """判断两段文本语义是否相似，返回正类（相似）概率。

    result 字段：{"probability": 0~1, "threshold": 判定阈值, "similar": bool}。
    threshold 默认 0.8，可用 week08/common/threshold.py 在验证集上搜出的值覆盖。
    """
    start = time.perf_counter()
    try:
        model, tokenizer, device, max_length = _load_model(bert_path, ckpt)

        # 与训练/评估一致：tokenizer 自动拼成 [CLS] s1 [SEP] s2 [SEP]
        enc = tokenizer(
            text1,
            text2,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            logits = model(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
            prob = torch.softmax(logits.float(), dim=-1)[0, 1].item()

        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolResult.success(
            "compare_texts",
            {
                "probability": round(prob, 6),
                "threshold": threshold,
                "similar": prob >= threshold,
            },
            elapsed_ms=elapsed,
        )
    except Exception as e:
        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolResult.failure("compare_texts", f"{type(e).__name__}: {e}", elapsed_ms=elapsed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="单次句对相似度测试")
    parser.add_argument("--bert_path", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("text1")
    parser.add_argument("text2")
    args = parser.parse_args()

    print(compare_text(args.bert_path, args.ckpt, args.text1, args.text2,
                       threshold=args.threshold))