"""Teach Qwen the tool-call protocol using generated arithmetic and miniature catalog dialogues."""
import argparse
import json
import random
import time
from decimal import Decimal
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F

from agent import BASE_SYSTEM, MODEL, REVISION, TOOL_SYSTEM, Qwen
from toolbox import ROOT, Toolbox, calculate, failure

PRODUCTS = ("铅笔","胶带","彩纸","磁扣","书签","纸盒","绘图纸","图钉","红墨水","压花纸")


def request(name, **args):
    return {"role":"assistant","content":"",
            "tool_calls":[{"type":"function","function":{"name":name,"arguments":args}}]}


def response(name, result):
    return {"role":"tool","name":name,"content":json.dumps(result,ensure_ascii=False)}


def answer(text):
    return {"role":"assistant","content":text}


def price_response(item, price):
    return response("lookup_price", {"ok":True,"item":item,"price":str(price),"unit":"件","currency":"CNY",
        "source":"自编训练目录",
        "next_step":"若问题要求合计或找零，将本单价与题目数量代入 calculator。若只问单价，直接回答。"})


def calc(expression):
    return [request("calculator", expression=expression), response("calculator",calculate(expression))]


def synthesize(count, seed=42):
    rng=random.Random(seed)
    for i in range(count):
        item,other=rng.sample(PRODUCTS,2)
        p,q=Decimal(rng.randint(45,920))/100,Decimal(rng.randint(55,825))/100
        a,b,c=[rng.randint(2,19) for _ in range(3)]
        category=i%9
        tools=category!=8
        if category==0:
            expr = rng.choice([f"{a}*{b}+{c}", f"({a}+{b})*{c}", f"({p}+{q})*{a}", f"{p}*{b}-{q}"])
            question=f"请计算 {expr}。"
            steps=calc(expr)+[answer(calculate(expr)["value"])]
        elif category==1:
            question=f"请查一下目录里{item}的单价。"
            steps=[request("lookup_price",item=item), price_response(item,p),answer(f"{p}元/件。")]
        elif category==2:
            question=rng.choice([f"按演示目录，买 {a} 件{item}共要多少钱？",
                                 f"在目录里查{item}，买{a}件要多少元？"])
            steps=[request("lookup_price",item=item),price_response(item,p),
                   *calc(f"{p}*{a}"),answer(f"{p*a:.2f}元。")]
        elif category==3:
            question=f"按目录计算 {a} 件{item}和 {b} 件{other}的合计金额。"
            batch=request("lookup_price",item=item)
            batch["tool_calls"].extend(request("lookup_price",item=other)["tool_calls"])
            steps=[batch,price_response(item,p),price_response(other,q),
                   *calc(f"{p}*{a}+{q}*{b}"),answer(f"{p*a+q*b:.2f}元。")]
        elif category==4:
            budget=200
            question=f"有{budget}元，按目录买 {a} 件{item}后剩余多少元？"
            steps=[request("lookup_price",item=item),price_response(item,p),
                   *calc(f"{budget}-{p}*{a}"),answer(f"{budget-p*a:.2f}元。")]
        elif category==5:
            missing=rng.choice(["马克杯","风筝","水壶","手套"])
            question=f"演示目录里{missing}多少钱？"
            steps=[request("lookup_price",item=missing),response("lookup_price",failure(
                "empty",f"演示目录没有商品「{missing}」的单价。","说明未收录，询问商品名称或单价。")),
                answer(f"目录未收录{missing}，无法确定单价。")]
        elif category==6:
            question=f"计算 {a} 除以 0。"
            steps=calc(f"{a}/0")+[answer("除数为零，结果未定义。")]
        elif category==7:
            question=f"我想买{item}，数量还没确定。请给出总价。"
            steps=[answer(f"请告诉我需要购买多少件{item}。")]
        else:
            question=f"如果每件{item}卖{p}元，文具清单里单价和总价有什么区别？"
            steps=[answer("单价是每件商品的价格，总价是单价乘以购买数量。")]
        yield tools, question, steps


def dataset(tokenizer, count):
    specs = Toolbox().specs
    pairs=[]
    for tools,question,steps in synthesize(count):
        messages=[{"role":"system","content":BASE_SYSTEM+(TOOL_SYSTEM if tools else "")},
                  {"role":"user","content":question}]
        available=specs if tools else None
        for message in steps:
            if message["role"]!="assistant":
                messages.append(message)
                continue
            prefix=tokenizer.apply_chat_template(messages,tools=available,add_generation_prompt=True)
            messages.append(message)
            full=tokenizer.apply_chat_template(messages,tools=available)
            if full[:len(prefix)] != prefix:
                raise ValueError("Assistant turn is not a continuation of the rendered prompt")
            pairs.append((full, [-100]*len(prefix)+full[len(prefix):]))
    return pairs


def collate(pairs, pad, device):
    length=max(len(ids) for ids,_ in pairs)
    x,m,y=[],[],[]
    for ids, labels in pairs:
        remainder=length-len(ids)
        x.append(ids+[pad]*remainder)
        m.append([1]*len(ids)+[0]*remainder)
        y.append(labels+[-100]*remainder)
    return (torch.tensor(a,dtype=torch.long,device=device) for a in (x,m,y))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--output",type=Path,default=ROOT/"runs"/"lora")
    p.add_argument("--examples",type=int,default=135)
    p.add_argument("--epochs",type=int,default=4)
    args=p.parse_args()
    torch.manual_seed(42)
    base=Qwen(args.model_dir,args.device)
    base.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    torch.set_float32_matmul_precision("high")
    model=get_peft_model(base.model,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.00035,weight_decay=.01)
    pairs=dataset(base.tokenizer,args.examples)
    rng=random.Random(42)
    started=time.perf_counter()
    history=[]
    args.output.mkdir(parents=True,exist_ok=True)
    batch=2
    accumulate=2
    mixed=base.device.type=="cuda" and base.model.dtype==torch.bfloat16
    print(f"{len(pairs)} assistant turns; maximum {max(len(x) for x,_ in pairs)} input tokens",flush=True)
    for epoch in range(1,args.epochs+1):
        rng.shuffle(pairs)
        model.train()
        loss_sum=count=0
        for start in range(0,len(pairs),batch*accumulate):
            group=pairs[start:start+batch*accumulate]
            target_count=sum(sum(token!=-100 for token in labels[1:]) for _,labels in group)
            opt.zero_grad(set_to_none=True)
            for offset in range(0,len(group),batch):
                x, m, y = collate(group[offset:offset+batch],base.tokenizer.pad_token_id,base.device)
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=mixed):
                    hidden=model.get_base_model().model(input_ids=x,attention_mask=m,use_cache=False).last_hidden_state
                    valid=y[:,1:]!=-100
                    logits=model.get_base_model().lm_head(hidden[:,:-1][valid])
                    gold=y[:,1:][valid]
                    summed=F.cross_entropy(logits.float(),gold,reduction="sum")
                (summed/target_count).backward()
                loss_sum+=summed.item()
                count+=gold.numel()
            torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            opt.step()
            if start % (batch*accumulate*20)==0:
                print(f"epoch {epoch} trained {start+len(group)}/{len(pairs)} turns, mean NLL {loss_sum/count:.4f}",flush=True)
        record={"epoch":epoch,"assistant_nll":loss_sum/count,"seconds":time.perf_counter()-started}
        history.append(record); print(record,flush=True)
    model.save_pretrained(args.output)
    config=args.output/"adapter_config.json"
    obj=json.loads(config.read_text(encoding="utf-8"))
    obj.update(base_model_name_or_path=MODEL,revision=REVISION)
    config.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    (args.output/"training.json").write_text(json.dumps({"dialogues":args.examples,"assistant_turns":len(pairs),
        "epochs":args.epochs,"trainable_parameters":sum(p.numel() for p in params),"learning_rate":.00035,
        "micro_batch":batch,"accumulate":accumulate,"seed":42,"source":"generated separate demo products and prices","history":history},
        ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
