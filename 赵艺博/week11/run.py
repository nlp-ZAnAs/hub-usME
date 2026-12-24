"""第十一周：通过课包 registry、ContextManager 与 ReAct 加载个人技能。"""
import argparse, asyncio, json, os, re, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent
DATA = Path(os.getenv("AGENT_DATA", r"D:\BaiduNetdiskDownload\Agent开发学习资料"))
COURSE = Path(os.getenv("WEEK11_CODE", "missing"))
if not COURSE.is_dir():
    COURSE = next(DATA.glob("第十一周*/**/code/harness/react.py"), None)
    if not COURSE:
        raise SystemExit("请将 WEEK11_CODE 指向课包中包含 harness 的 code 目录")
    COURSE = COURSE.parents[1]
sys.path.insert(0, str(COURSE.resolve()))
from skills import registry
from harness import react

BOOK = Path(os.getenv("REVIEW_BOOK", str(DATA/"课程复习/录播精讲/分级讲义.html")))
MODEL = Path(os.getenv("QWEN_PATH", str(DATA/"pretrain_models/Qwen3-0.6B")))
SKILL = "lecture-review"

def chapters(path):
    soup = BeautifulSoup(path.read_text(encoding="utf8"), "html.parser")
    return {int(s["id"][1:]):s for s in soup.select("section[id]") if re.fullmatch(r"c\d+",s["id"])}

def select(question, sections):
    explicit = re.findall(r"第?\s*(\d+)\s*章", question)
    if explicit:
        return list(dict.fromkeys(map(int,explicit)))
    terms = re.findall(r"[a-zA-Z][\w-]*", question, re.ASCII)
    chinese = re.sub(r"帮我|请|生成|制作|一张|复习一下|复习卡|复习讲义|面试复习|章节自测|复习|关于|的|做|我想|我要","",question)
    terms += re.findall(r"[\u4e00-\u9fff]{2,}", chinese)
    scores = {}
    for i, s in sections.items():
        title = s.h2.get_text().lower()
        sub = " ".join(h.get_text() for h in s.select("h3")).lower()
        score = sum(3 if t.lower() in title else 1 if t.lower() in sub else 0 for t in terms)
        if score:
            scores[i]=score
    return [i for i in scores if scores[i]==max(scores.values())]

class Reader:
    name = "local-lecture"
    def __init__(self, sections):
        self.sections = sections

    def openai_tools(self):
        params = dict(type="object",properties={"chapter":{"type":"integer"}},required=["chapter"],additionalProperties=False)
        return [dict(type="function",function=dict(name="read_chapter",description="只读指定章的讲义和自测题",parameters=params))]

    async def call(self, name, args):
        start = time.perf_counter()
        if name!="read_chapter" or set(args)!={"chapter"} or type(args["chapter"]) is not int:
            return dict(ok=False,content="无效工具或参数",error_type="invalid")
        s = self.sections.get(args["chapter"])
        if not s:
            return dict(ok=False,content="未找到此章，请检查章号。",error_type="missing")
        points = []
        for a in s.select("article"):
            h=a.h3
            points.append([h.span.get_text(),h.get_text().removeprefix(h.span.get_text()).strip(),
                           [x.get_text(strip=True) for x in a.find_all("p",recursive=False)]])
        qa = [[x.summary.get_text().removeprefix("面试 · "),x.p.get_text()] for x in s.select("details.interview") if x.p]
        if not points or not qa:
            return dict(ok=False,content="缺少知识点或面试题，无法生成。",error_type="empty")
        content=dict(title=s.h2.get_text(),chapter=args["chapter"],points=points,qa=qa)
        return dict(ok=True,content=json.dumps(content,ensure_ascii=False),latency_ms=int((time.perf_counter()-start)*1000))

def qwen_pick(question, choices):
    """本地模型只在候选题中选一题，输出用编号约束。"""
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.float32).eval()
    text="学习需求："+question+"。从以下题目选择最相关的一题，只输出题号。\n"
    text+="\n".join(f"{i+1}. {x[0]}" for i,x in enumerate(choices))
    prompt=tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,enable_thinking=False,add_generation_prompt=True)
    tokens=tok(prompt,return_tensors="pt",add_special_tokens=False)
    ids=[tok.encode(str(i+1),add_special_tokens=False)[0] for i in range(len(choices))]
    with torch.inference_mode():
        logits=model(**tokens).logits[0,-1,ids]
    return int(logits.argmax()),[round(v,3) for v in logits.tolist()]

class Controller:
    """固定流程交给代码，主问题选择可接本地 Qwen。"""
    def __init__(self, chapter, use_model):
        self.chapter,self.use_model=chapter,use_model
        self.selection={}
    def chat(self,messages,tools=None,**kw):
        cfg=json.loads(re.search(r"```json\s*(.*?)```",messages[0]["content"],re.S)[1])
        usage={}
        if messages[-1]["role"]=="user":
            fn=NS(name=cfg["tool"],arguments=json.dumps({"chapter":self.chapter}))
            return NS(content="",tool_calls=[NS(id="read-1",type="function",function=fn)]),usage
        if messages[-1]["role"]!="tool":
            raise RuntimeError("没有收到工具观察")
        raw=messages[-1]["content"]
        if not raw.startswith("{"):
            return NS(content=raw,tool_calls=[]),usage
        data=json.loads(raw)
        qa=data["qa"]
        idx=0
        if self.use_model and len(qa)>1:
            user=next(m["content"] for m in messages if m["role"]=="user")
            idx,values=qwen_pick(user,qa)
            self.selection={"model":"Qwen3-0.6B","candidate_logits":values,"choice":idx+1}
        else:
            self.selection={"model":None,"choice":1}
        ordered=qa[idx:]+qa[:idx]
        headings=cfg["headings"]
        parts=[f"# 第{self.chapter}章 · {data['title']}", "## "+headings[0]]
        parts += [f"{i}. {q}" for i,(q,_) in enumerate(ordered,1)]
        parts.append("## "+headings[1])
        for level,title,paras in sorted(data["points"],key=lambda x:cfg["priority"].index(x[0]))[:cfg["limit"]]:
            parts.extend([f"### {title}（{level}）",paras[0]])
        parts.append("## "+headings[2])
        parts += [f"**{i}. {q}**\n\n{a}" for i,(q,a) in enumerate(ordered,1)]
        parts.extend(["## "+headings[3],f"《Agent 开发分级讲义》第{self.chapter}章 · {data['title']}（锚点 #c{self.chapter}）"])
        return NS(content="\n\n".join(parts),tool_calls=[]),usage

async def run(question, book=BOOK, use_model=False):
    with patch.object(registry,"SKILLS_DIR",BASE/"skills"):
        index=registry.index_block()
        hits=registry.match(question)
        result=dict(question=question,index=index,hits=hits)
        if SKILL not in hits:
            return dict(result,status="no_match",answer="未触发复习技能。")
        body=registry.load(SKILL)
    sections=chapters(book)
    ids=select(question,sections)
    if len(ids)!=1:
        return dict(result,status="clarify",answer="请指定一个章号。"+("候选章节为 "+", ".join(map(str,ids)) if ids else ""),candidates=ids)
    ctrl=Controller(ids[0],use_model)
    with patch.object(react.llm_client,"chat",ctrl.chat):
        traj=await react.run_agent(question,Reader(sections),max_steps=2,system_prompt=body,skills_index=index)
    return dict(result,status="ok" if traj.step_count==1 and not traj.error_count else "error",
                chapter=ids[0],selection=ctrl.selection,trajectory=traj.to_dict(),answer=traj.final_answer)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("question",nargs="?",default="生成第19章面试复习卡，重点是检索到正确文档后仍然答错")
    parser.add_argument("--qwen",action="store_true")
    parser.add_argument("--book",type=Path,default=BOOK)
    args=parser.parse_args()
    result=asyncio.run(run(args.question,args.book,args.qwen))
    out=BASE/"outputs"
    out.mkdir(exist_ok=True)
    tag=str(result.get("chapter",result["status"]))+("_qwen" if args.qwen else "_rules")
    (out/(tag+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    (out/(tag+".md")).write_text(result["answer"],encoding="utf8")
    print(result["status"],result.get("selection"),out/(tag+".md"))
    print(result["answer"][:220])
