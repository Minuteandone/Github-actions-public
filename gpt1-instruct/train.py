"""Full-parameter instruction tuning of the original 2018 OpenAI GPT."""
import argparse, json, math, os, random, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed, get_linear_schedule_with_warmup
from huggingface_hub import hf_hub_download

BASE = "openai-community/openai-gpt"
DATA = "databricks/databricks-dolly-15k"
PROBES = [
    "What is the capital of France?",
    "Name three animals that live in water.",
    "Write a short greeting for a robot.",
    "What is 7 plus 5?",
    "Classify this as a fruit or vegetable: banana.",
    "Explain why plants need sunlight in one sentence.",
    "Write a sentence containing the word frog.",
    "Give me two ideas for a musical island.",
    "Repeat the word purple three times.",
    "Context: Mina has a red hat. What color is Mina's hat?",
]
def prompt(instruction, context=""):
    return "Instruction: " + instruction.strip() + (" Context: " + context.strip() if context.strip() else "") + " Response:"

def encode_row(row, tokenizer, length):
    p = tokenizer.encode(prompt(row["instruction"], row.get("context") or ""), add_special_tokens=False)
    a = tokenizer.encode(" " + row["response"].strip(), add_special_tokens=False)
    if not p or not a or len(p)+len(a)+1 > length:
        return None
    ids = p + a + [tokenizer.eos_token_id]
    return {"input_ids": ids, "labels": [-100]*len(p)+a+[tokenizer.eos_token_id]}
def collate(rows, pad):
    n = max(len(r["input_ids"]) for r in rows)
    return {k:torch.tensor(v, dtype=torch.long) for k,v in {
        "input_ids":[r["input_ids"]+[pad]*(n-len(r["input_ids"])) for r in rows],
        "attention_mask":[[1]*len(r["input_ids"])+[0]*(n-len(r["input_ids"])) for r in rows],
        "labels":[r["labels"]+[-100]*(n-len(r["labels"])) for r in rows]}.items()}
@torch.no_grad()
def evaluate(model, tokenizer, rows, device):
    model.eval()
    total, tokens, correct = 0., 0, 0
    for b in DataLoader(rows, batch_size=4, collate_fn=lambda r:collate(r,tokenizer.pad_token_id)):
        b = {k:v.to(device) for k,v in b.items()}
        o = model(**b)
        labels = b["labels"][:,1:]
        mask = labels.ne(-100)
        count = mask.sum().item()
        total += o.loss.item()*count
        tokens += count
        correct += ((o.logits[:,:-1].argmax(-1)==labels)&mask).sum().item()
    return {"loss":total/tokens,"perplexity":math.exp(min(total/tokens,30)), "token_accuracy":correct/tokens,"response_tokens":tokens}
@torch.no_grad()
def generate(model, tokenizer, device):
    model.eval()
    outputs = []
    for q in PROBES:
        ids = tokenizer(prompt(q), return_tensors="pt", add_special_tokens=False).to(device)
        y = model.generate(**ids, max_new_tokens=48, do_sample=False, eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
        outputs.append({"instruction":q,"response":tokenizer.decode(y[0,ids["input_ids"].shape[1]:],skip_special_tokens=True)})
    return outputs
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--accum",type=int,default=2)
    p.add_argument("--length",type=int,default=160)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",default="gpt1-output")
    p.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 2))
    a=p.parse_args()
    if not 1 <= a.length <= 512 or min(a.steps,a.batch,a.accum,a.threads)<1:
        p.error("positive sizes required; context must be <=512")
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    set_seed(a.seed); torch.set_num_threads(a.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok=AutoTokenizer.from_pretrained(BASE)
    tok.add_special_tokens({"pad_token":"<|pad|>","eos_token":"<|endresponse|>"})
    model=AutoModelForCausalLM.from_pretrained(BASE,use_safetensors=True)
    model.resize_token_embeddings(len(tok))
    model.config.pad_token_id=tok.pad_token_id
    model.config.eos_token_id=tok.eos_token_id
    model.generation_config.pad_token_id=tok.pad_token_id
    model.generation_config.eos_token_id=tok.eos_token_id
    model.to(device)
    path=hf_hub_download(DATA,"databricks-dolly-15k.jsonl",repo_type="dataset")
    raw=[json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(a.seed).shuffle(raw)
    # Keep exact instruction duplicates out of the validation split.
    unique=[]; seen=set()
    for row in raw:
        key=row["instruction"].strip().casefold()
        if key in seen: continue
        seen.add(key)
        ex=encode_row(row,tok,a.length)
        if ex: unique.append(ex)
    if len(unique)<256: raise RuntimeError("Not enough usable training examples")
    val,train=unique[:96],unique[96:]
    print("DATA",len(train),len(val),"DEVICE",device,"PARAMS",sum(x.numel() for x in model.parameters()),flush=True)
    report={"base":BASE,"dataset":DATA,"dataset_file":str(path),"model_revision":getattr(model.config,"_commit_hash",None),"args":vars(a),"train_examples":len(train),"validation_examples":len(val),"device":str(device),"baseline":evaluate(model,tok,val,device),"baseline_generations":generate(model,tok,device),"history":[]}
    def save_report():
        (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    save_report()
    print("BASELINE",json.dumps(report["baseline"]),flush=True)
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,collate_fn=lambda r:collate(r,tok.pad_token_id),generator=torch.Generator().manual_seed(a.seed))
    it=iter(loader)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01)
    sch=get_linear_schedule_with_warmup(opt,max(1,a.steps//20),a.steps)
    start=time.monotonic()
    model.train()
    for step in range(1,a.steps+1):
        opt.zero_grad(set_to_none=True)
        loss=0.
        for _ in range(a.accum):
            try: b=next(it)
            except StopIteration:
                it=iter(loader); b=next(it)
            b={k:v.to(device) for k,v in b.items()}
            l=model(**b).loss
            if not torch.isfinite(l): raise RuntimeError("Nonfinite loss")
            (l/a.accum).backward()
            loss+=l.item()/a.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step(); sch.step()
        if step==1 or step%10==0:
            print("STEP",step,"LOSS",round(loss,4),"SECONDS",round(time.monotonic()-start,1),flush=True)
        if step%100==0 or step==a.steps:
            metrics=evaluate(model,tok,val,device)
            report["history"].append({"step":step,**metrics})
            save_report()
            print("EVAL",step,json.dumps(metrics),flush=True)
            model.train()
    report["final"]=evaluate(model,tok,val,device)
    report["final_generations"]=generate(model,tok,device)
    save_report()
    model.save_pretrained(out/"model",safe_serialization=True)
    tok.save_pretrained(out/"model")
    (out/"model"/"README.md").write_text("# GPT-1-Instruct (experimental)\n\nFull-parameter SFT of openai-community/openai-gpt using Databricks Dolly 15k (CC BY-SA 3.0). Use Instruction: ... Response: as the prompt format. Not a reliable assistant; research checkpoint only.\n",encoding="utf-8")
    print("FINAL",json.dumps(report["final"]),flush=True)
if __name__=="__main__":
    main()
