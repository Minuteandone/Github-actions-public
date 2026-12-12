"""Resume GPT-1 v0.1; exact response-only projection, length buckets, decoding ablation."""
import argparse, json, math, os, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed, get_linear_schedule_with_warmup
from huggingface_hub import hf_hub_download
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gpt1-instruct"))
from train import DATA, PROBES, prompt, encode_row, collate

EXTRA = [
    "What is the opposite of hot?",
    "What planet do humans live on?",
    "Context: Ada owns two cats. How many cats does Ada own?",
    "Write a polite thank you in one sentence.",
    "List two colors.",
    "What is 2 plus 2?",
]
MODES = [
    ("greedy",42,dict(do_sample=False)),
    ("greedy_penalty",42,dict(do_sample=False,repetition_penalty=1.2)),
    ("sample_07",42,dict(do_sample=True,temperature=.7,top_p=.9,top_k=50,repetition_penalty=1.15)),
    ("sample_07",43,dict(do_sample=True,temperature=.7,top_p=.9,top_k=50,repetition_penalty=1.15)),
    ("sample_095",42,dict(do_sample=True,temperature=.95,top_p=.95,top_k=50,repetition_penalty=1.15)),
    ("sample_095",43,dict(do_sample=True,temperature=.95,top_p=.95,top_k=50,repetition_penalty=1.15)),
]
def sparse(model,b):
    # The LM head is a position-wise linear projection. Only shifted response
    # positions contribute to the original masked cross entropy.
    h=model.transformer(input_ids=b["input_ids"],attention_mask=b["attention_mask"],return_dict=True).last_hidden_state
    labels=b["labels"][:,1:]
    mask=labels.ne(-100)
    logits=model.lm_head(h[:,:-1,:][mask])
    targets=labels[mask]
    return F.cross_entropy(logits,targets),logits,targets

@torch.no_grad()
def evaluate(model,tok,rows):
    model.eval()
    total=tokens=correct=0
    ordered=sorted(rows,key=lambda x:len(x["input_ids"]))
    for i in range(0,len(ordered),4):
        b=collate(ordered[i:i+4],tok.pad_token_id)
        loss,logits,targets=sparse(model,b)
        n=targets.numel()
        total+=loss.item()*n
        tokens+=n
        correct+=(logits.argmax(-1)==targets).sum().item()
    return dict(loss=total/tokens,perplexity=math.exp(total/tokens),token_accuracy=correct/tokens,response_tokens=tokens)

@torch.no_grad()
def parity(model,tok,rows):
    model.eval()
    b=collate(rows[:4],tok.pad_token_id)
    ref=model(**b)
    loss,logits,targets=sparse(model,b)
    mask=b["labels"][:,1:].ne(-100)
    diff=(ref.logits[:,:-1,:][mask]-logits).abs().max().item()
    delta=abs(ref.loss.item()-loss.item())
    print("PARITY",json.dumps(dict(max_logit_error=diff,loss_error=delta)),flush=True)
    if diff>0.001 or delta>0.0001:
        raise RuntimeError("Optimized projection differs from standard LM head")
    return dict(max_logit_error=diff,loss_error=delta)

@torch.no_grad()
def decode(model,tok,stage):
    model.eval()
    result=[]
    for q in PROBES+EXTRA:
        ids=tok(prompt(q),return_tensors="pt",add_special_tokens=False)
        for name,seed,opts in MODES:
            set_seed(seed)
            y=model.generate(**ids,max_new_tokens=48,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,**opts)
            new=y[0,ids["input_ids"].shape[1]:].tolist()
            row=dict(stage=stage,instruction=q,mode=name,seed=seed,response=tok.decode(new,skip_special_tokens=True),tokens=len(new),ended_with_eos=bool(new and new[-1]==tok.eos_token_id))
            result.append(row)
            print("GEN",json.dumps(row,ensure_ascii=True),flush=True)
    return result

def batches(rows,seed,batch):
    # Randomize windows, group similarly sized examples to reduce padding,
    # then shuffle the resulting batches to avoid a length curriculum.
    rng=random.Random(seed)
    while True:
        order=list(rows)
        rng.shuffle(order)
        groups=[]
        for i in range(0,len(order),64):
            window=sorted(order[i:i+64],key=lambda x:len(x["input_ids"]))
            groups.extend(window[j:j+batch] for j in range(0,len(window)-batch+1,batch))
        rng.shuffle(groups)
        yield from groups

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",default="v01/model")
    p.add_argument("--steps",type=int,default=1600)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 2))
    p.add_argument("--output",default="gpt1-v2-output")
    a=p.parse_args()
    if min(a.steps,a.batch,a.threads)<1: p.error("positive sizes required")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    set_seed(43)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.checkpoint)
    model=AutoModelForCausalLM.from_pretrained(a.checkpoint,use_safetensors=True)
    path=hf_hub_download(DATA,"databricks-dolly-15k.jsonl",repo_type="dataset")
    raw=[json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(42).shuffle(raw)
    unique=[];seen=set()
    for row in raw:
        key=row["instruction"].strip().casefold()
        if key in seen: continue
        seen.add(key)
        ex=encode_row(row,tok,160)
        if ex: unique.append(ex)
    val,train=unique[:96],unique[96:]
    if len(train)!=9483 or sum(sum(x!=-100 for x in r["labels"][1:]) for r in val)!=4458:
        raise RuntimeError("Dataset/tokenizer differs from v0.1")
    report=dict(args=vars(a),base_checkpoint="v0.1",previous_steps=400,history=[],dataset_revision=Path(path).parent.name,train_examples=len(train),validation_examples=len(val))
    def save():
        (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    def checkpoint():
        model.save_pretrained(out/"model",safe_serialization=True)
        tok.save_pretrained(out/"model")
        (out/"model"/"README.md").write_text("# GPT-1-Instruct v0.2 (experimental)\n\nContinued full-parameter SFT of original OpenAI GPT on Databricks Dolly 15k (CC BY-SA 3.0). Use Instruction: ... Response: as prompt format. Research checkpoint, not reliable.\n")
    report["parity"]=parity(model,tok,val)
    report["baseline"]=evaluate(model,tok,val)
    print("BASELINE",json.dumps(report["baseline"]),flush=True)
    save()
    report["v01_decoding"]=decode(model,tok,"v0.1")
    save()
    # Decode resets torch RNG repeatedly; explicitly set training seed.
    set_seed(43)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01)
    sch=get_linear_schedule_with_warmup(opt,max(1,a.steps//20),a.steps)
    stream=batches(train,43,a.batch)
    best=report["baseline"]["loss"]; best_step=0
    checkpoint()
    train_seconds=0.; actual_tokens=0; padded_tokens=0
    model.train()
    for step in range(1,a.steps+1):
        start=time.monotonic()
        b=collate(next(stream),tok.pad_token_id)
        actual_tokens+=b["attention_mask"].sum().item()
        padded_tokens+=b["input_ids"].numel()
        opt.zero_grad(set_to_none=True)
        loss,_,_=sparse(model,b)
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();sch.step()
        train_seconds+=time.monotonic()-start
        if step==1 or step%10==0:
            print("STEP",step,"LOSS",round(loss.item(),4),"TRAIN_SECONDS",round(train_seconds,1),"EXAMPLES_PER_SECOND",round(step*a.batch/train_seconds,3),"PADDING_FRACTION",round(1-actual_tokens/padded_tokens,4),flush=True)
        if step%100==0 or step==a.steps:
            metrics=evaluate(model,tok,val)
            entry=dict(step=step,total_steps=400+step,train_seconds=train_seconds,examples_per_second=step*a.batch/train_seconds,actual_tokens=actual_tokens,padded_tokens=padded_tokens,**metrics)
            report["history"].append(entry)
            if metrics["loss"]<best:
                best=metrics["loss"];best_step=step
                checkpoint()
            report["best_step"]=best_step
            save()
            print("EVAL",json.dumps(entry),flush=True)
            model.train()
    report["last"]=report["history"][-1]
    del opt,sch,model
    model=AutoModelForCausalLM.from_pretrained(out/"model",use_safetensors=True)
    report["best"]=evaluate(model,tok,val)
    report["v02_decoding"]=decode(model,tok,"v0.2_best")
    save()
    print("FINAL",json.dumps(dict(best_step=best_step,metrics=report["best"],train_seconds=train_seconds)),flush=True)
if __name__=="__main__":
    main()
