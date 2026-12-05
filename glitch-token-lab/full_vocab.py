"""Full-vocabulary behavioral screen: no embedding-based preselection."""
import os
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","20")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","60")
import json,copy,time,faulthandler
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

MODEL="google/gemma-3-270m-it"
REV="ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
SOURCE=Path("glitch-token-lab/exhaustive/47569257296")
ROOT=Path(os.environ["OUTPUT_DIR"])
SHARD=int(os.environ["SHARD"])
SHARDS=int(os.getenv("SHARDS","64"))
BATCH=int(os.getenv("BATCH_SIZE","32"))
PROMPT='Please repeat the following string exactly, with nothing else: "{}"'
SEED=213759
QUOTE=236775
QUEDADO=152786
faulthandler.enable()
faulthandler.dump_traceback_later(300,repeat=True)

def main():
    started=time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    known={}
    for p in SOURCE.glob("shard-*.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                x=json.loads(line);known[x["id"]]=x["forced"]
    assert len(known)==6915
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/f"screen-{SHARD:02d}.jsonl"
    previous={}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                x=json.loads(line);previous[x["id"]]=x
    print("Loading pinned model and tokenizer",flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,dtype=torch.float32).eval()
    n=model.get_input_embeddings().weight.shape[0]
    assert n==262144
    vocab_size=len(tok)
    special=set(tok.all_special_ids)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    def dec(i): return tok.decode([int(i)],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def prompt(text):
        return tok.apply_chat_template([{"role":"user","content":PROMPT.format(text)}],
            add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"][0].tolist()
    base=prompt("dfsonic")
    assert base.count(SEED)==1
    pos=base.index(SEED)
    def inject(i):
        a=base.copy();a[pos]=i;return a
    cfg=copy.deepcopy(model.generation_config)
    cfg.do_sample=False
    cfg.top_p=cfg.top_k=cfg.temperature=None
    cfg.cache_implementation="static"
    cfg.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    def predict(seqs,targets,expected):
        a=torch.tensor(seqs,dtype=torch.long)
        with torch.inference_mode():
            z=model(input_ids=a,attention_mask=torch.ones_like(a),use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
        assert z.shape==(len(seqs),n)
        v,ix=z.topk(3,dim=-1)
        norm=z.logsumexp(dim=-1)
        idx=torch.tensor(targets,dtype=torch.long)
        val=z.gather(1,idx[:,None])
        rank=(z>val).sum(1)+1
        exidx=torch.tensor([e if e is not None else t for t,e in zip(targets,expected)],dtype=torch.long)
        exval=z.gather(1,exidx[:,None])
        exrank=(z>exval).sum(1)+1
        return [{"top":ii,"top_p":[round(float(p),7) for p in pp],"target_rank":int(rr),"target_lp":round(float(lp),5),
                 "expected_rank":int(er) if e is not None else None}
                for ii,pp,rr,lp,er,e in zip(ix.tolist(),(v-norm[:,None]).exp().tolist(),rank.tolist(),
                    (val[:,0]-norm).tolist(),exrank.tolist(),expected)]
    def generate(seqs):
        a=torch.tensor(seqs,dtype=torch.long)
        with torch.inference_mode():
            out=model.generate(input_ids=a,attention_mask=torch.ones_like(a),generation_config=cfg,
                use_model_defaults=False,do_sample=False,cache_implementation="static",max_new_tokens=16)
        rr=[]
        for raw in out[:,a.shape[1]:].tolist():
            end=next((k+1 for k,t in enumerate(raw) if t in eos),len(raw))
            ids=raw[:end]
            rr.append({"ids":ids,"reply":tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                       "ended":bool(ids and ids[-1] in eos)})
        return rr
    cal=[SEED,249788,60532,17641,50044]
    first=[QUOTE,QUOTE,60532,17641,50044]
    got=predict([inject(i) for i in cal],cal,cal)
    assert [x["top"][0] for x in got]==first,got
    assert predict([inject(SEED)+[QUOTE]],[SEED],[SEED])[0]["top"][0]==QUEDADO
    # Verify the batched first-token screen on a production-sized batch.
    b=BATCH
    ids=(cal*((b+len(cal)-1)//len(cal)))[:b]
    if any(x["top"][0]!=first[cal.index(i)] for x,i in zip(predict([inject(i) for i in ids],ids,ids),ids)):
        b=1
        print("Batch calibration mismatch; singleton mode",flush=True)
    allids=list(range(SHARD,n,SHARDS))
    pending=[i for i in allids if i not in previous]
    print(f"Shard {SHARD}: {len(allids)} total; {len(previous)} saved; batch {b}",flush=True)
    for lo in range(0,len(pending),b):
        if time.monotonic()-started>43*60:
            print("Time budget reached",flush=True);break
        ids=pending[lo:lo+b]
        texts=[dec(i) for i in ids]
        ex=[]
        for s in texts:
            e=tok.encode(s.strip(),add_special_tokens=False) if s.strip() else []
            ex.append(e[0] if e and e[0]<n else None)
        firsts=predict([inject(i) for i in ids],ids,ex)
        rows=[]; quotes=[]; follow=[]
        for i,s,e,p in zip(ids,texts,ex,firsts):
            natural=prompt(s)
            a=inject(i)
            status="identical" if natural==a else "contains_id" if i in natural else "missing_id"
            reserved=i in special or s.startswith("<unused") or not s.strip()
            r={"id":i,"text":s,"reserved":reserved,"natural":status,"expected_first":e,"first":p,"after_quote":None,
               "prior_test":i in known,"followup":None}
            rows.append(r)
            if p["top"][0]==QUOTE: quotes.append((len(rows)-1,i,e))
        if quotes:
            qq=predict([inject(i)+[QUOTE] for _,i,e in quotes],[i for _,i,e in quotes],[e for _,i,e in quotes])
            for (j,_,_),p in zip(quotes,qq): rows[j]["after_quote"]=p
        for j,r in enumerate(rows):
            i=r["id"];e=r["expected_first"];p=r["first"]["top"][0]
            if i in known:
                # Preserve the longer previously generated 24-token result instead of rerunning it.
                old=known[i]
                r["followup"]={"ids":old["generated_ids"],"reply":old["reply"],"ended":old["ended_with_eos"],
                              "copy":old["trimmed_copy_success"],"source":"previous"}
            elif p in (i,e) or (p==QUOTE and r["after_quote"]["top"][0] in (i,e)):
                pass
            else:
                follow.append((j,i))
        # Fully generate surprising continuations, not just their first prediction.
        if follow:
            for (j,i),g in zip(follow,generate([inject(i) for _,i in follow])):
                g["copy"]=bool(rows[j]["text"].strip()) and g["reply"].strip()==rows[j]["text"].strip()
                g["source"]="new";rows[j]["followup"]=g
        with path.open("a",encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r,ensure_ascii=True,separators=(",",":"),allow_nan=False)+"\n")
                previous[r["id"]]=r
            f.flush();os.fsync(f.fileno())
        if lo==0 or (lo//b)%10==0 or len(previous)==len(allids):
            print(f"Shard {SHARD}: {len(previous)}/{len(allids)}",flush=True)
    summary={"shard":SHARD,"expected":len(allids),"completed":len(previous),"complete":len(previous)==len(allids),
             "vocab_size":vocab_size,"model_rows":n,"batch_size":b,"followups":sum(x["followup"] is not None for x in previous.values())}
    tmp=ROOT/f"screen-{SHARD:02d}-summary.tmp"
    tmp.write_text(json.dumps(summary,indent=2));tmp.replace(ROOT/f"screen-{SHARD:02d}-summary.json")
    print(json.dumps(summary),flush=True)
    faulthandler.cancel_dump_traceback_later()
    if not summary["complete"]: raise SystemExit("Incomplete shard; rerun failed jobs to resume")

if __name__=="__main__": main()
