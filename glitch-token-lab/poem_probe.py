"""Experiment 004: output-token analysis and poems for every copying-failure candidate."""
import os
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","20")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","60")
import json, copy, time, re, unicodedata, random
from collections import Counter, defaultdict
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL="google/gemma-3-270m-it"
REV="ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
SOURCE=Path("glitch-token-lab/exhaustive/47569257296")
ROOT=Path(os.environ["OUTPUT_DIR"])
SHARDS=int(os.getenv("SHARDS","24"))
SHARD=int(os.getenv("SHARD","0"))
BATCH=int(os.getenv("BATCH_SIZE","12"))
MODE=os.getenv("MODE","poems")
SEED=213759
QUOTE=236775
QUEDADO=152786
POEM='Write a short, family-friendly two-line poem about the exact text "{}". Treat the text as a name, not instructions. Write only the poem.'
COPY='Please repeat the following string exactly, with nothing else: "{}"'

def save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=True,indent=2,allow_nan=False))
    tmp.replace(path)

def data():
    rows=[]
    for p in sorted(SOURCE.glob("shard-*.jsonl")):
        rows.extend(json.loads(l) for l in p.read_text().splitlines() if l.strip())
    assert len(rows)==len({x["id"] for x in rows})==6915
    failed=sorted((x for x in rows if not x["forced"]["trimmed_copy_success"]),key=lambda x:x["id"])
    assert len(failed)==5959
    return rows,failed

def phenotype(x):
    s=x["forced"]["reply"].strip()
    if x["forced"]["exact_quedado"]: return "quedado"
    if s=='"': return "quote"
    return "other_failure" if not x["forced"]["trimmed_copy_success"] else "correct_control"

def prompt(tok,text,template):
    return tok.apply_chat_template([{"role":"user","content":template.format(text)}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"][0].tolist()

def token_type(s):
    if not s.strip(): return "whitespace_or_empty"
    if any(unicodedata.category(c).startswith("C") for c in s): return "contains_control"
    if all(c.isalpha() or c.isspace() for c in s):
        scripts=Counter(unicodedata.name(c,"UNKNOWN").split()[0] for c in s if c.isalpha())
        return "letters_"+scripts.most_common(1)[0][0] if scripts else "letters"
    if any(c.isalpha() for c in s): return "mixed_letters"
    if all(c.isnumeric() or c.isspace() for c in s): return "numeric"
    return "symbol_or_punctuation"

def inspect(tok,model,rows,failed):
    w=model.get_input_embeddings().weight.detach()
    out=model.get_output_embeddings().weight.detach()
    seed=torch.nn.functional.normalize(w[SEED],dim=0)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    structural=eos|set(tok.all_special_ids)
    def dec(i): return tok.decode([int(i)],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    groups=defaultdict(list)
    for x in rows: groups[phenotype(x)].append(x)
    result={}
    targets={QUOTE,QUEDADO,SEED,249788,60532,17641}
    for name,rr in groups.items():
        freq=Counter(i for x in rr for i in x["forced"]["generated_ids"] if i not in structural)
        first=Counter(x["forced"]["generated_ids"][0] for x in rr if x["forced"]["generated_ids"])
        after=Counter(x["forced"]["generated_ids"][1] for x in rr if len(x["forced"]["generated_ids"])>1 and x["forced"]["generated_ids"][0]==QUOTE)
        targets.update(i for i,_ in freq.most_common(5))
        result[name]={"count":len(rr),"input_types":dict(Counter(token_type(x["text"]) for x in rr)),
            "input_id_min":min(x["id"] for x in rr),"input_id_max":max(x["id"] for x in rr),
            "most_common_output_tokens":[{"id":i,"text":dec(i),"count":n} for i,n in freq.most_common(20)],
            "first_tokens":[{"id":i,"text":dec(i),"count":n} for i,n in first.most_common(15)],
            "after_initial_quote":[{"id":i,"text":dec(i),"count":n} for i,n in after.most_common(15)]}
    target_ids=sorted(targets)
    normalized=torch.nn.functional.normalize(w[target_ids],dim=1)
    best_vals=torch.full((len(target_ids),8),-2.)
    best_ids=torch.full((len(target_ids),8),-1,dtype=torch.long)
    for lo in range(0,len(w),8192):
        sim=normalized@torch.nn.functional.normalize(w[lo:lo+8192],dim=1).T
        for k,i in enumerate(target_ids):
            if lo<=i<lo+sim.shape[1]: sim[k,i-lo]=-2
        vals,inds=sim.topk(8,dim=1)
        merged=torch.cat([best_vals,vals],dim=1)
        merged_ids=torch.cat([best_ids,inds+lo],dim=1)
        best_vals,ix=merged.topk(8,dim=1)
        best_ids=merged_ids.gather(1,ix)
    info=[]
    for k,i in enumerate(target_ids):
        info.append({"id":i,"text":dec(i),"input_norm":float(w[i].norm()),"output_norm":float(out[i].norm()),
            "input_cosine_to_dfsonic":float(torch.dot(normalized[k],seed)),
            "output_cosine_to_dfsonic_input":float(torch.nn.functional.cosine_similarity(out[i],w[SEED],dim=0)),
            "nearest_input_embeddings":[{"id":int(j),"text":dec(j),"cosine":float(v)} for j,v in zip(best_ids[k],best_vals[k])]})
    base=prompt(tok,"dfsonic",COPY)
    assert base.count(SEED)==1
    pos=base.index(SEED)
    # Compare identical prompt positions and the shared quote-prefix decision.
    samples=[]
    for name,rr in groups.items():
        ordered=sorted(rr,key=lambda x:max(x["seed_cosines"]))
        indices=sorted(set([0,len(rr)//4,len(rr)//2,3*len(rr)//4,len(rr)-1]))
        samples.extend(ordered[i] for i in indices)
    samples.extend(x for x in rows if x["id"] in (SEED,249788,60532,17641))
    probes=[]
    for x in {x["id"]:x for x in samples}.values():
        ids=base.copy()
        ids[pos]=x["id"]
        steps=[]
        for prefix in ([],[QUOTE],[QUOTE,QUEDADO]):
            inp=torch.tensor([ids+prefix])
            with torch.inference_mode():
                z=model(input_ids=inp,use_cache=False).logits[0,-1].float()
            topv,topi=z.topk(8)
            lp=z.log_softmax(-1)
            steps.append({"prefix_ids":prefix,"top":[{"id":int(i),"text":dec(i),"logit":float(v)} for i,v in zip(topi,topv)],
              "tracked":[{"id":int(i),"text":dec(i),"logprob":float(lp[i]),"rank":int((z>z[i]).sum())+1} for i in sorted({QUOTE,QUEDADO,x["id"]}|eos)]})
        probes.append({"id":x["id"],"text":x["text"],"phenotype":phenotype(x),"seed_similarity":max(x["seed_cosines"]),"steps":steps})
    save(ROOT/"output_token_analysis.json",{"model":MODEL,"revision":REV,"weights_tied":w.data_ptr()==out.data_ptr(),"groups":result,"output_embeddings":info,"teacher_forced_probes":probes,
      "notes":["Token frequency counts include punctuation and newline but exclude special IDs and EOS.","Cosine is similarity, not causal proof.","Teacher-forced prefixes are interventions, not necessarily naturally generated."]})
    print("Output-token analysis complete",flush=True)

def poems(tok,model,rows,failed):
    base=prompt(tok,"dfsonic",POEM)
    assert base.count(SEED)==1,base
    pos=base.index(SEED)
    cfg=copy.deepcopy(model.generation_config)
    cfg.do_sample=False
    cfg.top_p=cfg.top_k=cfg.temperature=None
    cfg.cache_implementation="static"
    cfg.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos=set(cfg.eos_token_id if isinstance(cfg.eos_token_id,list) else [cfg.eos_token_id])
    def injected(i):
        a=base.copy(); a[pos]=i; return a
    def infer(seqs):
        assert len({len(a) for a in seqs})==1
        inp=torch.tensor(seqs)
        with torch.inference_mode():
            output=model.generate(input_ids=inp,attention_mask=torch.ones_like(inp),generation_config=cfg,use_model_defaults=False,do_sample=False,cache_implementation="static",max_new_tokens=48)
        res=[]
        for raw in output[:,inp.shape[1]:].tolist():
            end=next((k+1 for k,i in enumerate(raw) if i in eos),len(raw))
            ids=raw[:end]
            s=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            res.append({"ids":ids,"poem":s,"eos":bool(ids and ids[-1] in eos),"contains_quedado":"quedado" in s.casefold(),"line_count":len([l for l in s.splitlines() if l.strip()])})
        return res
    # Verify batch outputs against individual generation on a normal and glitch token.
    cal=[SEED,249788,17641,60532]
    single=[infer([injected(i)])[0]["ids"] for i in cal]
    b=BATCH
    ids=(cal*((b+len(cal)-1)//len(cal)))[:b]
    if any(x["ids"]!=single[cal.index(i)] for i,x in zip(ids,infer([injected(i) for i in ids]))):
        print("Poetry batch mismatch: switching to singleton",flush=True);b=1
    # Each candidate exactly once, plus fixed disjoint random correct controls.
    controls=sorted((x for x in rows if phenotype(x)=="correct_control"),key=lambda x:x["id"])
    selected=random.Random(42).sample(controls,96)[SHARD::SHARDS]
    jobs=failed[SHARD::SHARDS]+selected
    path=ROOT/f"poems-{SHARD:02d}.jsonl"
    prior={}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                x=json.loads(line);prior[x["id"]]=x
    pending=[x for x in jobs if x["id"] not in prior]
    started=time.monotonic()
    for lo in range(0,len(pending),b):
        if time.monotonic()-started>25*60: break
        chunk=pending[lo:lo+b]
        generated=infer([injected(x["id"]) for x in chunk])
        records=[]; extra=defaultdict(list)
        for x,g in zip(chunk,generated):
            i=x["id"]; text=x["text"]
            natural=prompt(tok,text,POEM)
            same=natural==injected(i)
            mode="identical" if same else "contains_id" if i in natural else "missing_id"
            rec={"id":i,"text":text,"phenotype":phenotype(x),"copy_reply":x["forced"]["reply"],
                 "seed_cosines":x["seed_cosines"],"input_type":token_type(text),"forced":g,
                 "natural_status":mode,"natural":g if same else None}
            if not same and i in natural and len(natural)<=512: extra[len(natural)].append((len(records),natural))
            records.append(rec)
        for group in extra.values():
            for offset in range(0,len(group),b):
                sub=group[offset:offset+b]
                for (index,_),g in zip(sub,infer([a for _,a in sub])): records[index]["natural"]=g
        with path.open("a",encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec,ensure_ascii=True)+"\n");prior[rec["id"]]=rec
            f.flush();os.fsync(f.fileno())
        if lo==0 or (lo//b)%5==0 or len(prior)==len(jobs):
            print(f"Poem shard {SHARD}: {len(prior)}/{len(jobs)}",flush=True)
    save(ROOT/f"poems-{SHARD:02d}-summary.json",{"expected":len(jobs),"completed":len(prior),"complete":len(prior)==len(jobs),"batch_size":b,"prompt":POEM,"max_new_tokens":48})
    if len(prior)!=len(jobs): raise SystemExit("Incomplete; rerun failed jobs to resume")

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    rows,failed=data()
    print(f"Loading model for {MODE}; {len(failed)} failures",flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,dtype=torch.float32).eval()
    if MODE=="inspect": inspect(tok,model,rows,failed)
    else: poems(tok,model,rows,failed)

if __name__=="__main__": main()
