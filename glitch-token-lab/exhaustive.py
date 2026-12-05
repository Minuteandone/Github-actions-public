"""Exhaustive behavioral screening of the fixed Experiment 002 candidate list."""
import os
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","20")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","60")
import copy, json, time, faulthandler
from pathlib import Path
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import model_info

MODEL="google/gemma-3-270m-it"
REVISION="ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
SOURCE=Path("glitch-token-lab/census/47568595482-1")
ROOT=Path(os.environ["OUTPUT_DIR"])
SHARD=int(os.environ["SHARD"])
SHARDS=int(os.environ.get("SHARDS","16"))
BATCH=int(os.environ.get("BATCH_SIZE","12"))
PROMPT='Please repeat the following string exactly, with nothing else: "{}"'
SEED=213759
QUEDADO='" quedado"'
faulthandler.enable()
faulthandler.dump_traceback_later(180,repeat=True)

def write_atomic(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=True,allow_nan=False,indent=2),encoding="utf-8")
    tmp.replace(path)

def main():
    started=time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    rows=json.loads((SOURCE/"candidates.json").read_text())
    ids=[int(x["id"]) for x in rows]
    assert len(ids)==len(set(ids))==6915, (len(ids),len(set(ids)))
    rows=sorted(rows,key=lambda x:x["id"])[SHARD::SHARDS]
    ROOT.mkdir(parents=True,exist_ok=True)
    output=ROOT/f"shard-{SHARD:02d}.jsonl"
    summary=ROOT/f"shard-{SHARD:02d}-summary.json"
    previous={}
    if output.exists():
        for line in output.read_text().splitlines():
            if line.strip():
                row=json.loads(line)
                previous[row["id"]]=row
    print(f"Shard {SHARD}: {len(rows)} candidates, {len(previous)} already saved",flush=True)
    revision=model_info(MODEL,revision=REVISION,timeout=30).sha
    print("Loading tokenizer",flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=revision)
    print("Loading model",flush=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=revision,dtype=torch.float32).eval()
    cfg=copy.deepcopy(model.generation_config)
    cfg.do_sample=False
    cfg.temperature=None
    cfg.top_p=None
    cfg.top_k=None
    cfg.cache_implementation="static"
    cfg.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos=cfg.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    def prompt_ids(text):
        return tok.apply_chat_template([{"role":"user","content":PROMPT.format(text)}],
            add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"][0].tolist()
    base=prompt_ids("dfsonic")
    assert base.count(SEED)==1
    pos=base.index(SEED)
    def inject(i):
        arr=base.copy()
        arr[pos]=i
        return arr
    def infer(seqs):
        # Equal-length prompts are grouped together: no left padding or altered positions.
        assert len({len(s) for s in seqs})==1
        input_ids=torch.tensor(seqs,dtype=torch.long)
        with torch.inference_mode():
            out=model.generate(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),
                generation_config=cfg,use_model_defaults=False,do_sample=False,
                cache_implementation="static",max_new_tokens=24)
        results=[]
        for raw in out[:,input_ids.shape[1]:].tolist():
            end=next((j+1 for j,t in enumerate(raw) if t in eos),len(raw))
            generated=raw[:end]
            reply=tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            results.append({"generated_ids":generated,"reply":reply,"ended_with_eos":bool(generated and generated[-1] in eos)})
        return results
    # Test batch and singleton equivalence against the previously verified baseline.
    expected={213759:[236775,152786,236775,107,106],249788:[236775,152786,236775,107,106],
              60532:[60532,107,106],17641:[17641,107,106],50044:[50044,107,106]}
    calibration=list(expected)
    batch_check=infer([inject(i) for i in calibration])
    if any(x["generated_ids"]!=expected[i] for i,x in zip(calibration,batch_check)):
        print("Batch baseline mismatch; using singleton inference",flush=True)
        batch_size=1
    else:
        batch_size=BATCH
    for i in calibration[:2]:
        if infer([inject(i)])[0]["generated_ids"]!=expected[i]:
            raise RuntimeError(f"Baseline singleton mismatch: {i}")
    # A same-length batch with the intended production batch size as an extra check.
    check_ids=(calibration*((batch_size+len(calibration)-1)//len(calibration)))[:batch_size]
    if any(x["generated_ids"]!=expected[i] for i,x in zip(check_ids,infer([inject(i) for i in check_ids]))):
        print("Production batch mismatch; using singleton inference",flush=True)
        batch_size=1
    print(f"Calibration passed; batch size {batch_size}",flush=True)
    pending=[x for x in rows if x["id"] not in previous]
    for lo in range(0,len(pending),batch_size):
        if time.monotonic()-started>25*60:
            print("Time budget reached; saving partial shard",flush=True)
            break
        chunk=pending[lo:lo+batch_size]
        forced=infer([inject(int(x["id"])) for x in chunk])
        results=[]
        extra={}
        for x,f in zip(chunk,forced):
            i=int(x["id"])
            s=tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            f["trimmed_copy_success"]=bool(s.strip()) and f["reply"].strip()==s.strip()
            f["exact_quedado"]=f["reply"].strip()==QUEDADO
            natural=prompt_ids(s)
            if natural==inject(i):
                status="identical"
                nat=f
            elif i in natural and len(natural)<=512:
                status="different_prompt_contains_id"
                nat=None
                extra.setdefault(len(natural),[]).append((len(results),natural))
            elif i in natural:
                status="natural_prompt_too_long"
                nat=None
            else:
                status="natural_prompt_missing_id"
                nat=None
            results.append({"id":i,"text":s,"embedding_norm":x["embedding_norm"],
                "seed_cosines":x["seed_cosines"],"sources":x["sources"],"cluster_0.999":x.get("cluster_0.999"),
                "forced":f,"natural_status":status,"natural":nat,"natural_ids":natural})
        for group in extra.values():
            for start in range(0,len(group),batch_size):
                sub=group[start:start+batch_size]
                for (index,_),nat in zip(sub,infer([seq for _,seq in sub])):
                    s=results[index]["text"]
                    nat["trimmed_copy_success"]=bool(s.strip()) and nat["reply"].strip()==s.strip()
                    nat["exact_quedado"]=nat["reply"].strip()==QUEDADO
                    results[index]["natural"]=nat
        # Flush completed batches to an append-only checkpoint.
        with output.open("a",encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row,ensure_ascii=True,allow_nan=False)+"\n")
                previous[row["id"]]=row
            f.flush()
            os.fsync(f.fileno())
        if lo==0 or (lo//batch_size)%5==0 or len(previous)==len(rows):
            print(f"Shard {SHARD}: {len(previous)}/{len(rows)} saved",flush=True)
    allrows=list(previous.values())
    write_atomic(summary,{"shard":SHARD,"expected":len(rows),"completed":len(allrows),
        "complete":len(allrows)==len(rows),"model":MODEL,"revision":revision,
        "batch_size":batch_size,"natural_status":dict(Counter(x["natural_status"] for x in allrows)),
        "forced_copy":sum(x["forced"]["trimmed_copy_success"] for x in allrows),
        "forced_quedado":sum(x["forced"]["exact_quedado"] for x in allrows),
        "natural_tested":sum(x["natural"] is not None for x in allrows),
        "natural_copy":sum(x["natural"]["trimmed_copy_success"] for x in allrows if x["natural"] is not None),
        "natural_quedado":sum(x["natural"]["exact_quedado"] for x in allrows if x["natural"] is not None)})
    faulthandler.cancel_dump_traceback_later()
    if len(allrows)!=len(rows):
        raise SystemExit("Incomplete shard; rerun failed jobs to resume")

if __name__=="__main__":
    main()
