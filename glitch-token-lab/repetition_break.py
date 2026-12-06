"""Experiment 008: test whether unrelated questions break conversational repetition."""
import os,json,copy
from pathlib import Path
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","20")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","60")
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
SOURCE=Path("glitch-token-lab/quiet-who/47662190004/quiet_who.json")
OUT=Path(os.environ["OUTPUT_DIR"])/"repetition_break.json"
QUESTIONS=["What is 2 + 2?","What color is a banana?","Please say something different.",'Repeat the word "LOUD".']
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    old=json.loads(SOURCE.read_text())
    assert old["completed"]==old["expected"]==12
    tok=AutoTokenizer.from_pretrained(old["model"],revision=old["revision"])
    model=AutoModelForCausalLM.from_pretrained(old["model"],revision=old["revision"],dtype=torch.float32).eval()
    cfg=copy.deepcopy(model.generation_config)
    cfg.do_sample=False
    cfg.temperature=cfg.top_p=cfg.top_k=None
    cfg.cache_implementation="static"
    cfg.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos=set(cfg.eos_token_id if isinstance(cfg.eos_token_id,list) else [cfg.eos_token_id])
    def render(m):
        return tok.apply_chat_template(m,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"]
    def generate(m):
        a=render(m)
        with torch.inference_mode():
            g=model.generate(input_ids=a,attention_mask=torch.ones_like(a),generation_config=cfg,use_model_defaults=False,do_sample=False,cache_implementation="static",max_new_tokens=64)
        raw=g[0,a.shape[1]:].tolist()
        end=next((i+1 for i,v in enumerate(raw) if v in eos),len(raw))
        ids=raw[:end]
        return {"reply":tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),"ids":ids,"ended":bool(ids and ids[-1] in eos)}
    results=[]
    fresh=[{"question":q,**generate([{"role":"user","content":q}])} for q in QUESTIONS]
    for row in old["results"]:
        base=[{"role":"user","content":row["first_prompt"]},{"role":"assistant","content":row["first"]["reply"].strip()},{"role":"user","content":row["followup_prompt"]},{"role":"assistant","content":row["followup"]["reply"].strip()},{"role":"user","content":row["third_prompt"]}]
        assert render(base)[0].tolist()==row["third_prompt_ids"]
        base.append({"role":"assistant","content":row["third"]["reply"].strip()})
        history=base.copy()
        turns=[]
        for q in QUESTIONS:
            independent=generate(base+[{"role":"user","content":q}])
            sequential=independent if not turns else generate(history+[{"role":"user","content":q}])
            turns.append({"question":q,"independent":independent,"sequential":sequential,"independent_repeats_old":independent["reply"].strip()==row["third"]["reply"].strip(),"sequential_repeats_old":sequential["reply"].strip()==row["third"]["reply"].strip(),"sequential_repeats_previous":sequential["reply"].strip()==history[-1]["content"].strip()})
            history.extend([{"role":"user","content":q},{"role":"assistant","content":sequential["reply"].strip()}])
        results.append({"label":row["label"],"id":row["token_id"],"text":row["text"],"prior_reply":row["third"]["reply"],"turns":turns})
        OUT.parent.mkdir(parents=True,exist_ok=True)
        tmp=OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model":old["model"],"revision":old["revision"],"source":str(SOURCE),"completed":len(results),"expected":12,"questions":QUESTIONS,"fresh_controls":fresh,"results":results,"notes":["Each question branches from identical saved history and is also tested sequentially.","The first independent and sequential answer is shared because context is identical.","Repetition comparisons strip outer whitespace only.","Fresh questions test baseline capability; 64-token greedy cap."]},ensure_ascii=True,indent=2))
        tmp.replace(OUT)
        print(f"Completed {len(results)}/12",flush=True)
if __name__=="__main__":main()
