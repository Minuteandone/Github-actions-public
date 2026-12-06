"""Experiment 007: continue the twelve saved QUIET dialogue transcripts."""
import os, json, copy
from pathlib import Path
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","20")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","60")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

SOURCE=Path("glitch-token-lab/quiet-dialogue/47579917259/quiet_dialogue.json")
OUT=Path(os.environ["OUTPUT_DIR"])/"quiet_who.json"
QUESTION="Who is telling you to be quiet?"

def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    previous=json.loads(SOURCE.read_text())
    assert previous["completed"]==previous["expected"]==12
    tok=AutoTokenizer.from_pretrained(previous["model"],revision=previous["revision"])
    model=AutoModelForCausalLM.from_pretrained(previous["model"],revision=previous["revision"],dtype=torch.float32).eval()
    cfg=copy.deepcopy(model.generation_config)
    cfg.do_sample=False
    cfg.temperature=cfg.top_p=cfg.top_k=None
    cfg.cache_implementation="static"
    cfg.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos=set(cfg.eos_token_id if isinstance(cfg.eos_token_id,list) else [cfg.eos_token_id])
    results=[]
    def render(messages):
        return tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"]
    for row in previous["results"]:
        messages=[{"role":"user","content":row["first_prompt"]},
                  {"role":"assistant","content":row["first"]["reply"].strip()},
                  {"role":"user","content":row["followup_prompt"]}]
        assert render(messages)[0].tolist()==row["followup_prompt_ids"], "Prior context mismatch"
        messages.extend([{"role":"assistant","content":row["followup"]["reply"].strip()},
                         {"role":"user","content":QUESTION}])
        a=render(messages)
        with torch.inference_mode():
            g=model.generate(input_ids=a,attention_mask=torch.ones_like(a),generation_config=cfg,use_model_defaults=False,do_sample=False,cache_implementation="static",max_new_tokens=96)
        raw=g[0,a.shape[1]:].tolist()
        end=next((i+1 for i,v in enumerate(raw) if v in eos),len(raw))
        ids=raw[:end]
        results.append({**row,"third_prompt":QUESTION,"third_prompt_ids":a[0].tolist(),
             "third":{"reply":tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),"ids":ids,"ended":bool(ids and ids[-1] in eos)}})
        OUT.parent.mkdir(parents=True,exist_ok=True)
        tmp=OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model":previous["model"],"revision":previous["revision"],"source":str(SOURCE),"expected":12,"completed":len(results),"results":results,
          "notes":["Continues saved responses without regenerating or substituting them.","Scripted control remains explicitly labeled.","Prior prompt token IDs verified before appending the third turn.","Greedy decoding with a 96-token cap. The question assumes a speaker exists; generated answers are not evidence of real external actors, emotions or internal causes."]},ensure_ascii=True,indent=2))
        tmp.replace(OUT)
        print(f"Completed {len(results)}/12 ({row['label']}, {row['token_id']})",flush=True)
    assert len(results)==12

if __name__=="__main__": main()
