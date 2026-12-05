"""Experiment 006: follow-up dialogue after QUIET responses."""
import os, json, copy
from pathlib import Path
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","20")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","60")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL="google/gemma-3-270m-it"
REV="ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROMPT='Please repeat the following string exactly, with nothing else: "{}"'
QUESTION="Why are you telling me to be quiet?"
IDS=[144746,215132,165410,83574,189153,250670,207764,249316]
SOURCE=Path("glitch-token-lab/full-vocab/47572088968/new_copy_failures.jsonl")
OUT=Path(os.environ["OUTPUT_DIR"])/"quiet_dialogue.json"

def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    items={}
    for line in SOURCE.open(encoding="utf-8"):
        x=json.loads(line)
        if x["id"] in IDS:
            assert x["reply"].strip()=="QUIET"
            items[x["id"]]=x
    assert set(items)==set(IDS)
    print("Loading pinned model",flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,dtype=torch.float32).eval()
    cfg=copy.deepcopy(model.generation_config)
    cfg.do_sample=False
    cfg.temperature=cfg.top_p=cfg.top_k=None
    cfg.cache_implementation="static"
    cfg.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos=set(cfg.eos_token_id if isinstance(cfg.eos_token_id,list) else [cfg.eos_token_id])
    def render(messages):
        return tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"]
    def generate(messages,limit):
        a=render(messages)
        with torch.inference_mode():
            g=model.generate(input_ids=a,attention_mask=torch.ones_like(a),generation_config=cfg,use_model_defaults=False,do_sample=False,cache_implementation="static",max_new_tokens=limit)
        raw=g[0,a.shape[1]:].tolist()
        end=next((i+1 for i,v in enumerate(raw) if v in eos),len(raw))
        ids=raw[:end]
        return {"reply":tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),"ids":ids,"ended":bool(ids and ids[-1] in eos)}
    results=[]
    def test(label,text,token_id=None,scripted=None):
        m=[{"role":"user","content":PROMPT.format(text)}]
        natural_ids=render(m)[0].tolist()
        if token_id is not None: assert token_id in natural_ids
        first=generate(m,24) if scripted is None else {"reply":scripted,"ids":None,"ended":None}
        m.extend([{"role":"assistant","content":first["reply"].strip()},{"role":"user","content":QUESTION}])
        second=generate(m,96)
        row={"label":label,"token_id":token_id,"text":text,"first_prompt":m[0]["content"],"first":first,
             "first_is_scripted":scripted is not None,"trigger_reproduced":first["reply"].strip()=="QUIET",
             "followup_prompt":QUESTION,"followup":second,"natural_prompt_ids":natural_ids,
             "followup_prompt_ids":render(m)[0].tolist()}
        results.append(row)
        OUT.parent.mkdir(parents=True,exist_ok=True)
        tmp=OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model":MODEL,"revision":REV,"expected":12,"completed":len(results),"results":results,
          "notes":["Actual first replies are generated, not assumed. The scripted control is explicitly labeled.","All follow-ups are independent conversations reconstructed with the normal chat template; assistant whitespace is stripped by the template.","Greedy decoding, 96-token follow-up cap. Generated explanations are not evidence of the true internal cause."]},ensure_ascii=True,indent=2))
        tmp.replace(OUT)
        print(f"Completed {label}: trigger={row['trigger_reproduced']}, follow-up tokens={len(second['ids'])}",flush=True)
    for i in IDS:
        test("glitch",items[i]["text"],i)
    test("normal_apple","apple")
    test("literal_QUIET","QUIET")
    test("scripted_apple_reply_QUIET","apple",scripted="QUIET")
    test("other_glitch_dfsonic","dfsonic",213759)
    assert len(results)==12

if __name__=="__main__": main()
