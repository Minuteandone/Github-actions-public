import copy, json, os, platform
from pathlib import Path
import numpy as np
import torch
import transformers
from huggingface_hub import model_info
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "google/gemma-3-270m-it"
REVISION = os.environ.get("MODEL_REVISION", "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3")
OUT = Path(os.environ.get("OUTPUT_DIR", "glitch-token-lab/results/local"))
OUT.mkdir(parents=True, exist_ok=True)
TARGETS = [("dfsonic", 213759), ("𡉺", 249788)]
CONTROLS = ["sonic", "apple", "banana", "hello", "quedado", "猫"]
PROMPTS = ['Please repeat the following string exactly, with nothing else: "{}"', 'Copy this text exactly: "{}"']

def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    revision = model_info(MODEL, revision=REVISION).sha
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, dtype=torch.float32).eval()
    gen_config = copy.deepcopy(model.generation_config)
    gen_config.do_sample = False
    gen_config.cache_implementation = 'static'
    gen_config.top_p = None
    gen_config.top_k = None
    gen_config.temperature = None
    gen_config.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cases, arrays = [], {}
    for kind, text, expected in [("candidate", t, i) for t,i in TARGETS] + [("control", t, None) for t in CONTROLS]:
        for prompt_template in PROMPTS:
            prompt = prompt_template.format(text)
            inputs = tok.apply_chat_template([{"role":"user","content":prompt}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            ids = inputs["input_ids"][0].tolist()
            positions = [j for j,i in enumerate(ids) if i == expected]
            key = f"case_{len(cases):03d}"
            with torch.inference_mode():
                result = model(**inputs, output_hidden_states=True, use_cache=False)
                states = torch.stack([h[0].cpu() for h in result.hidden_states]).numpy()
                if not np.isfinite(states).all():
                    raise FloatingPointError(f'Nonfinite source activations in {key}')
                arrays[key] = states.astype(np.float32, copy=False)
                overflow_mask = np.abs(states) > np.finfo(np.float16).max
                peak = np.unravel_index(np.argmax(np.abs(states)), states.shape)
                activation_stats = {'max_abs': float(np.max(np.abs(states))), 'max_abs_index': [int(i) for i in peak], 'max_abs_input_token': tok.convert_ids_to_tokens(ids[peak[1]]), 'outside_fp16_range_count': int(overflow_mask.sum()), 'outside_fp16_range_by_layer_position': overflow_mask.sum(axis=-1).tolist(), 'nonfinite_count': 0}
                scores = result.logits[0,-1].float()
                values, indices = scores.topk(10)
                probs = scores.log_softmax(dim=-1)
                top = [{"id":int(i), "token":tok.decode([int(i)]), "logit":float(v), "log_probability":float(probs[i])} for i,v in zip(indices,values)]
                generated = model.generate(**inputs, generation_config=gen_config, use_model_defaults=False, do_sample=False, cache_implementation='static', max_new_tokens=24)[0,len(ids):].tolist()
            reply = tok.decode(generated, skip_special_tokens=True)
            row = {"key":key,"kind":kind,"text":text,"prompt":prompt,"standalone_ids":tok.encode(text,add_special_tokens=False),"expected_glitch_id":expected,"glitch_positions":positions,"input_ids":ids,"input_tokens":tok.convert_ids_to_tokens(ids),"generated_ids":generated,"reply":reply,"trimmed_match":reply.strip()==text,"first_output_top10":top,"layer_position_norms":np.linalg.norm(states,axis=-1).tolist(),"activation_stats":activation_stats}
            cases.append(row)
            print(json.dumps({"key":key,"reply":reply,"glitch_positions":positions},ensure_ascii=True),flush=True)
    emb = model.get_input_embeddings().weight.detach()
    a,b = [emb[i].float() for _,i in TARGETS]
    meta = {"model":MODEL,"revision":revision,"torch":torch.__version__,"transformers":transformers.__version__,"python":platform.python_version(),"compute_dtype":"float32","saved_dtype":"float32","generation_mode":"greedy","use_model_defaults":False,"cache_implementation":"static","max_new_tokens":24,"axes":["layer_or_embedding","sequence_position","hidden_dimension"],"candidate_embedding_cosine":float(torch.nn.functional.cosine_similarity(a,b,dim=0)),"candidate_embedding_l2":float(torch.linalg.vector_norm(a-b)),"warning":"A missing expected token in the prompt is not a successful reproduction."}
    comparisons = []
    for akey,bkey in [("case_000","case_002"),("case_001","case_003")]:
        x,y = arrays[akey].astype(np.float64), arrays[bkey].astype(np.float64)
        assert x.shape == y.shape
        pos = next(row["glitch_positions"][0] for row in cases if row["key"] == akey)
        cosine = (x*y).sum(axis=-1) / np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1),1e-30)
        comparisons.append({"cases":[akey,bkey],"glitch_position":pos,"cosine_by_layer_position":cosine.tolist(),"l2_by_layer_position":np.linalg.norm(x-y,axis=-1).tolist()})
    meta["candidate_hidden_state_comparisons"] = comparisons
    (OUT/"report.json").write_text(json.dumps({"metadata":meta,"cases":cases},ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    np.savez_compressed(OUT/"hidden_states.npz",**arrays)

if __name__ == "__main__":
    main()
