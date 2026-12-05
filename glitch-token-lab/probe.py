import json, os, platform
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
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, torch_dtype=torch.float32).eval()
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
                arrays[key] = states.astype(np.float16)
                scores = result.logits[0,-1].float()
                values, indices = scores.topk(10)
                probs = scores.log_softmax(dim=-1)
                top = [{"id":int(i), "token":tok.decode([int(i)]), "logit":float(v), "log_probability":float(probs[i])} for i,v in zip(indices,values)]
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=24)[0,len(ids):].tolist()
            reply = tok.decode(generated, skip_special_tokens=True)
            row = {"key":key,"kind":kind,"text":text,"prompt":prompt,"standalone_ids":tok.encode(text,add_special_tokens=False),"expected_glitch_id":expected,"glitch_positions":positions,"input_ids":ids,"input_tokens":tok.convert_ids_to_tokens(ids),"generated_ids":generated,"reply":reply,"trimmed_match":reply.strip()==text,"first_output_top10":top,"layer_position_norms":np.linalg.norm(states,axis=-1).tolist()}
            cases.append(row)
            print(json.dumps({"key":key,"reply":reply,"glitch_positions":positions},ensure_ascii=True),flush=True)
    emb = model.get_input_embeddings().weight.detach()
    a,b = [emb[i].float() for _,i in TARGETS]
    meta = {"model":MODEL,"revision":revision,"torch":torch.__version__,"transformers":transformers.__version__,"python":platform.python_version(),"compute_dtype":"float32","saved_dtype":"float16","axes":["layer_or_embedding","sequence_position","hidden_dimension"],"candidate_embedding_cosine":float(torch.nn.functional.cosine_similarity(a,b,dim=0)),"candidate_embedding_l2":float(torch.linalg.vector_norm(a-b)),"warning":"A missing expected token in the prompt is not a successful reproduction."}
    (OUT/"report.json").write_text(json.dumps({"metadata":meta,"cases":cases},ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(OUT/"hidden_states.npz",**arrays)

if __name__ == "__main__":
    main()
