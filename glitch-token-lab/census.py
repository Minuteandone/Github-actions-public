"""Vocabulary census: exact anchor search, bounded candidate clustering, behavioral screen."""
import copy, csv, gzip, json, os, platform, random, faulthandler, time
# Prefer ordinary HTTPS downloads and bounded network operations on CI.
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '20')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
faulthandler.enable()
faulthandler.dump_traceback_later(120, repeat=True)
print('Census: importing dependencies', flush=True)
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
import transformers
from huggingface_hub import model_info
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "google/gemma-3-270m-it"
REVISION = os.getenv("MODEL_REVISION", "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3")
OUT = Path(os.getenv("OUTPUT_DIR", "glitch-token-lab/census/local"))
SEEDS = [213759, 249788]
PROMPT = 'Please repeat the following string exactly, with nothing else: "{}"'
THRESHOLDS = [0.995, 0.999, 0.9999]
MAX_CANDIDATES = 80
MAX_CONTROLS = 32
CONTROL_WORDS = ["sonic", "apple", "banana", "hello", "猫"]

def write_json(name, obj):
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=True, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUT / name)

def stage(name, **details):
    data = {"stage":name,"unix_time":time.time(),**details}
    print("Census stage: " + json.dumps(data),flush=True)
    write_json("stage.json",data)

def components(sim, cutoff):
    n = len(sim)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in np.flatnonzero(sim[i, i+1:] >= cutoff) + i + 1:
            a,b = root(i),root(int(j))
            if a != b:
                parent[b] = a
    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    return sorted(groups.values(), key=lambda g: (-len(g),g[0]))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stage("initializing")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    rng = random.Random(42)
    stage("resolving_revision")
    revision = model_info(MODEL, revision=REVISION, timeout=30).sha
    stage("loading_tokenizer",revision=revision)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    stage("loading_model",revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, dtype=torch.float32).eval()
    stage("model_loaded")
    w = model.get_input_embeddings().weight.detach()
    n,d = w.shape
    special = set(tok.all_special_ids)
    vocab_size = len(tok)
    valid = np.arange(n) < vocab_size
    for i in special:
        if 0 <= i < n:
            valid[i] = False
    stage("vocabulary_mask_ready",vocab_size=vocab_size,eligible=int(valid.sum()))
    stage("embedding_norms",shape=[n,d])
    norms = torch.linalg.vector_norm(w, dim=1).numpy()
    if not np.isfinite(norms).all():
        raise ValueError("Nonfinite embedding norms")
    normalized_seeds = torch.nn.functional.normalize(w[SEEDS], dim=1)
    stage("anchor_search")
    anchor = np.empty((n,2), dtype=np.float32)
    for lo in range(0,n,8192):
        block = torch.nn.functional.normalize(w[lo:lo+8192], dim=1)
        anchor[lo:lo+len(block)] = (block @ normalized_seeds.T).numpy()
        if lo % 65536 == 0:
            print(f"Anchor scan: {min(lo+len(block),n)}/{n}",flush=True)
    anchor = np.clip(anchor,-1,1)
    best = anchor.max(axis=1)
    eligible = np.flatnonzero(valid & (norms > 0))
    if not len(eligible):
        raise ValueError("No eligible embeddings")
    by_norm = eligible[np.argsort(norms[eligible],kind="stable")]
    by_sim = eligible[np.argsort(-best[eligible],kind="stable")]
    # Include every token above the anchor threshold, plus independent norm tails.
    near = eligible[best[eligible] >= 0.995]
    origins = defaultdict(set)
    for label, ids in [("anchor_top_2048",by_sim[:2048]),("anchor_ge_0.995",near),
                       ("low_norm_1024",by_norm[:1024]),("high_norm_128",by_norm[-128:]),
                       ("known_glitch",SEEDS)]:
        for i in ids:
            origins[int(i)].add(label)
    candidate_ids = sorted(origins)
    stage("writing_vocabulary",candidates=len(candidate_ids))
    with gzip.open(OUT/"vocabulary.csv.gz","wt",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id","norm","cosine_dfsonic","cosine_U2127A","eligible"])
        writer.writerows((i,format(float(norms[i]),".9g"),format(float(anchor[i,0]),".9g"),format(float(anchor[i,1]),".9g"),int(valid[i])) for i in range(n))
    write_json("scan_summary.json",{"embedding_shape":[n,d],"revision":revision,"candidate_count":len(candidate_ids),"anchor_threshold_counts":{str(t):int((best[eligible]>=t).sum()) for t in [.9,.95,.98,.99,.995,.999,.9999,.99999]},"norm_quantiles":{str(q):float(np.quantile(norms[eligible],q)) for q in [0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1]}})
    stage("clustering")
    # Bound the quadratic clustering pass; all vocabulary scores remain in the census.
    cluster_ids = sorted(set(by_sim[:2048].tolist()+by_norm[:1024].tolist()+by_norm[-128:].tolist()+SEEDS))
    vectors = torch.nn.functional.normalize(w[cluster_ids],dim=1)
    sim = np.clip((vectors @ vectors.T).numpy(),-1,1)
    group_sets = {}
    for t in THRESHOLDS:
        stage("clustering_threshold",threshold=t,tokens=len(cluster_ids))
        group_sets[str(t)] = components(sim,t)
    groups = group_sets[str(0.999)]
    cluster_of = {}
    cluster_rows = []
    for cid,g in enumerate(groups):
        members = [int(cluster_ids[i]) for i in g]
        for i in members:
            cluster_of[i] = cid
        sub = sim[np.ix_(g,g)]
        medoid = members[int(np.argmax(sub.mean(axis=1)))]
        cluster_rows.append({"id":cid,"size":len(g),"medoid":medoid,
            "min_pairwise_cosine":float(sub.min()),"members":members})
    def decoded(i):
        return tok.decode([int(i)],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def eligible_text(i):
        s = decoded(i)
        return bool(s.strip() and s.isprintable() and all(c.isalpha() or c in " -" for c in s)
                    and i not in special and len(s) <= 60)
    def row(i):
        return {"id":int(i),"text":decoded(i),"embedding_norm":float(norms[i]),
                "seed_cosines":anchor[i].tolist(),"sources":sorted(origins.get(i,[])),
                "cluster_0.999":cluster_of.get(i)}
    stage("writing_clusters")
    write_json("clusters.json",{"method":"connected components of cosine-threshold graph; transitive, not necessarily pairwise similar",
        "clustered_tokens":len(cluster_ids),"threshold_counts":{t:{"components":len(gs),"non_singletons":sum(len(g)>1 for g in gs),"largest":len(gs[0])} for t,gs in group_sets.items()},
        "threshold":0.999,"clusters":cluster_rows})
    write_json("candidates.json",[row(i) for i in candidate_ids])
    summary = {"model":MODEL,"revision":revision,"torch":torch.__version__,"transformers":transformers.__version__,
        "python":platform.python_version(),"embedding_shape":[n,d],"vocabulary_size":vocab_size,
        "eligible_non_special":len(eligible),"zero_norm_rows":int((norms==0).sum()),
        "norm_quantiles":{str(q):float(np.quantile(norms[eligible],q)) for q in [0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1]},
        "anchor_threshold_counts":{str(t):int((best[eligible]>=t).sum()) for t in [.9,.95,.98,.99,.995,.999,.9999,.99999]},
        "candidate_count":len(candidate_ids),"clustered_count":len(cluster_ids),
        "largest_clusters":[{k:v for k,v in x.items() if k!="members"} for x in cluster_rows[:15]],
        "seed_rows":[row(i) for i in SEEDS],
        "limitations":["Not a full all-pairs nearest-neighbor search.","Anchor threshold finds seed-like families, not all possible glitches.","Clustering restricted to ranked subset; connected components may chain.","Only selected printable letter-based tokens are behaviorally screened; copying failure alone is not proof of a glitch."]}
    write_json("summary.json",summary)
    print(json.dumps(summary,ensure_ascii=True),flush=True)
    stage("selecting_behavioral_tests")
    # Representatives from largest components, anchor family and both norm tails.
    candidates = []
    def add(i):
        i=int(i)
        if i not in candidates and eligible_text(i):
            candidates.append(i)
    for i in SEEDS:
        add(i)
    for g in cluster_rows[:24]:
        if g["size"] > 1:
            add(g["medoid"])
            for i in g["members"]:
                if eligible_text(i):
                    add(i)
                    break
    for pool in [by_sim[:2048],by_norm[:1024],by_norm[-128:]]:
        pool = [int(i) for i in pool if eligible_text(int(i))]
        for i in rng.sample(pool,min(20,len(pool))):
            add(i)
    candidates = candidates[:MAX_CANDIDATES]
    controls = []
    for word in CONTROL_WORDS:
        ids = tok.encode(word,add_special_tokens=False)
        if len(ids)==1 and ids[0] not in candidates:
            controls.append(ids[0])
    middle = by_norm[len(by_norm)//4:3*len(by_norm)//4].tolist()
    rng.shuffle(middle)
    for i in middle:
        if len(controls)>=MAX_CONTROLS:
            break
        if i not in origins and i not in controls and eligible_text(i):
            controls.append(i)
    base = tok.apply_chat_template([{"role":"user","content":PROMPT.format("dfsonic")}],
        add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"][0]
    positions = (base==SEEDS[0]).nonzero().flatten()
    assert len(positions)==1
    pos=int(positions[0])
    config = copy.deepcopy(model.generation_config)
    config.do_sample=False
    config.top_p=None
    config.top_k=None
    config.temperature=None
    config.cache_implementation="static"
    config.pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stage("behavioral_testing",candidates=len(candidates),controls=len(controls))
    cases, arrays = [], {}
    reference = None
    for kind, ids in [("candidate",candidates),("control",controls)]:
        for i in ids:
            s = decoded(i)
            injected = base.clone()
            injected[pos]=i
            natural=tok.apply_chat_template([{"role":"user","content":PROMPT.format(s)}],
                add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")["input_ids"][0]
            natural_match=bool(torch.equal(natural,injected))
            # Natural prompt is the primary test when identical; otherwise explicitly
            # label controlled token substitution rather than claim ordinary text behavior.
            inputs={"input_ids":injected[None,:],"attention_mask":torch.ones_like(injected)[None,:]}
            with torch.inference_mode():
                result=model(**inputs,output_hidden_states=True,use_cache=False)
                states=torch.stack([h[0,[pos,-1],:].cpu() for h in result.hidden_states]).float()
                if not torch.isfinite(states).all():
                    raise FloatingPointError(f"Nonfinite hidden states for {i}")
                score=result.logits[0,-1].float()
                topv,topi=score.topk(5)
                lp=score.log_softmax(dim=-1)
                generated=model.generate(**inputs,generation_config=config,use_model_defaults=False,
                    do_sample=False,cache_implementation="static",max_new_tokens=24)[0,len(base):].tolist()
            key=f"token_{i}"
            arrays[key]=states.numpy()
            if i==SEEDS[0]:
                reference=states.clone()
            cos=None if reference is None else torch.nn.functional.cosine_similarity(states.double(),reference.double(),dim=-1).tolist()
            reply=tok.decode(generated,skip_special_tokens=True)
            case={**row(i),"kind":kind,"natural_prompt_matches_injection":natural_match,
                "input_ids":injected.tolist(),"natural_input_ids":natural.tolist(),"target_position":pos,
                "reply":reply,"generated_ids":generated,"trimmed_copy_success":reply.strip()==s.strip(),
                "target_id_first_step_rank":int((score>score[i]).sum())+1,
                "target_id_first_step_logprob":float(lp[i]),
                "first_step_top5":[{"id":int(t),"logit":float(v)} for t,v in zip(topi,topv)],
                "norm_by_layer_target_and_last":torch.linalg.vector_norm(states,dim=-1).tolist(),
                "cosine_to_dfsonic_by_layer_target_and_last":cos}
            cases.append(case)
            if len(cases) % 8 == 0:
                write_json("behavior_partial.json",cases)
                np.savez_compressed(OUT/"selected_hidden_states_partial.npz",**arrays)
                stage("behavior_checkpoint",completed=len(cases),total=len(candidates)+len(controls))
            print(json.dumps({"id":i,"kind":kind,"natural":natural_match,"copied":case["trimmed_copy_success"]}),flush=True)
    counts={}
    for kind in ["candidate","control"]:
        for mode in ["all","natural"]:
            sub=[c for c in cases if c["kind"]==kind and (mode=="all" or c["natural_prompt_matches_injection"])]
            counts[kind+"_"+mode]={"tested":len(sub),"copy_success":sum(c["trimmed_copy_success"] for c in sub)}
    summary["behavior_counts"]=counts
    summary["behavior_config"]={"prompt":PROMPT,"seed":42,"generation":"greedy","max_new_tokens":24,
        "hidden_axes":["hidden_state_index","target_or_last_position","residual_dimension"],
        "selection":"known seeds, cluster representatives and seeded samples from rank tails; controls from middle norm half plus five known words"}
    write_json("behavior.json",cases)
    write_json("summary.json",summary)
    np.savez_compressed(OUT/"selected_hidden_states.npz",**arrays)
    print(json.dumps(counts),flush=True)
    for name in ["behavior_partial.json","selected_hidden_states_partial.npz"]:
        (OUT/name).unlink(missing_ok=True)
    stage("complete",tested=len(cases))
    faulthandler.cancel_dump_traceback_later()

if __name__=="__main__":
    main()
