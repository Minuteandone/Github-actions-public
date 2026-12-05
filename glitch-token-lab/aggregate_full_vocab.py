"""Check full vocabulary coverage and rank novel behavioral anomalies."""
import json,os
from collections import Counter,defaultdict
from pathlib import Path
root=Path(os.environ["OUTPUT_DIR"])
n=262144
rows={}
for p in sorted(root.glob("screen-*.jsonl")):
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        x=json.loads(line)
        i=x["id"]
        if not 0<=i<n or i in rows: raise ValueError(f"Invalid or duplicate ID: {i}")
        rows[i]=x
groups=defaultdict(Counter)
responses=Counter()
new_responses=Counter()
novel=[]
for x in rows.values():
    group="reserved" if x["reserved"] else "ordinary"
    c=groups[group]
    c["screened"]+=1
    c["natural_"+x["natural"]]+=1
    top=x["first"]["top"][0]
    e=x["expected_first"]
    i=x["id"]
    if top in (i,e): c["copy_compatible_first"]+=1
    elif top==236775 and x["after_quote"]["top"][0] in (i,e): c["copy_compatible_after_quote"]+=1
    else: c["unexpected_prefix"]+=1
    g=x["followup"]
    if g is None: continue
    c["generated_full_or_capped"]+=1
    c["generation_"+g["source"]]+=1
    if not g["ended"]: c["generation_capped"]+=1
    if g["copy"]: c["copy_success"]+=1;continue
    c["copy_failure"]+=1
    reply=g["reply"].strip()
    responses[reply]+=1
    if g["source"]=="new" and not x["reserved"]:
        new_responses[reply]+=1
        novel.append({"id":i,"text":x["text"],"reply":g["reply"],"generated_ids":g["ids"],
                      "natural":x["natural"],"first_top":top,"expected_first":e,
                      "target_rank":x["first"]["target_rank"],
                      "expected_rank":x["first"]["expected_rank"],
                      "after_quote":x["after_quote"],"ended":g["ended"]})
novel.sort(key=lambda x:(x["natural"]=="identical",x["expected_rank"] or x["target_rank"]),reverse=True)
with (root/"new_copy_failures.jsonl").open("w",encoding="utf-8") as f:
    for x in novel: f.write(json.dumps(x,ensure_ascii=True,separators=(",",":"))+"\n")
summary={"expected_model_rows":n,"screened_unique_ids":len(rows),"complete":len(rows)==n,
         "missing_ids":sorted(set(range(n))-set(rows)),
         "groups":{k:dict(v) for k,v in sorted(groups.items())},
         "new_ordinary_copy_failures":len(novel),"new_ordinary_failure_response_counts":new_responses.most_common(100),
         "all_failure_response_counts":responses.most_common(100),
         "notes":["All model embedding IDs, including reserved and special IDs, receive an injected first-token forward pass.",
                  "A copy-compatible prefix is not evidence of a successful full copy.",
                  "Prior full-copy tests are reused; new surprising prefixes receive up to 16 greedy generation tokens.",
                  "Natural prompt compatibility is checked but different natural prompts are not separately generated.",
                  "Novel copy failures are candidates rather than confirmed glitches; reserved classification is heuristic."]}
(root/"summary.json").write_text(json.dumps(summary,ensure_ascii=True,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k not in ("missing_ids","new_ordinary_failure_response_counts","all_failure_response_counts")}))
if not summary["complete"]: raise SystemExit("Incomplete coverage")
