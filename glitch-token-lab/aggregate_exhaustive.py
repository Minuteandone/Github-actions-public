"""Aggregate completed and partial shards, checking exact candidate coverage."""
import json, os
from pathlib import Path
from collections import Counter, defaultdict

root=Path(os.environ["OUTPUT_DIR"])
root.mkdir(parents=True,exist_ok=True)
source=Path("glitch-token-lab/census/47568595482-1/candidates.json")
expected={x["id"] for x in json.loads(source.read_text())}
assert len(expected)==6915
rows={}
duplicates=[]
for path in sorted(root.glob("shard-*.jsonl")):
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        if row["id"] in rows:
            duplicates.append(row["id"])
        rows[row["id"]]=row
if duplicates or set(rows)-expected:
    raise ValueError(f"Invalid coverage: duplicates={duplicates[:10]}, unexpected={list(set(rows)-expected)[:10]}")

def stats(items,field):
    selected=[x[field] for x in items if x[field] is not None]
    counts=Counter(x["reply"].strip() for x in selected)
    copied=sum(x["trimmed_copy_success"] for x in selected)
    return {"tested":len(selected),"copied":copied,"failed":len(selected)-copied,
            "quedado":sum(x["exact_quedado"] for x in selected),
            "distinct_responses":len(counts),"top_responses":counts.most_common(15),
            "generation_limit_reached":sum(not x["ended_with_eos"] for x in selected)}

groups=defaultdict(list)
for x in rows.values():
    sim=max(x["seed_cosines"])
    label=("ge_0.9999" if sim>=.9999 else "0.999_to_0.9999" if sim>=.999 else
           "0.995_to_0.999" if sim>=.995 else "below_0.995")
    groups[label].append(x)
    for tag in x["sources"]:
        groups["source_"+tag].append(x)
summary={"expected":len(expected),"tested_unique_ids":len(rows),"complete":set(rows)==expected,
         "missing_ids":sorted(expected-set(rows)),
         "natural_status":dict(Counter(x["natural_status"] for x in rows.values())),
         "forced":stats(list(rows.values()),"forced"),"natural":stats(list(rows.values()),"natural"),
         "groups":{k:{"members":len(v),"forced":stats(v,"forced"),"natural":stats(v,"natural")} for k,v in sorted(groups.items())},
         "notes":["Copy matching ignores outer whitespace, as in the original census.",
                  "A failed copy is not sufficient evidence of a confirmed glitch.",
                  "Natural results exist only when the target ID occurs in the ordinary prompt; forced results cover all candidate IDs.",
                  "One deterministic prompt; source groups overlap."]}
(root/"summary.json").write_text(json.dumps(summary,ensure_ascii=True,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k not in ("missing_ids","groups")},ensure_ascii=True),flush=True)
