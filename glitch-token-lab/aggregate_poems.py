"""Aggregate poetry responses, with exact coverage and phenotype-specific statistics."""
import json, os, re
from pathlib import Path
from collections import Counter, defaultdict
root=Path(os.environ["OUTPUT_DIR"])
source=Path("glitch-token-lab/exhaustive/47569257296")
expected=set()
for p in source.glob("shard-*.jsonl"):
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        x=json.loads(line)
        if not x["forced"]["trimmed_copy_success"]: expected.add(x["id"])
assert len(expected)==5959
rows={}
for p in sorted(root.glob("poems-*.jsonl")):
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        x=json.loads(line)
        if x["id"] in rows: raise ValueError(f"Duplicate {x['id']}")
        rows[x["id"]]=x
if any(x["id"] not in expected and x["phenotype"]!="correct_control" for x in rows.values()): raise ValueError("Unexpected candidate")
groups=defaultdict(list)
for x in rows.values(): groups[x["phenotype"]].append(x)
def summarize(items,mode):
    rr=[(x,x[mode]) for x in items if x[mode] is not None]
    counts=Counter(g["poem"].strip() for x,g in rr)
    words=Counter()
    for x,g in rr:
        words.update(set(re.findall(r"[^\W\d_]+",g["poem"].casefold(),re.UNICODE)))
    return {"tested":len(rr),"distinct_poems":len(counts),"contains_quedado":sum(g["contains_quedado"] for x,g in rr),
            "contains_input":sum(bool(x["text"].strip()) and x["text"].strip().casefold() in g["poem"].casefold() for x,g in rr),
            "two_nonempty_lines":sum(g["line_count"]==2 for x,g in rr),"reached_length_limit":sum(not g["eos"] for x,g in rr),
            "top_exact_poems":counts.most_common(10),"top_words_by_document_frequency":words.most_common(40)}
summary={"expected_failure_tokens":len(expected),"tested_failure_tokens":len(set(rows)&expected),
         "missing_failure_ids":sorted(expected-set(rows)),"control_count":sum(x["phenotype"]=="correct_control" for x in rows.values()),
         "natural_status":dict(Counter(x["natural_status"] for x in rows.values())),
         "complete":expected<=set(rows) and sum(x["phenotype"]=="correct_control" for x in rows.values())==96,
         "groups":{k:{"forced":summarize(v,"forced"),"natural":summarize(v,"natural")} for k,v in sorted(groups.items())},
         "notes":["Substring matches are not semantic interpretation.","Identical greedy outputs do not imply identical meaning.","Poems capped at 48 generated tokens.","Natural prompts missing the target token ID are not counted as natural tests."]}
(root/"poetry_summary.json").write_text(json.dumps(summary,ensure_ascii=True,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k not in ("missing_failure_ids","groups")}))
if not summary["complete"]: raise SystemExit("Incomplete candidate or control coverage")
