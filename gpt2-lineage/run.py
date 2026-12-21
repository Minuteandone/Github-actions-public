"""Recursive training on a standard CPU. All test text stays out of training."""
import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
import platform
import time

from safetensors.torch import save_file
import torch
import tokenizers

import measure
import model
import source

PROMPTS = ("The frog", "In the middle of the night", "Scientists have discovered",
           "The best way to make music", "Once upon a time")
CONFIG = dict(vocab=1024, length=96, width=96, heads=3, layers=2)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def summary(out, records, state, max_gens, chance):
    write_json(out / "results.json", dict(status=state, generations=records))
    keys = ['track', 'generation', 'active', 'entropy_bits', 'top_token',
            'top_fraction', 'unique_docs', 'distinct5', 'loop_fraction',
            'train_nll', 'xl_nll', 'english_nll', 'below_uniform', 'collapsed',
            'parent_sha256', 'corpus_sha256', 'seconds']
    with (out / "metrics.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({**r, "top_token": json.dumps(r["top_token"])})
    lines = ["# GPT-2 XL · The last generation", "",
             "Each transformer starts from scratch and sees only its parent's output. "
             "G0 uses archived GPT-2 XL text. Both lines share G1 weights.", "",
             f"Uniform prediction costs {chance:.3f} nats per token. Lower loss is better. "
             "All loss values are measured before sampling. The English test uses held-out WebText.",
             "", "A line stops after two consecutive generations with severe repetition, "
             "after ten in a row at or worse than uniform prediction on both tests, "
             f"or at its time or generation limit ({max_gens}). Limits do not prove collapse.", ""]
    for name, status in state.items():
        group = [r for r in records if r['track'] in ('seed', name)]
        lines += [f"## {name} · {status}", "",
                  "| Gen | Active tokens | Most common | Distinct 5-grams | Loopy rows | Train loss | WebText loss |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for r in group:
            tr, en = (f"{r[k]:.3f}" if k in r else "—" for k in ("train_nll", "english_nll"))
            lines.append(f"| {r['generation']} | {r['active']} | {r['top_fraction']:.1%} | "
                         f"{r['distinct5']:.1%} | {r['loop_fraction']:.1%} | {tr} | {en} |")
        lines += ["", "### Same prompt each time · The frog", "",
                  "Unfiltered model continuations. This prompt never enters the training data.", ""]
        for r in group[1:]:
            sample = html.escape(r['probes'][PROMPTS[0]].replace('\n', ' ↵ ')[:220])
            lines.append(f"- **G{r['generation']}** <code>{sample}</code>")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(args):
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    length = CONFIG['length']
    out = Path(args.out)
    report = out / "report"
    data = out / "lineage"
    for folder in (report, data):
        folder.mkdir(exist_ok=True, parents=True)
    if (report / "results.json").exists():
        raise FileExistsError("Use a new output directory to keep runs separate.")
    tok, seed_rows, test, ids = source.prepare(Path(args.cache) / "xl.jsonl",
                                             args.rows, length, CONFIG["vocab"], args.seed)
    human = source.webtext(Path(args.cache) / "webtext.jsonl", tok, length)
    tok.save(str(data / "tokenizer.json"))
    chance = math.log(CONFIG['vocab'])
    settings = dict(args=vars(args), architecture=CONFIG, seed_url=source.URL,
                    seed_sha256=source.SHA256, web_url=source.WEB_URL,
                    web_sha256=source.WEB_SHA256, train_doc_ids=ids[:args.rows],
                    test_doc_ids=ids[args.rows:], commit=os.getenv('GITHUB_SHA'),
                    run_id=os.getenv('GITHUB_RUN_ID'), torch=torch.__version__,
                    python=platform.python_version(), tokenizers=tokenizers.__version__,
                    uniform_nll=chance, prompts=PROMPTS)
    write_json(report / "settings.json", settings)
    write_json(data / "settings.json", settings)
    save_file({'output': seed_rows.int()}, str(data / 'g000.safetensors'))
    root = measure.measure(seed_rows)
    root.update(track="seed", generation=0, top_token=tok.decode([root["top_id"]]),
                corpus_sha256=measure.fingerprint(seed_rows))
    records = [root]
    temps = {"T1.0": 1.0, "T0.8": 0.8}
    parents = {k: seed_rows for k in temps}
    hashes = {k: root['corpus_sha256'] for k in temps}
    streak = {k: 0 for k in temps}
    failures = {k: 0 for k in temps}
    state = {k: "running" for k in temps}
    print("Verified GPT-2 XL archive. G0 metrics", json.dumps(root), flush=True)
    summary(report, records, state, args.generations, chance)
    for gen in range(1, args.generations + 1):
        if not parents:
            break
        for name in list(parents):
            if time.monotonic() - start >= args.minutes * 60:
                state[name] = "time limit"
                del parents[name]
                continue
            t = time.monotonic()
            train_seed = args.seed + gen
            sample_seed = args.seed + 1_000_000 + gen
            parent = parents[name]
            assert measure.fingerprint(parent) == hashes[name]
            if gen == 1 and name != next(iter(temps)):
                # G1 is the same student, sampled at two different temperatures.
                if hashes[name] != root['corpus_sha256']:
                    raise RuntimeError("The two tracks must have the same G0")
            else:
                print(f"Training {name} G{gen} on {parent.numel():,} tokens", flush=True)
                net, losses = model.fit(parent, CONFIG, train_seed, args.epochs)
                scores = measure.score(net, test, human)
            rows = model.sample(net, args.rows, length, sample_seed, args.top_k, temps[name])
            stats = measure.measure(rows)
            probes = {}
            for i, p in enumerate(PROMPTS):
                prefix = tok.encode(p).ids
                result = model.sample(net, 1, length-len(prefix), 392 + i,
                                      args.top_k, temps[name], prefix=prefix)
                probes[p] = tok.decode(result[0].tolist())
            digest = measure.fingerprint(rows)
            d = data / name
            d.mkdir(exist_ok=True)
            base = d / f'g{gen:03}'
            save_file(net.state_dict(), str(base) + '.weights.safetensors')
            save_file({'output': rows.int()}, str(base) + '.tokens.safetensors')
            texts = tok.decode_batch(rows.tolist())
            with open(str(base)+'.jsonl', 'w', encoding='utf8') as f:
                for idx, text in enumerate(texts):
                    f.write(json.dumps({'row': idx, 'text': text}, ensure_ascii=False)+'\n')
            fail = measure.collapsed(stats)
            streak[name] = streak[name] + 1 if fail else 0
            broken = min(scores.values()) >= chance
            failures[name] = failures[name] + 1 if broken else 0
            stats.update(track=name, generation=gen, temperature=temps[name],
                         train_seed=train_seed, sample_seed=sample_seed,
                         top_token=tok.decode([stats['top_id']]),
                         samples=texts[:5], probes=probes, train_nll=losses[-1],
                         epoch_loss=losses, below_uniform=broken,
                         collapsed=fail, parameters=sum(p.numel() for p in net.parameters()),
                         parent_sha256=hashes[name], corpus_sha256=digest,
                         seconds=round(time.monotonic()-t, 2), **scores)
            records.append(stats)
            parents[name], hashes[name] = rows, digest
            if streak[name] >= 2:
                state[name] = f"repetition confirmed at G{gen}"
                del parents[name]
            elif failures[name] >= 10:
                state[name] = f"10 generations at or worse than uniform on both tests by G{gen}"
                del parents[name]
            elif gen == args.generations:
                state[name] = "generation limit"
            print("RESULT", json.dumps({k:v for k,v in stats.items() if k not in
                  ('samples', 'probes', 'epoch_loss')}), flush=True)
            print("FROG", json.dumps(probes[PROMPTS[0]]), flush=True)
            summary(report, records, state, args.generations, chance)
    summary(report, records, state, args.generations, chance)
    print("Finished", state, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default="scratch-data")
    p.add_argument("--out", default="output")
    p.add_argument("--seed", type=int, default=1842)
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--generations", type=int, default=100)
    p.add_argument("--minutes", type=float, default=25)
    options = p.parse_args()
    if min(options.threads, options.epochs, options.minutes, options.generations) <= 0:
        p.error("Expected positive limits.")
    if options.rows < 128 or options.top_k < 0:
        p.error("Use at least 128 rows and a nonnegative top-k (0 for unrestricted).")
    run(options)
