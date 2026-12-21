"""Resume the cooler line from the exact G12 tokens. Only repetition stops this extension early."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import CONFIG, PROMPTS, summary, write_json
import measure
import model
import source


def extend(original, target):
    report, data = original/'report', original/'lineage'
    settings = json.loads((report/'settings.json').read_text())
    run = json.loads((report/'results.json').read_text())
    assert settings['commit'] == '48ce5800ac2f99740289c411bc11898b1cedc8bd'
    assert settings['architecture'] == CONFIG and tuple(settings['prompts']) == PROMPTS
    args = settings['args']
    torch.set_num_threads(args['threads'])
    length = CONFIG['length']
    tok = Tokenizer.from_file(str(data/'tokenizer.json'))
    _, initial, test, doc_ids = source.prepare(Path(args['cache'])/'xl.jsonl', args['rows'],
                                              length, CONFIG['vocab'], args['seed'])
    assert doc_ids == settings['train_doc_ids'] + settings['test_doc_ids']
    assert measure.fingerprint(initial) == run['generations'][0]['corpus_sha256']
    web = source.webtext(Path(args['cache'])/'webtext.jsonl', tok, length)
    name = "T0.8"
    parent = [r for r in run['generations'] if r['track']==name][-1]
    assert parent['generation'] == 12 and not parent['collapsed']
    rows = load_file(str(data/name/"g012.tokens.safetensors"))['output'].long()
    assert measure.fingerprint(rows) == parent['corpus_sha256']
    report_out, new_data = target/'report', target/'lineage'/name
    for d in [report_out, new_data]:
        d.mkdir(parents=True, exist_ok=False)
    settings['extension'] = dict(first=13, last_possible=18, track=name,
        run_id=os.getenv('GITHUB_RUN_ID'), commit=os.getenv('GITHUB_SHA'),
        previous_status=run['status'].copy(), rule='Two consecutive severe repetition flags')
    write_json(report_out/'settings.json', settings)
    write_json(target/'lineage'/'settings.json', settings)
    tok.save(str(target/'lineage'/'tokenizer.json'))
    run['status'][name] = 'repetition follow-up running'
    streak = 0
    for gen in range(13, 19):
        started = time.monotonic()
        parent_hash = measure.fingerprint(rows)
        seed = args['seed']+gen
        print('Training G', gen, 'on', parent_hash, flush=True)
        net, history = model.fit(rows, CONFIG, seed, args['epochs'])
        scores = measure.score(net, test, web)
        rows = model.sample(net, len(rows), length, seed+1_000_000, args['top_k'], 0.8)
        stats = measure.measure(rows)
        probes = {}
        for i, prompt in enumerate(PROMPTS):
            ids = tok.encode(prompt).ids
            out = model.sample(net, 1, length-len(ids), 392+i, args['top_k'], 0.8, ids)
            probes[prompt] = tok.decode(out[0].tolist())
        base = new_data/f'g{gen:03}'
        save_file(net.state_dict(), str(base)+'.weights.safetensors')
        save_file({'output':rows.int()}, str(base)+'.tokens.safetensors')
        texts = tok.decode_batch(rows.tolist())
        with open(str(base)+'.jsonl', 'w', encoding='utf-8') as f:
            for i, text in enumerate(texts):
                f.write(json.dumps(dict(row=i, text=text), ensure_ascii=False)+'\n')
        fail = measure.collapsed(stats)
        streak = streak+1 if fail else 0
        stats.update(track=name, generation=gen, temperature=0.8, train_seed=seed,
            sample_seed=seed+1_000_000, top_token=tok.decode([stats['top_id']]),
            samples=texts[:5], probes=probes, train_nll=history[-1], epoch_loss=history,
            below_uniform=min(scores.values())>=settings['uniform_nll'], collapsed=fail,
            parameters=sum(p.numel() for p in net.parameters()),
            parent_sha256=parent_hash, corpus_sha256=measure.fingerprint(rows),
            seconds=round(time.monotonic()-started, 2), **scores)
        run['generations'].append(stats)
        if streak == 2:
            run['status'][name] = f'repetition confirmed at G{gen}'
        elif gen == 18:
            run['status'][name] = 'follow-up limit at G18'
        print('RESULT', json.dumps({k:v for k,v in stats.items()
                     if k not in ('samples','probes','epoch_loss')}),flush=True)
        print('STORY', json.dumps(probes['Once upon a time']), flush=True)
        summary(report_out,run['generations'],run['status'],args['generations'],settings['uniform_nll'])
        md = report_out/'report.md'
        md.write_text("**Follow-up.** The original run stopped at G12 for T0.8 and G13 for T1.0. "
                      "Only the cooler line continued, with a G18 cap and the original repetition rule. "
                      "The prediction-loss stop was disabled during this follow-up.\n\n"+md.read_text())
        if streak == 2:
            break


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, default=Path('original'))
    p.add_argument('--target', type=Path, default=Path('extension'))
    opts = p.parse_args()
    extend(opts.original, opts.target)
