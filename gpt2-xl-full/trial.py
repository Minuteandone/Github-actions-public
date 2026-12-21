"""Bounded, two-generation CPU trial. No pretrained weights and no frozen layers."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer

from data import CONTEXT, EOT, VOCAB, SHARDS, TOKENIZER_SHA, digest, write
from network import PARAMETERS, new_xl, BackwardSGD, timed_step, sample, sequence_loss

SEED=1842
LEARNING_RATE=0.002
PROBE=("The frog sat on a smooth stone beside the pond. A second frog answered from the reeds. "
       "The musicians in the village stopped playing to listen. The next morning they tried "
       "to play the same notes on their instruments. "
       "Scientists have discovered a way to count the number of stars in a small part of the sky. "
       "They compared photographs taken on different nights and wrote down the differences.")
N_ROWS,LENGTH=16,64


def peak():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,3)


def run(gen,inputs,output):
    t0=time.perf_counter()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((inputs/'manifest.json').read_text())
    assert {x['file']:x['sha256'] for x in meta['shards']}==SHARDS
    assert meta['documents']==520000 and meta['encoded_tokens']==328060235
    assert meta['packed_sha256']=='f10d3dd07f4ab4ee4eefc8d125752956e575e5c07fc786e3d3d99695d03dc103'
    assert digest(inputs/'tokenizer.json')==TOKENIZER_SHA
    tokenizer=Tokenizer.from_file(str(inputs/'tokenizer.json'))
    scratch=output/f'g{gen}.json'
    exp=dict(generation=gen,full_corpus_causal_epoch=False,seed=SEED+gen,lr=LEARNING_RATE,
             torch=torch.__version__,transformers=transformers.__version__,
             platform=platform.platform(),cpu_threads=torch.get_num_threads(),
             run_id=os.environ.get('GITHUB_RUN_ID'),commit=os.environ.get('GITHUB_SHA'),
             steps=[],probe=PROBE,uniform_nll=math.log(VOCAB))
    net=new_xl(SEED+gen)
    opt=BackwardSGD(net,LEARNING_RATE)
    exp.update(parameters=sum(p.numel() for p in net.parameters()),initial_seconds=time.perf_counter()-t0,
               parameter_tensors=len(list(net.parameters())))
    assert exp['parameters']==PARAMETERS
    print('Fresh GPT-2 XL',gen,exp['parameters'],'parameters, peak GiB',peak(),flush=True)
    if gen==1:
        write(output/'architecture.json',net.config.to_dict())
        write(output/'manifest.json',meta)
    test=torch.tensor([[EOT]+tokenizer.encode(PROBE).ids])
    @torch.inference_mode()
    def probe():
        net.eval()
        return sequence_loss(net,test[:,:-1],test[:,1:]).item()

    def record(result):
        assert result['layers_with_grad']==48 and result['tensors']==580
        exp['steps'].append(result)
        exp['peak_gib']=peak()
        print('STEP',json.dumps(result),flush=True)
        write(scratch,exp)

    exp['probe_before']=probe()
    if gen==1:
        assert digest(inputs/'train.npz')==meta['train_sha256']
        with np.load(inputs/'train.npz',allow_pickle=False) as arch:
            x=torch.from_numpy(arch['prefixes']).long()
            y=torch.from_numpy(arch['counts'].astype('float32'))
            blocks=torch.from_numpy(arch['blocks'].astype('int64'))
        assert x.shape==(1024,) and y.shape==(1024,VOCAB)
        assert y.sum(dtype=torch.float64).item()==meta['all_targets']
        assert blocks.shape==(len(SHARDS),CONTEXT+1)
        # This gradient uses each target position, with up to one preceding
        # token. It is intentionally separate from the six genuine long blocks.
        record(timed_step(net,opt,x,y,'grouped'))
        del x,y
        for block,loc in zip(blocks,meta['pilot_blocks'],strict=True):
            print('Long block',loc['file'],flush=True)
            info=timed_step(net,opt,block[None,:-1],block[None,1:])
            info.update(loc)
            record(info)
        causal=[s for s in exp['steps'] if s['kind']=='causal']
        exp['long_block_targets']=sum(s['targets'] for s in causal)
        exp['tokens_per_second']=exp['long_block_targets']/sum(s['seconds'] for s in causal)
        exp['single_pass_days_extrapolated']=meta['all_targets']/exp['tokens_per_second']/86400
    else:
        prior=json.loads((output/'g1.json').read_text())
        parent=output/'g1.npy'
        exp['parent_file_sha256']=digest(parent)
        assert prior['output_file_sha256']==exp['parent_file_sha256']
        tokens=torch.from_numpy(np.load(parent,allow_pickle=False).astype('int64'))
        assert tuple(tokens.shape)==(N_ROWS,LENGTH)
        x=torch.nn.functional.pad(tokens[:,:-1],(1,0),value=EOT)
        record(timed_step(net,opt,x,tokens))
    opt.close()
    exp['probe_after']=probe()
    write(scratch,exp)
    print('Probe loss before and after',exp['probe_before'],exp['probe_after'],flush=True)
    seed=SEED+1000000+gen
    start=time.perf_counter()
    rows=sample(net,N_ROWS,LENGTH,seed,top_k=40,temp=0.8)
    assert int(rows.max())<VOCAB
    path=output/f'g{gen}.npy'
    np.save(path,rows,allow_pickle=False)
    decoded=tokenizer.decode_batch(rows.tolist(),skip_special_tokens=False)
    write(output/f'g{gen}-samples.json',decoded)
    exp.update(output_file_sha256=digest(path),generated_tokens=int(rows.size),
               unique_generated_tokens=int(len(np.unique(rows))),peak_gib=peak(),
               sampling=dict(seed=seed,top_k=40,temperature=0.8,rows=N_ROWS,length=LENGTH),
               generation_seconds=time.perf_counter()-start,total_seconds=time.perf_counter()-t0)
    write(scratch,exp)
    print('DONE',json.dumps({k:v for k,v in exp.items() if k not in ['steps','probe']}),flush=True)
    if gen==2:
        run_summary(output)


def run_summary(output):
    a,b=(json.loads((output/f'g{n}.json').read_text()) for n in (1,2))
    m=json.loads((output/'manifest.json').read_text())
    lines=['# GPT-2 XL · Two-generation CPU trial','',
      f"Both models started from scratch with {a['parameters']:,} trainable parameters. "
      "No full-context corpus epoch was completed. This run measures feasibility and the handoff between generations.",'',
      f"- The corpus contains {m['documents']:,} records in six original XL archives. "
      f"Re-encoding yielded {m['encoded_tokens']:,} text tokens and one additional boundary target per record.",
      f"- One grouped training step used {m['all_targets']:,} targets, with one preceding token for "
      f"{m['warmup_one_token_contexts']:,} positions. Remaining positions used the start marker.",
      f"- Six long blocks used {a['long_block_targets']:,} targets with up to 1,024 tokens of context. "
      f"Throughput was {a['tokens_per_second']:.2f} tokens/s. "
      f"A single long-context pass would take roughly {a['single_pass_days_extrapolated']:.1f} days "
      'at that measured rate. This simple extrapolation excludes sampling and resets.',
      f"- G2 used only the {a['generated_tokens']:,} sampled G1 tokens as targets and started with new weights.",
      '', '| Generation | Updates | Probe loss before | After | Peak memory |', '|---|---:|---:|---:|---:|']
    for d in (a,b):
        lines.append(f"| G{d['generation']} | {len(d['steps'])} | {d['probe_before']:.3f} | "
                     f"{d['probe_after']:.3f} | {d['peak_gib']:.2f} GiB |")
    lines+=['','The probe is one fixed short English passage, scored in nats per token. It cannot establish model collapse. '
            'The attached artifact includes raw token IDs, both sets of generated text, the architecture, the data manifest and timings.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gen',type=int,choices=(1,2))
    p.add_argument('--inputs',type=Path,default=Path('xl-inputs'))
    p.add_argument('--output',type=Path,default=Path('xl-results'))
    a=p.parse_args()
    run(a.gen,a.inputs,a.output)
