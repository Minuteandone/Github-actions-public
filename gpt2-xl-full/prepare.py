"""Collect the exact target counts for the short-context warm-up and select long blocks."""
import argparse
from pathlib import Path
import shutil

import numpy as np
from data import EOT, VOCAB, CONTEXT, digest, write, get_tokenizer, load, prepare

SEED=1842
BINS=1024


def contexts(ids, vocab=VOCAB, eot=EOT, n=BINS, chunk=1_000_000):
    # Each document ends with EOT, which also conditions the first prediction.
    # Keep frequent one-token contexts. Use the start context for all others.
    freq=np.zeros(vocab,dtype=np.int64)
    for i in range(0,len(ids),chunk):
        freq+=np.bincount(ids[i:i+chunk],minlength=vocab)
    freq[eot]=-1
    words=np.argsort(-freq,kind='stable')[:n-1]
    prefixes=np.concatenate(([eot],words))
    mapping=np.zeros(vocab,dtype=np.int32)
    mapping[words]=np.arange(1,n)
    counts=np.zeros((n,vocab),dtype=np.uint32)
    prev=eot
    for i in range(0,len(ids),chunk):
        part=ids[i:i+chunk]
        ctx=np.empty_like(part)
        ctx[0]=prev
        ctx[1:]=part[:-1]
        prev=part[-1]
        np.add.at(counts,(mapping[ctx],part),1)
    assert int(counts.sum())==len(ids)
    return prefixes,counts


def pack(cache, output):
    manifest,ids,offsets=load(cache)
    output.mkdir(exist_ok=True,parents=True)
    tok=get_tokenizer(cache)
    prefixes,counts=contexts(ids)
    rng=np.random.default_rng(SEED)
    blocks=[]; locations=[]
    # The leading token is the previous input. Each remaining token is a target.
    for shard in manifest['shards']:
        a=shard['begin']
        b=a+shard['documents']
        lo,hi=int(offsets[a]),int(offsets[b])
        start=int(rng.integers(lo,hi-CONTEXT+1))
        previous=EOT if start==lo else ids[start-1]
        blocks.append(np.r_[np.uint16(previous),ids[start:start+CONTEXT]])
        locations.append(dict(file=shard['file'],first_target=start,ntargets=CONTEXT,
                              first_row=int(np.searchsorted(offsets,start,side='right')-1),
                              last_row=int(np.searchsorted(offsets,start+CONTEXT-1,side='right')-1)))
    assert np.asarray(blocks).shape==(6,1025)
    np.savez(output/'train.npz',prefixes=prefixes,counts=counts,blocks=np.asarray(blocks))
    shutil.copy2(cache/'tokenizer.json',output/'tokenizer.json')
    n=int(counts.sum())
    initial=int((ids==EOT).sum())
    fallback=int(counts[0].sum())-initial
    assert initial>=manifest['documents'] and ids[-1]==EOT
    manifest.update(pilot_blocks=locations,all_targets=n,
                    warmup_one_token_contexts=n-int(counts[0].sum()),
                    warmup_rare_backoff=fallback, warmup_start=initial,
                    warmup_prefix_count=len(prefixes), train_sha256=digest(output/'train.npz'),
                    active_tokens=int((counts.sum(0)>0).sum()), seed=SEED)
    write(output/'manifest.json',manifest)
    print('Every record accounted for.',manifest['documents'],'documents,',n,'targets,',
          n-int(counts[0].sum()),'with retained one-token history.',flush=True)
    assert tok.get_vocab_size()==VOCAB


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('xl-cache'))
    p.add_argument('--output',type=Path,default=Path('xl-inputs'))
    p.add_argument('--reuse',action='store_true')
    args=p.parse_args()
    if not args.reuse:
        prepare(args.cache)
    pack(args.cache,args.output)
