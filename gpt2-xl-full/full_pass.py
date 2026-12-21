"""One full causal pass, optionally followed by regeneration for another student.

This path makes no grouped updates. A checkpoint contains only the current
generation's model. Clipped SGD has no optimizer history. Each dropout seed and
the shuffled order of blocks are functions of the generation and update index.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_model,load_model

from data import CONTEXT,EOT,digest,write,load
from network import BackwardSGD,new_xl,sample,timed_step


def block(ids,index,context=CONTEXT,bos=EOT):
    start=index*context
    if start<0 or start>=len(ids):
        raise IndexError(index)
    y=np.asarray(ids[start:start+context],dtype=np.int64)
    x=np.empty_like(y)
    x[0]=ids[start-1] if start else bos
    x[1:]=y[:-1]
    return torch.tensor(x).unsqueeze(0),torch.tensor(y).unsqueeze(0)


def checkpoint(net,path,params,done):
    tmp=path.with_suffix('.partial')
    save_model(net,str(tmp),metadata={'settings':json.dumps(params,sort_keys=True),
                                      'steps':str(done)})
    tmp.replace(path)


def restore(net,path,params):
    with safe_open(str(path),framework='pt') as stored:
        metadata=stored.metadata()
    if json.loads(metadata['settings'])!=params:
        raise ValueError('Checkpoint and requested run do not match')
    load_model(net,str(path),strict=True,device='cpu')
    return int(metadata['steps'])


def train(net,ids,params,path,limit=0,every=1000,device='cpu'):
    context=net.config.n_positions
    total=math.ceil(len(ids)/context)
    start=restore(net,path,params) if path.exists() else 0
    if not (0<=start<=total):
        raise ValueError('Invalid checkpoint cursor')
    end=min(total,start+limit) if limit else total
    order=np.random.default_rng(params['seed']).permutation(total)
    opt=BackwardSGD(net,params['lr'])
    try:
        for step in range(start,end):
            torch.manual_seed(params['seed']*1_000_003+step)
            x,y=block(ids,int(order[step]),context,net.config.bos_token_id)
            info=timed_step(net,opt,x.to(device),y.to(device))
            if step%100==0 or step+1==end:
                print('Long pass',step+1,'of',total,info,flush=True)
            if (step+1)%every==0 or step+1==end:
                checkpoint(net,path,params,step+1)
    finally:
        opt.close()
    return end==total


def emit(net,dir_out,count,gen,seed,batch,device):
    # New data has no original text. Each row has 1,023 generated positions
    # plus an explicit separator. Preserve sampled EOTs inside a row.
    path=dir_out/'children.u16'
    if path.exists() or (dir_out/'children.json').exists():
        raise FileExistsError('Generated data already exists')
    tmp=path.with_suffix('.partial')
    length=net.config.n_positions
    with tmp.open('wb') as f:
        for i in range(0,count,batch):
            n=min(batch,count-i)
            a=sample(net,n,length-1,seed+1_000_000+i,top_k=min(40,net.config.vocab_size),
                     temp=0.8,device=device)
            out=np.full((n,length),net.config.eos_token_id,dtype='<u2')
            out[:,:-1]=a
            out.tofile(f)
    tmp.replace(path)
    write(dir_out/'children.json',dict(sha256=digest(path),generation=gen,
        documents=count,context=length,top_k=min(40,net.config.vocab_size),
        temperature=0.8,seed=seed,batch=batch))


def corpus(cache,parent):
    if parent is None:
        manifest,ids,_=load(cache)
        return ids,1,manifest['packed_sha256']
    info=json.loads((parent/'children.json').read_text())
    path=parent/'children.u16'
    if digest(path)!=info['sha256'] or info['context']!=CONTEXT:
        raise ValueError('Unexpected generated data')
    ids=np.memmap(path,dtype='<u2',mode='r')
    if len(ids)!=info['documents']*CONTEXT or not np.all(ids[CONTEXT-1::CONTEXT]==EOT):
        raise ValueError('Missing document separators')
    return ids,info['generation']+1,info['sha256']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('xl-cache'))
    p.add_argument('--parent',type=Path,help='Use only a previous generation’s children.u16 corpus.')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--max-updates',type=int,default=0,help='Additional updates. Zero finishes this pass.')
    p.add_argument('--checkpoint-every',type=int,default=1000)
    p.add_argument('--emit-documents',type=int,default=0,help='Only emitted after a complete pass.')
    p.add_argument('--sample-batch',type=int,default=8)
    args=p.parse_args()
    if min(args.max_updates,args.emit_documents)<0 or min(args.checkpoint_every,args.sample_batch)<1:
        p.error('Invalid counts')
    ids,gen,sha=corpus(args.cache,args.parent)
    cfg=dict(seed=1842+gen,generation=gen,corpus_sha256=sha,lr=0.002,targets=len(ids))
    args.out.mkdir(parents=True,exist_ok=True)
    if args.device=='cpu':
        torch.set_num_threads(4)
    net=new_xl(cfg['seed'],args.device)
    complete=train(net,ids,cfg,args.out/'current.safetensors',args.max_updates,
                   args.checkpoint_every,args.device)
    print('Complete' if complete else 'Partial checkpoint saved')
    if args.emit_documents and complete:
        emit(net,args.out,args.emit_documents,gen,cfg['seed'],args.sample_batch,args.device)


if __name__=='__main__':
    main()
