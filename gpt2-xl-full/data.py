"""Check and encode all six original (non-finetuned) GPT-2 XL archives."""
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer

ROOT = "https://openaipublic.blob.core.windows.net/gpt-2/output-dataset/v1/"
TOKENIZER_URL = "https://huggingface.co/openai-community/gpt2-xl/resolve/main/tokenizer.json"
TOKENIZER_SHA = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
SHARDS = {
 'xl-1542M.train.jsonl':'8cb366727da6fddd4a1cca2e9208feefa989810cfa7a4401eff8eb1e1d95eff4',
 'xl-1542M.valid.jsonl':'8140ae7e0ae8edf995ed11ba980950124a9f00d781e944f794a137dd1794ede0',
 'xl-1542M.test.jsonl':'bdcbe320b6a21c9260f7869e08794f6d36dc86312ccebf33eca515f44832a02a',
 'xl-1542M-k40.train.jsonl':'0164333411e2cb8c3ad3b5eb23736b69f5aa1b4522eb5d90bd4f4e2e6f5db7fe',
 'xl-1542M-k40.valid.jsonl':'babc0f2541d9717bedbeb641a3019926daf97eebb14f61cf05cfa42052aaec35',
 'xl-1542M-k40.test.jsonl':'6f7eb3b57b3a6c3873fe6954cf55bd2728e5a32bd7534829312d0aae1a3dc1d3'
}
VOCAB, EOT, CONTEXT = 50257, 50256, 1024


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def fetch(path, url, sha):
    if path.exists() and digest(path)==sha:
        return path
    partial = path.with_suffix(path.suffix+'.partial')
    for i in range(3):
        try:
            with urlopen(url,timeout=120) as src, partial.open('wb') as dst:
                shutil.copyfileobj(src,dst,1<<20)
            if digest(partial)!=sha:
                raise ValueError('Unexpected digest for '+path.name)
            partial.replace(path)
            return path
        except (OSError, ValueError):
            if i==2:
                raise
            time.sleep(2**i)


def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.new')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def get_tokenizer(cache):
    cache.mkdir(exist_ok=True, parents=True)
    tok=Tokenizer.from_file(str(fetch(cache/'tokenizer.json',TOKENIZER_URL,TOKENIZER_SHA)))
    assert tok.get_vocab_size()==VOCAB and tok.token_to_id('<|endoftext|>')==EOT
    return tok


def prepare(cache):
    tok=get_tokenizer(cache)
    lens=[]; files=[]; reported=empty=0
    # The disk representation is a concatenation of complete documents. Each
    # has a trailing EOT. Offsets retain boundaries, even for empty records.
    with (cache/'ids.partial').open('wb') as out:
        for fname,sha in SHARDS.items():
            source=fetch(cache/fname,ROOT+fname,sha)
            first=len(lens)
            count=0; original=0; missing=0
            with source.open('rb') as f:
                while block:=list(islice(f,256)):
                    docs=[json.loads(b) for b in block]
                    encoded=tok.encode_batch([d['text'] for d in docs],add_special_tokens=False)
                    parts=[]
                    for d,e in zip(docs,encoded,strict=True):
                        original+=int(d['length'])
                        ids=e.ids
                        missing+=int(not ids)
                        count+=len(ids)
                        lens.append(len(ids)+1)
                        parts.extend(ids)
                        parts.append(EOT)
                    out.write(np.asarray(parts,dtype='<u2').tobytes())
            n=len(lens)-first
            assert n==(250000 if '.train.' in fname else 5000)
            info=dict(file=fname,sha256=sha,documents=n,begin=first,reported_tokens=original,
                      encoded_tokens=count,empty=missing)
            print('Encoded',info,flush=True)
            reported+=original; empty+=missing
            files.append(info)
    assert len(lens)==520000
    (cache/'ids.partial').replace(cache/'ids.u16')
    offsets=np.cumsum([0]+lens,dtype='<i8')
    assert 2*int(offsets[-1])==(cache/'ids.u16').stat().st_size
    np.save(cache/'offsets.npy',offsets)
    metadata=dict(shards=files,tokenizer_sha256=TOKENIZER_SHA,documents=len(lens),empty=empty,
                  reported_tokens=reported,encoded_tokens=sum(lens)-len(lens),
                  targets_including_eot=sum(lens),max_encoded_length=max(lens)-1,
                  packed_sha256=digest(cache/'ids.u16'),offsets_sha256=digest(cache/'offsets.npy'))
    write(cache/'manifest.json',metadata)
    return metadata


def load(cache):
    manifest=json.loads((cache/'manifest.json').read_text())
    assert {r['file']:r['sha256'] for r in manifest['shards']}==SHARDS
    assert manifest['tokenizer_sha256']==TOKENIZER_SHA
    assert digest(cache/'ids.u16')==manifest['packed_sha256']
    assert digest(cache/'offsets.npy')==manifest['offsets_sha256']
    data=np.memmap(cache/'ids.u16',mode='r',dtype='<u2')
    offsets=np.load(cache/'offsets.npy',allow_pickle=False)
    assert len(offsets)==520001 and offsets[0]==0 and offsets[-1]==len(data)
    assert (np.diff(offsets)>0).all() and (data[offsets[1:]-1]==EOT).all()
    return manifest,data,offsets


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'xl-cache')
    print(prepare(root))
