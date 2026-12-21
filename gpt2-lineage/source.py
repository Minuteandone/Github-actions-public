"""Generation zero is the official released GPT-2 XL top-40 output archive."""
import hashlib
import json
from pathlib import Path
import random
import time
import urllib.request

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

URL = "https://openaipublic.blob.core.windows.net/gpt-2/output-dataset/v1/xl-1542M-k40.test.jsonl"
SHA256 = "6f7eb3b57b3a6c3873fe6954cf55bd2728e5a32bd7534829312d0aae1a3dc1d3"


WEB_URL = URL.rsplit("/", 1)[0] + "/webtext.test.jsonl"
WEB_SHA256 = "934921a11915ffee16ecba791777dafa66cea5fe9cd2ecceb9776a41b1717f4c"


def archive(path, url=URL, digest=SHA256):
    path = Path(path)
    if not path.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    data = response.read(16_000_000)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("Unexpected archive checksum")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Archive does not match its expected digest")
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def prepare(path, n, length, vocab, seed):
    docs = archive(path)
    random.Random(seed).shuffle(docs)
    docs = [d for d in docs if len(d["text"]) >= 6 * length]
    if len(docs) < n + 64:
        raise ValueError("Too few GPT-2 XL documents")
    # A common reversible alphabet for the whole experiment, learned on G0 only.
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=['<|lineage_start|>'], show_progress=False)
    tok.train_from_iterator((d['text'][:length] for d in docs[:n]), trainer)
    if tok.get_vocab_size() != vocab:
        raise ValueError("Insufficient text for this tokenizer")
    enc = tok.encode_batch([d["text"][:length * 6] for d in docs[:n + 64]])
    if any(len(s.ids) < length or 0 in s.ids for s in enc):
        raise ValueError("Insufficient or invalid tokens in one of the documents")
    data = torch.tensor([s.ids[:length] for s in enc], dtype=torch.long)
    return tok, data[:n].clone(), data[n:].clone(), [d['id'] for d in docs[:n + 64]]


def webtext(path, tok, length):
    texts = (d["text"] for d in archive(path, WEB_URL, WEB_SHA256))
    holdout = []
    for text in texts:
        if len(text) >= 6 * length:
            ids = tok.encode(text[:length * 6]).ids[:length]
            if len(ids) == length and 0 not in ids:
                holdout.append(ids)
                if len(holdout) == 64:
                    return torch.tensor(holdout, dtype=torch.long)
    raise ValueError("Insufficient WebText holdout")
