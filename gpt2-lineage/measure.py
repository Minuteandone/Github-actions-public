"""Corpus metrics use token IDs, without crossing any document boundary."""
from collections import Counter
import math

import torch


def measure(rows):
    seqs = rows.tolist()
    counts = Counter(token for row in seqs for token in row)
    total = rows.numel()
    grams = set()
    loops = 0
    for row in seqs:
        windows = [tuple(row[i:i+5]) for i in range(len(row)-4)]
        grams.update(windows)
        # At least half the windows in this document already occurred in it.
        loops += len(set(windows)) * 2 <= len(windows)
    entropy = -sum(x/total * math.log2(x/total) for x in counts.values())
    token, count = counts.most_common(1)[0]
    return dict(active=len(counts), entropy_bits=entropy, top_id=token,
                top_fraction=count/total, unique_docs=len(set(map(tuple, seqs))),
                distinct5=len(grams)/(len(seqs)*(rows.size(1)-4)),
                loop_fraction=loops/len(seqs))


def collapsed(m):
    return (m['top_fraction'] >= 0.30 or m['distinct5'] <= 0.10
            or m['loop_fraction'] >= 0.50)


def fingerprint(rows):
    from hashlib import sha256
    return sha256(rows.numpy().astype('<i4').tobytes()).hexdigest()


@torch.inference_mode()
def score(student, corpus, human):
    from model import loss
    return {'xl_nll': loss(student, corpus).item(),
            'english_nll': loss(student, human).item()}
