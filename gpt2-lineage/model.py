"""A small decoder-only transformer. No learned parameters cross generations."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width),
                                 nn.GELU(), nn.Linear(3 * width, width))

    def forward(self, x, cache):
        b, t, d = x.shape
        q, k, v = (z.reshape(b, t, self.heads, -1).transpose(1, 2)
                   for z in self.qkv(self.norm(x)).chunk(3, dim=-1))
        if cache is not None:
            assert t == 1
            k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=(cache is None))
        x = x + self.project(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(x), (k, v)


class Student(nn.Module):
    def __init__(self, vocab=1024, length=96, width=96, heads=3, layers=2):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(length, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.apply(self._init)

    @staticmethod
    def _init(layer):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            nn.init.normal_(layer.weight, std=0.02)
        if isinstance(layer, nn.Linear) and layer.bias is not None:
            nn.init.zeros_(layer.bias)

    def forward(self, ids, caches=None):
        start = 0 if caches is None else caches[0][0].size(2)
        pos = torch.arange(start, start + ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(pos)
        updated = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if caches is None else caches[i])
            updated.append(kv)
        return F.linear(self.norm(x), self.token.weight), updated


def loss(model, rows):
    # Token 0 only appears as the initial input. Every real token is a target.
    x = F.pad(rows[:, :-1], (1, 0), value=0)
    logits, _ = model(x)
    return F.cross_entropy(logits.flatten(0, 1), rows.flatten())


def fit(rows, config, seed, epochs=12, batch=16):
    torch.manual_seed(seed)
    student = Student(**config)
    opt = torch.optim.AdamW(student.parameters(), betas=(0.9, 0.98),
                            weight_decay=0.03, foreach=True)
    steps = epochs * math.ceil(len(rows) / batch)
    i = 0
    history = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(rows)).split(batch):
            i += 1
            warmup = min(1.0, i / (steps * 0.06))
            lr = 0.003 * warmup * (0.55 + 0.45 * math.cos(math.pi*i/steps))
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            l = loss(student, rows[idx])
            l.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += l.item() * len(idx)
        history.append(total / len(rows))
    return student.eval(), history


@torch.inference_mode()
def sample(model, count, length, seed, top_k=40, temperature=1.0, prefix=(), batch=256):
    """Generate exactly count rows. The optional prefix is evaluation-only."""
    if len(prefix) + length > model.position.num_embeddings:
        raise ValueError("Prompt + continuation exceeds the context length")
    if top_k < 0 or temperature <= 0:
        raise ValueError("Invalid decoding parameters")
    rng = torch.Generator().manual_seed(seed)
    result = []
    for base in range(0, count, batch):
        n = min(count - base, batch)
        ids = torch.tensor([[0, *prefix]], dtype=torch.long).expand(n, -1)
        cache, generated = None, []
        for _ in range(length):
            logits, cache = model(ids, cache)
            z = logits[:, -1, 1:] / temperature
            if 0 < top_k < z.size(-1):
                weights, mapping = z.topk(top_k, dim=-1)
                choice = torch.multinomial(weights.softmax(-1), 1, generator=rng)
                ids = mapping.gather(1, choice) + 1
            else:
                ids = torch.multinomial(z.softmax(-1), 1, generator=rng) + 1
            generated.append(ids)
        result.append(torch.cat(generated, dim=1))
    return torch.cat(result, dim=0)
