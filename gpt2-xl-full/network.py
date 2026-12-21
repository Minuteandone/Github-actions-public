"""Exact GPT-2 XL configuration and CPU-friendly, all-parameter SGD."""

import math
import time

import torch
from transformers import GPT2Config, GPT2LMHeadModel, DynamicCache

from data import CONTEXT, EOT, VOCAB

PARAMETERS=1_557_611_200


def architecture():
    return GPT2Config(n_positions=CONTEXT,n_ctx=CONTEXT,n_embd=1600,n_head=25,n_layer=48,
                      n_inner=6400,activation_function='gelu_new',resid_pdrop=0.1,
                      embd_pdrop=0.1,attn_pdrop=0.1,layer_norm_epsilon=1e-5,
                      initializer_range=0.02,vocab_size=VOCAB,bos_token_id=EOT,
                      eos_token_id=EOT,tie_word_embeddings=True,use_cache=True,
                      attn_implementation='sdpa')


def new_xl(seed,device='cpu'):
    torch.manual_seed(seed)
    # No from_pretrained call. Only the tokenizer comes from the XL release.
    net=GPT2LMHeadModel(architecture())
    assert sum(p.numel() for p in net.parameters())==PARAMETERS
    assert len(net.transformer.h)==48
    assert all(p.requires_grad for p in net.parameters())
    net.to(device)
    assert net.lm_head.weight is net.transformer.wte.weight
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return net


class BackwardSGD:
    """One minibatch per update. Free each gradient as soon as it is complete.

    A parameter's hook runs after all uses of that parameter have contributed.
    No momentum copies. Norm clipping is per tensor, never per token.
    """
    def __init__(self,net,lr=0.002,max_norm=1.0):
        self.lr=lr
        self.limit=max_norm
        self.names={id(p):n for n,p in net.named_parameters()}
        self.hooks=[p.register_post_accumulate_grad_hook(self._apply) for p in net.parameters()]
        self.updated={}

    @torch.no_grad()
    def _apply(self,p):
        g=p.grad
        name=self.names[id(p)]
        if name in self.updated or g is None:
            raise RuntimeError('Unexpected gradient for '+name)
        norm=g.norm().item()
        if not math.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient for '+name)
        self.updated[name]=norm
        step=self.lr*min(1.0,self.limit/max(norm,1e-30))
        p.add_(g,alpha=-step)
        p.grad=None

    def backward(self,loss):
        self.updated.clear()
        nll=loss.detach().item()
        if not math.isfinite(nll):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        if set(self.updated)!=set(self.names.values()):
            raise RuntimeError('Some tensors never received a gradient')
        layers={int(k.split('.')[2]) for k,v in self.updated.items()
                if v>0 and k.startswith('transformer.h.')}
        return dict(loss_nats=nll,tensors=len(self.updated),layers_with_grad=len(layers),
                    tensors_with_grad=sum(v>0 for v in self.updated.values()),
                    max_tensor_grad_norm=max(self.updated.values()))

    def close(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def short_loss(net,prefixes,counts):
    # An exact grouped objective for THIS choice of context, not the usual
    # 1024-token loss. No dropout. Each row sees a one-token input at position 0.
    logits=net(prefixes[:,None],use_cache=False).logits[:,0,:]
    total=counts.sum(dtype=torch.float64)
    return -torch.sum(logits.log_softmax(-1)*counts)/total


def sequence_loss(net,x,y):
    logits=net(x,use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten())


def timed_step(net,opt,x,y,kind='causal'):
    started=time.perf_counter()
    net.train()
    if kind=='grouped':
        # Turn off dropout but retain checkpointing. Repeated identical inputs
        # can then share a logit vector without changing the grouped loss.
        dropouts=[(m,m.p) for m in net.modules() if isinstance(m,torch.nn.Dropout)]
        try:
            for m,_ in dropouts:
                m.p=0.0
            cost=short_loss(net,x,y)
            result=opt.backward(cost)
        finally:
            for m,p in dropouts:
                m.p=p
        result['targets']=int(y.sum(dtype=torch.float64).item())
        result['condition_length']=1
    else:
        result=opt.backward(sequence_loss(net,x,y))
        result['targets']=int(y.numel())
        result['condition_length']=int(x.shape[1])
    result['kind']=kind
    result['seconds']=time.perf_counter()-started
    return result


@torch.inference_mode()
def sample(net,n,length,seed,top_k=40,temp=0.8,device='cpu'):
    """Fixed-length rows, exactly as in the previous lineage experiment."""
    net.eval()
    if not 0 < length <= net.config.n_positions or not (temp>0 and 0<top_k<=net.config.vocab_size):
        raise ValueError('Invalid context or decoding settings')
    rng=torch.Generator(device=device).manual_seed(seed)
    ids=torch.full((n,1),net.config.bos_token_id,device=device,dtype=torch.long)
    past=DynamicCache()
    chunks=[]
    for _ in range(length):
        out=net(ids,past_key_values=past,use_cache=True)
        past=out.past_key_values
        scores,mapping=out.logits[:,-1,:].topk(top_k)
        i=torch.multinomial((scores/temp).softmax(-1),1,generator=rng)
        ids=mapping.gather(1,i)
        chunks.append(ids)
    return torch.cat(chunks,dim=1).cpu().numpy().astype('<u2')
