import copy
import unittest

import numpy as np
import torch
from transformers import GPT2Config,GPT2LMHeadModel

from network import architecture,PARAMETERS,BackwardSGD,timed_step,sequence_loss,sample
from prepare import contexts


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(9876)

    @staticmethod
    def toy():
        cfg=GPT2Config(vocab_size=12,n_layer=2,n_head=2,n_embd=16,n_positions=24,
                       eos_token_id=11,bos_token_id=11,attn_pdrop=0.1,
                       resid_pdrop=0.1,embd_pdrop=0.1)
        net=GPT2LMHeadModel(cfg)
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        return net

    def test_xl_dimensions(self):
        cfg=architecture()
        with torch.device('meta'):
            net=GPT2LMHeadModel(cfg)
        self.assertEqual((cfg.n_layer,cfg.n_embd,cfg.n_head,cfg.n_positions,cfg.vocab_size),
                         (48,1600,25,1024,50257))
        self.assertEqual(sum(p.numel() for p in net.parameters()),PARAMETERS)
        self.assertIs(net.lm_head.weight,net.transformer.wte.weight)

    def test_every_target(self):
        ids=np.array([2,2,5,11,11,3,2,11,0,11],dtype=np.uint16)
        a,b=contexts(ids,vocab=12,eot=11,n=3,chunk=2)
        self.assertEqual(list(a),[11,2,0])
        self.assertEqual(b[0,11],2)
        self.assertEqual(b[1,2],1)
        self.assertEqual(b[1,5],1)
        self.assertEqual(b[2,11],1)
        self.assertEqual(int(b.sum()),10)
        self.assertTrue(np.array_equal(b.sum(axis=0),np.bincount(ids,minlength=12)))

    def check(self,grouped):
        a=self.toy()
        b=copy.deepcopy(a)
        lr=0.002
        opt=BackwardSGD(a,lr)
        if grouped:
            ids=np.array([3,3,7,11,1,7,11,8,3,7,11],dtype=np.uint16)
            pp,nn=contexts(ids,vocab=12,eot=11,n=3,chunk=4)
            x=torch.tensor(pp)
            y=torch.tensor(nn,dtype=torch.float32)
            # Directly expand all training pairs with the same rare-token rule.
            prefix=[11]+[int(k) if k in pp else 11 for k in ids[:-1]]
            inputs=torch.tensor(prefix).reshape(-1,1)
            targets=torch.tensor(ids.astype('int64')).reshape(-1,1)
            b.eval()
            kind='grouped'
        else:
            x=inputs=torch.randint(0,12,(2,16))
            y=targets=torch.randint(0,12,(2,16))
            b.train()
            kind='causal'
        torch.manual_seed(584)
        ref=sequence_loss(b,inputs,targets)
        ref.backward()
        with torch.no_grad():
            for p in b.parameters():
                p.add_(p.grad,alpha=-lr*min(1,1/max(p.grad.norm().item(),1e-30)))
        torch.manual_seed(584)
        info=timed_step(a,opt,x,y,kind)
        self.assertAlmostEqual(info['loss_nats'],ref.item(),5)
        self.assertEqual(info['layers_with_grad'],2)
        self.assertEqual(info['targets'],targets.numel())
        self.assertTrue(all(p.grad is None for p in a.parameters()))
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q,atol=3e-7,rtol=2e-5)
        opt.close()

    def test_grouped_matches_explicit_short_examples(self):
        self.check(True)

    def test_in_backward_matches_separate_step(self):
        self.check(False)

    def test_generation(self):
        net=self.toy()
        a=sample(net,3,9,777,top_k=5)
        b=sample(net,3,9,777,top_k=5)
        self.assertEqual(a.shape,(3,9))
        self.assertTrue(np.array_equal(a,b))


if __name__=='__main__':
    unittest.main()
