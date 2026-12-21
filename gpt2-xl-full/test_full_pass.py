"""Mechanics tests use small weights. The production trial enforces the XL parameter count."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from full_pass import block,train,emit
from test_xl import Tests as _Tests
tiny=_Tests.toy
del _Tests


class PassTests(unittest.TestCase):
    def test_tail_and_boundaries(self):
        ids=np.array([1,2,3,11,4,4,8,9,11,11],dtype=np.uint16)
        pairs=[block(ids,i,4,11) for i in range(3)]
        xs,ys=(torch.cat(seq,dim=1)[0].tolist() for seq in zip(*pairs))
        self.assertEqual(ys,ids.tolist())
        self.assertEqual(xs,[11]+ids.tolist()[:-1])

    def test_resume_matches_uninterrupted(self):
        torch.set_num_threads(1)
        ids=np.arange(53,dtype=np.uint16)%12
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'partial.safetensors'
            cfg=dict(seed=1843,lr=0.002)
            torch.manual_seed(32)
            first=tiny()
            self.assertFalse(train(first,ids,cfg,path,limit=2))
            resumed=tiny()
            self.assertTrue(train(resumed,ids,cfg,path))
            torch.manual_seed(32)
            full=tiny()
            self.assertTrue(train(full,ids,cfg,Path(tmp)/'fit.safetensors'))
            for a,b in zip(full.parameters(),resumed.parameters()):
                self.assertTrue(torch.equal(a,b))
            with self.assertRaises(ValueError):
                train(tiny(),ids,dict(cfg,seed=1),path)
            emit(resumed,Path(tmp),5,1,123,3,'cpu')
            generated=np.fromfile(Path(tmp)/'children.u16',dtype='<u2').reshape(5,24)
            self.assertTrue((generated[:,-1]==11).all())
