"""Low-width wiring check on the prepared dataset. Results are not XL experiments."""
import sys
import tempfile
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import GPT2Config,GPT2LMHeadModel
import trial


def small(seed):
    torch.manual_seed(seed)
    model=GPT2LMHeadModel(GPT2Config(n_layer=48,n_head=1,n_embd=16))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model


if __name__=='__main__':
    if len(sys.argv)==1:
        with tempfile.TemporaryDirectory() as tmp:
            for i in [1,2]:
                subprocess.run([sys.executable,'-B',__file__,str(i),tmp],check=True)
            root=Path(tmp)
            a,b=[json.loads((root/f'g{i}.json').read_text()) for i in (1,2)]
            assert b['parent_file_sha256']==a['output_file_sha256']
            assert len(a['steps'])==7 and len(b['steps'])==1
            assert a['steps'][0]['targets']==328580235
            print('Data and handoff check passed. Small test weights have been discarded.')
    else:
        with torch.device("meta"):
            count=sum(p.numel() for p in small(0).parameters())
        with patch.object(trial,'new_xl',small), patch.object(trial,'PARAMETERS',count):
            trial.run(int(sys.argv[1]),Path('xl-inputs'),Path(sys.argv[2]))
