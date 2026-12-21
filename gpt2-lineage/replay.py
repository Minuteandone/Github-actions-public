"""Try your own prompt on a saved student, without any network requests."""
import argparse
import json
from pathlib import Path
from safetensors.torch import load_file
import torch
from tokenizers import Tokenizer
import model

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("lineage", type=Path, help="Extracted directory containing tokenizer.json")
p.add_argument("track", choices=["T1.0", "T0.8"])
p.add_argument("generation", type=int)
p.add_argument("prompt", nargs="?", default="The frog")
p.add_argument("--seed", type=int, default=392)
p.add_argument("--count", type=int, default=1)
args = p.parse_args()
settings = json.loads((args.lineage/"settings.json").read_text())
tok = Tokenizer.from_file(str(args.lineage/"tokenizer.json"))
torch.set_num_threads(settings['args']['threads'])
weights = args.lineage/args.track/f'g{args.generation:03}.weights.safetensors'
if not weights.exists():
    p.error("Choose a saved generation starting at 1.")
net = model.Student(**settings['architecture']).eval()
net.load_state_dict(load_file(str(weights)))
prefix = tok.encode(args.prompt).ids
remaining = settings['architecture']['length'] - len(prefix)
if remaining <= 0 or args.count < 1:
    p.error("Use a shorter prompt and a positive count.")
rows = model.sample(net, args.count, remaining, args.seed,
                    settings['args']['top_k'], float(args.track[1:]), prefix)
for row in rows:
    print(args.prompt + tok.decode(row.tolist()))
