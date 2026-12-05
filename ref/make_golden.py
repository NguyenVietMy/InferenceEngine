from model import load_weights, forward, make_caches, model_dirs
from golden_io import save
from transformers import AutoTokenizer
from pathlib import Path
import json
import torch
import argparse

GOLDEN_DIR = Path(__file__).parent / "golden"

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=model_dirs.keys(), default="1b")
args = parser.parse_args()
model_path = model_dirs[args.model]
MODEL_DIR = Path.home() / "models" / model_path
weights, config = load_weights(MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# p0: short plain-text prompt (encode adds the begin-of-text token 128000)
p0 = torch.tensor(tokenizer.encode("The Capital of France is"), dtype=torch.long)

# p1: the S01 chat prompt
with open(GOLDEN_DIR / f"hf_greedy_{args.model}.json") as gf:
    golden = json.load(gf)
p1 = torch.tensor(golden["prompt_ids"], dtype=torch.long)

prompts = {"p0": p0, "p1": p1}

for key, ids in prompts.items():
    folder = GOLDEN_DIR / args.model / key

    # fresh caches and dump per prompt; prefill only, starting at position 0
    k_caches, v_caches = make_caches(len(ids), config)
    dump = {}
    forward(ids, weights, config, k_caches, v_caches, 0, dump)

    save(folder / "ids.bin", ids)
    for name, tensor in dump.items():
        save(folder / f"{name}.bin", tensor)

    print(f"{key}: {len(ids)} tokens, {len(dump) + 1} files -> {folder}")
