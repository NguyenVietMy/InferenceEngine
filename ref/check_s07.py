from model import load_weights, forward, make_caches, model_dirs
from pathlib import Path
import json
import torch
import argparse

# 1. Load weights and config from MODEL_DIR
parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=model_dirs.keys(), default="1b")
args = parser.parse_args()
model_path = model_dirs[args.model]
MODEL_DIR = Path.home() / "models" / model_path
weights, config = load_weights(MODEL_DIR)

# 2. Load the fixed prompt from S01
with open(Path(__file__).parent / "golden" / f"hf_greedy_{args.model}.json") as gf:
    golden = json.load(gf)
ids = torch.tensor(golden["prompt_ids"], dtype=torch.long)

prompt_len = len(ids)
max_len = prompt_len + 50

print(f"prompt_len: {prompt_len}")
print(f"max_len: {max_len}")

k_caches, v_caches = make_caches(max_len, config)

print(f"length k caches: {len(k_caches)}")
print(f"shape: {k_caches[0].shape}")

# 3. Prefill: whole prompt at once, positions 0 .. prompt_len-1
logits = forward(ids, weights, config, k_caches, v_caches, 0)
token = logits[-1].argmax().item()
print(f"token: {token}")

output = [token]
pos = prompt_len

# 4. Decode: one token per call
while token != 128009 and len(output) < 50:
    logits = forward(torch.tensor([token]), weights, config, k_caches, v_caches, pos)

    # Self-test for the first 5 decode steps: rerun the whole sequence with no cache.
    # The cached call has seen prompt + output, so the uncached run gets exactly those tokens.
    if len(output) <= 5:
        full_ids = torch.tensor(golden["prompt_ids"] + output, dtype=torch.long)
        fresh_k, fresh_v = make_caches(len(full_ids), config)
        uncached = forward(full_ids, weights, config, fresh_k, fresh_v, 0)[-1]
        diff = (logits[0] - uncached).abs().max().item()
        print(f"step {len(output)}: cached vs uncached max diff {diff}")

    token = logits[0].argmax().item()
    output.append(token)
    pos += 1

print(f"compare output vs golden: {output == golden['output_ids']}")
print(f"len: {len(output)}")
