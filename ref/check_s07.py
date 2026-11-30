from model import load_weights, forward, MODEL_DIR
from pathlib import Path
import json
import torch

# 1. Load weights and config from MODEL_DIR
weights, config = load_weights(MODEL_DIR)

# 2. Load the fixed prompt from S01
with open(Path(__file__).parent / "golden" / "hf_greedy_1b.json") as gf:
    golden = json.load(gf)
ids = torch.tensor(golden["prompt_ids"], dtype=torch.long)

prompt_len = len(ids)
max_len = prompt_len + 50

print(f"prompt_len: {prompt_len}")
print(f"max_len: {max_len}")


def make_caches(length: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    # one fresh [length, 8, 64] key cache and value cache per layer
    shape = (length, config["num_key_value_heads"], config["head_dim"])
    n_layers = config["num_hidden_layers"]
    k_caches = [torch.zeros(shape) for _ in range(n_layers)]
    v_caches = [torch.zeros(shape) for _ in range(n_layers)]
    return k_caches, v_caches


k_caches, v_caches = make_caches(max_len)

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
        fresh_k, fresh_v = make_caches(len(full_ids))
        uncached = forward(full_ids, weights, config, fresh_k, fresh_v, 0)[-1]
        diff = (logits[0] - uncached).abs().max().item()
        print(f"step {len(output)}: cached vs uncached max diff {diff}")

    token = logits[0].argmax().item()
    output.append(token)
    pos += 1

print(f"compare output vs golden: {output == golden['output_ids']}")
print(f"len: {len(output)}")
