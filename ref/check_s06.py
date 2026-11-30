from model import (load_weights, mlp, decoder_layer, rope_tables, rope_llama3_scale, 
                   rope_inverse_frequency, forward, MODEL_DIR)
from transformers import AutoModelForCausalLM
from pathlib import Path
import json
import torch

# 1. Load Hugging Face's model and the weights
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
model.eval()
weights, config = load_weights(MODEL_DIR)

# 2. Load the fixed prompt from S01
with open(Path(__file__).parent / "golden" / "hf_greedy_1b.json") as gf:
    golden = json.load(gf)
ids = torch.tensor(golden["prompt_ids"], dtype=torch.long)

# 3. Hook: when layer 0's MLP runs, save what went in and what came out
captured = {}
def save_output(module, inputs, output):
    captured["in"] = inputs[0]
    captured["out"] = output[0] if isinstance(output, tuple) else output

handle = model.model.layers[0].register_forward_hook(save_output)

with torch.no_grad():
    hf_logits = model(ids.unsqueeze(0)).logits[0]
T = ids.shape[0]
v_caches = [torch.zeros(T, 8, 64) for _ in range(config["num_hidden_layers"])]
k_caches = [torch.zeros(T, 8, 64) for _ in range(config["num_hidden_layers"])]
mine = forward(ids, weights, config, k_caches, v_caches, 0)
print(f"logits max diff: {(mine - hf_logits).abs().max().item()}")
print(f"next token: mine {mine[-1].argmax().item()}, golden {golden['output_ids'][0]}")
handle.remove()

# 4. Run Hugging Face's exact input to your mlp, compare outputs
hf_in = captured["in"][0]
hf_out = captured["out"][0]
T = hf_in.shape[0]
cos, sin = rope_tables(rope_llama3_scale(rope_inverse_frequency(config), config), 0, T)
mine = decoder_layer(hf_in, weights, 0, config, cos, sin, k_caches[0], v_caches[0], 0)
print(f"layer max diff: {(mine - hf_out).abs().max().item()}")