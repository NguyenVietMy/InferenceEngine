import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from model import model_dirs, load_weights, make_caches, forward


# Measurement 1: bf16 vs f32
MODEL_DIR_1B = Path.home() / "models" / model_dirs["1b"]
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR_1B)
model_bfloat16 = AutoModelForCausalLM.from_pretrained(MODEL_DIR_1B, dtype=torch.bfloat16)
model_float32 = AutoModelForCausalLM.from_pretrained(MODEL_DIR_1B, dtype=torch.float32)

with open(Path(__file__).parent / "golden" / f"hf_greedy_1b.json") as gf:
    golden = json.load(gf)

with torch.no_grad():
    hf_logits_bfloat16 = model_bfloat16(torch.tensor(golden["prompt_ids"], dtype=torch.long).unsqueeze(0)).logits[0]
    hf_logits_float32 = model_float32(torch.tensor(golden["prompt_ids"], dtype=torch.long).unsqueeze(0)).logits[0]

print(f"logits max diff: {(hf_logits_bfloat16.float() - hf_logits_float32).abs().max().item()}")
print(f"top token at last position for bf16: {hf_logits_bfloat16[-1].argmax().item()}")
print(f"top token at last position for f32: {hf_logits_float32[-1].argmax().item()}")

# Measurement 2: ref vs HF fp32
weights, config = load_weights(MODEL_DIR_1B)
k_caches, v_caches = make_caches(len(golden["prompt_ids"]), config)
with torch.no_grad():
    logits = forward(torch.tensor(golden["prompt_ids"]), weights, config, k_caches, v_caches, 0)
print(f"ref vs HF fp32 max diff: {(logits - hf_logits_float32).abs().max().item()}")
print(f"top token at last position for ref: {logits[-1].argmax().item()}")
print(f"top token at last position for HF: {hf_logits_float32[-1].argmax().item()}")

# Measurement 3: difference between near-ties
total = torch.tensor(golden["prompt_ids"] + golden["output_ids"]).unsqueeze(0)
with torch.no_grad():
    logits_total = model_float32(total).logits[0]
p = len(golden["prompt_ids"])
n = len(golden["output_ids"])
steps = logits_total[p-1: p-1 + n]
top2 = torch.topk(steps, 2, dim=-1).values
gaps = top2[:, 0] - top2[:, 1]
print(f"min gap: {gaps.min().item()}")
print(f"at step: {gaps.argmin().item()}")
print(steps.argmax(dim=-1).tolist() == golden["output_ids"])