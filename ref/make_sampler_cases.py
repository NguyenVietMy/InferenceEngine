import json, torch
from pathlib import Path
from golden_io import load, save
from sampler import sample

GOLDEN = Path(__file__).parent / "golden"
OUT = GOLDEN / "sampler"

real0 = load(GOLDEN / "p0" / "logits.bin")[-1]
real1 = load(GOLDEN / "p1" / "logits.bin")[-1]

ties = torch.tensor([2.0, 5.0, 5.0, 1.0, 5.0])
logit_sets = {"real0": real0, "real1": real1, "ties": ties}

for name, logits in logit_sets.items():
    save(OUT / f"{name}.bin", logits)

cases = []
def add(logits_name, temp, top_k, top_p, u):
    cases.append({"logits": logits_name, "temp": temp, "top_k": top_k, "top_p": top_p, "u": u})

# greedy
for name, logit in logit_sets.items():
    add(name, 0, 0, 1, 0.5)

# temp only
temps = [0.5, 1.0, 1.5]
us = [0.0, 0.5, 0.7, 0.9, 0.99]
for i in temps:
    for j in us:
        add("real0", i, 0, 1, j)

# top k only
ks = [1, 5, 50]
for i in ks:
    for j in us:
        add("real0", 1, i, 1, j)

# top p only
ps = [0.5, 0.9, 1e-6]
for i in ps:
    for j in us:
        add("real0", 1, 0, i, j)

# combined
us = [0.0, 0.25, 0.5, 0.75, 0.99]
real_names = ["real0", "real1"]
for i in real_names:
    for j in us:
        add(i, 0.7, 40, 0.9, j)

# ties
us = [0.0, 0.4, 0.6, 0.99]
for j in us:
    add("ties", 1, 2, 1, j)

# u at the very edges
us = [0.0, 1 - 2**(-24)]
for i in real_names:
    for j in us:
        add(i, 1, 0, 1, j)

for case in cases:
    tensor = logit_sets[case["logits"]]
    temp = case["temp"]
    top_k = case["top_k"]
    top_p = case["top_p"]
    u = case["u"]
    case["expected"] = sample(tensor, temp, top_k, top_p, u)

with open(OUT / "cases.json", "w") as f:
    json.dump(cases, f, indent=2)
