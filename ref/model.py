import torch
from safetensors import safe_open
from pathlib import Path
import json
from torch import Tensor
import math
import argparse

model_dirs = {"1b": "Llama-3.2-1B-Instruct", "3b": "Llama-3.2-3B-Instruct"}
MODEL_DIR = Path.home() / "models" / model_dirs["1b"]
def record(dump, name, value):
    if dump is not None:
        dump[name] = value

def load_weights(model_dir: Path) -> tuple[dict[str, Tensor], dict]:
    tensors = {}
    config_path = model_dir / "config.json"
    single = model_dir / "model.safetensors"
    if single.exists():
        tensor_paths = [single]
    else:
        index_path = model_dir / "model.safetensors.index.json"
        with open(index_path) as f:
            index = json.load(f)
        shard_names = sorted(set(index["weight_map"].values()))
        tensor_paths = [model_dir / name for name in shard_names]
    for tensor_path in tensor_paths:
        with safe_open(tensor_path, framework="pt") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                tensor = tensor.float()
                tensors[name] = tensor
    with open(config_path) as cf:
        config = json.load(cf)

    return tensors, config

def embed(weights: dict[str, Tensor], ids: Tensor) -> Tensor:
    table = weights["model.embed_tokens.weight"]
    return table[ids]

def rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    mean_sq = (x*x).mean(dim=-1, keepdim=True)
    size = torch.sqrt(mean_sq+eps)
    return x / size * weight

# each value is just speed in radians per position
def rope_inverse_frequency(config: dict) -> Tensor:
    rope_theta = config["rope_theta"]
    pairs = config["head_dim"] // 2
    i = torch.arange(pairs, dtype=torch.float32)
    # 1 / theta^(i/pairs), not theta^(-i/pairs): same math, but this rounds exactly like HF
    return 1.0 / (rope_theta ** (i / pairs))


def rope_llama3_scale(inv_freq: Tensor, config: dict) -> Tensor:
    high_freq_factor = config["rope_scaling"]["high_freq_factor"]
    low_freq_factor = config["rope_scaling"]["low_freq_factor"]
    factor = config["rope_scaling"]["factor"]
    old_context = config["rope_scaling"]["original_max_position_embeddings"]

    high_cutoff = old_context / high_freq_factor
    low_cutoff = old_context / low_freq_factor
    wavelengths = 2*math.pi / inv_freq

    # 3 candidate version
    slowed = inv_freq / factor
    s = (old_context / wavelengths - low_freq_factor) / (high_freq_factor - low_freq_factor)
    blended = (1 - s) * slowed + s * inv_freq

    # pick per pair
    result = torch.where(wavelengths > low_cutoff, slowed, blended)
    result = torch.where(wavelengths < high_cutoff, inv_freq, result)
    return result


def rope_tables(inv_freq: Tensor, start: int, T: int) -> tuple[Tensor, Tensor]:
    pos = torch.arange(start, start + T, dtype=torch.float32).unsqueeze(1)
    angles = pos * inv_freq
    return torch.cos(angles), torch.sin(angles)

def linear(x: Tensor, weight: Tensor) -> Tensor:
    return x @ weight.T

def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [T, heads, 64]; cos, sin: [T, 32]
    # arrow i = (number i, number i + 32)  <- rotate_half pairing, NOT neighbors
    half = x.shape[-1] // 2
    a = x[..., :half]                 # first number of each arrow  (numbers 0-31)
    b = x[..., half:]                 # second number of each arrow (numbers 32-63)
    c = cos.unsqueeze(1)              # [T, 1, 32]: same angles for every head
    s = sin.unsqueeze(1)
    return torch.cat((a * c - b * s, a * s + b * c), dim=-1)   # rotate each arrow, join back to 64

def attention(h: Tensor, weights: dict[str, Tensor], layer: int, config: dict,
              cos: Tensor, sin: Tensor, k_cache: Tensor, v_cache: Tensor, pos: int, dump: dict | None = None) -> Tensor:
    # h: [T, 2048] (already RMSNorm-ed); cos, sin: [T, 32] from rope_tables
    prefix = f"model.layers.{layer}.self_attn"
    T = h.shape[0]
    n_heads = config["num_attention_heads"]       # 32
    n_kv_heads = config["num_key_value_heads"]    # 8
    head_dim = config["head_dim"]                 # 64
    group = n_heads // n_kv_heads                 # 4 query heads share one key/value head

    # 1. project and split into heads
    q = linear(h, weights[f"{prefix}.q_proj.weight"]).view(T, n_heads, head_dim)
    record(dump, f"L{layer:02d}_q", q)
    k = linear(h, weights[f"{prefix}.k_proj.weight"]).view(T, n_kv_heads, head_dim)
    record(dump, f"L{layer:02d}_k", k)
    v = linear(h, weights[f"{prefix}.v_proj.weight"]).view(T, n_kv_heads, head_dim)
    record(dump, f"L{layer:02d}_v", v)

    # 2. rotate q and k (not v)
    q = apply_rope(q, cos, sin)
    record(dump, f"L{layer:02d}_q_rope", q)
    k = apply_rope(k, cos, sin)
    record(dump, f"L{layer:02d}_k_rope", k)

    k_cache[pos: pos + T] = k
    v_cache[pos: pos + T] = v
    k = k_cache[0:pos+T]
    v = v_cache[0:pos+T]

    # 3. share key/value heads: query head h uses key/value head h // group
    k = torch.repeat_interleave(k, group, dim=1)  # [pos + T, 32, 64]
    v = torch.repeat_interleave(v, group, dim=1)  # [pos + T, 32, 64]

    # 4. heads first
    q = q.transpose(0, 1) #[32, T, 64]
    k = k.transpose(0, 1) #[32, pos + T, 64]
    v = v.transpose(0, 1) #[32, pos + T, 64]

    # 5. scores, causal mask, softmax
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)       # [32, T, T + pos]
    mask = torch.triu(torch.ones(T, pos + T, dtype=torch.bool), diagonal= pos + 1)
    scores = scores.masked_fill(mask, float("-inf"))
    attention_weights = torch.softmax(scores, dim=-1)

    # 6. mix values, join heads, output projection
    out = attention_weights @ v                                    # [32, T, 64]
    out = out.transpose(0, 1).reshape(T, -1)                       # [T, 2048]
    record(dump, f"L{layer:02d}_attn", out)
    return linear(out, weights[f"{prefix}.o_proj.weight"])

def mlp(x: Tensor, weights: dict[str, Tensor], layer: int) -> Tensor:
    prefix = f"model.layers.{layer}."
    g = linear(x, weights[prefix + "mlp.gate_proj.weight"])
    u = linear(x, weights[prefix + "mlp.up_proj.weight"])
    g = g*torch.sigmoid(g)
    m =  g * u
    f = linear(m, weights[prefix + "mlp.down_proj.weight"])
    return f

def make_caches(length: int, config: dict) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    shape = (length, config["num_key_value_heads"], config["head_dim"])
    n_layers = config["num_hidden_layers"]
    k_caches = [torch.zeros(shape) for _ in range(n_layers)]
    v_caches = [torch.zeros(shape) for _ in range(n_layers)]
    return k_caches, v_caches

def decoder_layer(x: Tensor, weights: dict[str, Tensor], layer: int, config: dict,
                  cos: Tensor, sin: Tensor, k_cache: Tensor, v_cache: Tensor, pos: int, dump: dict | None = None) -> Tensor:
    prefix = f"model.layers.{layer}."
    norm = rmsnorm(x, weights[prefix + "input_layernorm.weight"], config["rms_norm_eps"])
    record(dump, f"L{layer:02d}_attn_norm", norm)

    attn = attention(norm, weights, layer, config, cos, sin, k_cache, v_cache, pos, dump)
    h = x + attn
    record(dump, f"L{layer:02d}_attn_block", h)

    norm2 = rmsnorm(h, weights[prefix + "post_attention_layernorm.weight"], config["rms_norm_eps"])
    record(dump, f"L{layer:02d}_mlp_norm", norm2)

    mlp_out = mlp(norm2, weights, layer)
    record(dump, f"L{layer:02d}_mlp", mlp_out)

    out = h + mlp_out
    
    record(dump, f"L{layer:02d}_out", out)
    return out

def forward(ids: Tensor, weights: dict[str, Tensor], config: dict, k_caches: list[Tensor], v_caches: list[Tensor], pos: int, dump: dict | None = None) -> Tensor:
    x = embed(weights, ids)
    record(dump, "embed", x)

    T = ids.shape[0]
    eps = config["rms_norm_eps"]
    inv_freq = rope_inverse_frequency(config)
    scaled = rope_llama3_scale(inv_freq, config)
    cos,sin = rope_tables(scaled, pos, T)
    for layer in range(config["num_hidden_layers"]):
        x = decoder_layer(x, weights, layer, config, cos, sin, k_caches[layer], v_caches[layer], pos, dump)
    x = rmsnorm(x, weights["model.norm.weight"], eps)
    record(dump, "final_norm", x)

    x = linear(x, weights["model.embed_tokens.weight"])  
    record(dump, "logits", x)
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=model_dirs.keys(), default="1b")
    args = parser.parse_args()
    model_path = model_dirs[args.model]
    MODEL_DIR = Path.home() / "models" / model_path
    weights, config = load_weights(MODEL_DIR)

    print("\n=== weights ===")
    emb = weights["model.embed_tokens.weight"]
    norm0 = weights["model.layers.0.input_layernorm.weight"]
    print(f"embedding shape: {emb.shape}")      # expect torch.Size([128256, 2048])
    print(f"embedding dtype: {emb.dtype}")      # expect torch.float32
    print(f"layer 0 norm shape: {norm0.shape}") # expect torch.Size([2048])
    print(f"rms_norm_eps: {config['rms_norm_eps']}")  # expect 1e-05

    print("\n=== embedding ===")
    with open(Path(__file__).parent / "golden" / "hf_greedy_1b.json") as gf:
        golden = json.load(gf)
    ids = torch.tensor(golden["prompt_ids"], dtype=torch.long)
    x = embed(weights,ids)
    print(f"ids shape: {ids.shape}")
    print(f"embed shape: {x.shape}")
    print(torch.equal(x[0], weights["model.embed_tokens.weight"][ids[0]]))

    print("\n=== rmsnorm ===")
    y = rmsnorm(x, norm0, config["rms_norm_eps"])
    print(y.shape)

    ones_weight = torch.ones(2048)
    tmp = rmsnorm(x, ones_weight, config["rms_norm_eps"])
    rms = torch.sqrt((tmp * tmp).mean(dim=-1))
    print(rms)

    print("\n=== rope frequencies ===")
    inv_freq = rope_inverse_frequency(config)
    print(f"inverse frequency shape: {inv_freq.shape}")
    print(f"first: {inv_freq[0].item()}")
    print(f"last: {inv_freq[-1].item()}")

    scaled = rope_llama3_scale(inv_freq, config)
    # fast
    print(f"0-14 kept: {torch.equal(scaled[:15], inv_freq[:15])}")
    # slow
    print(f"18-31 slowed: {torch.equal(scaled[18:], inv_freq[18:] / 32)}")
    # blended
    print(f"slowed:  {inv_freq[15:18] / 32}")
    print(f"scaled:  {scaled[15:18]}")
    print(f"kept:    {inv_freq[15:18]}")

    print("\n=== rope tables ===")
    T = ids.shape[0]
    cos, sin = rope_tables(scaled, 0, T)
    print(f"cos shape: {cos.shape}, sin shape: {sin.shape}")          # [47, 32] each
    print(f"row 0 cos all 1: {torch.equal(cos[0], torch.ones(32))}")  # True
    print(f"row 0 sin all 0: {torch.equal(sin[0], torch.zeros(32))}") # True
    print(f"cos[1, 0]: {cos[1, 0].item():.4f}")                       # 0.5403

    print("\n=== layer 0 q and k ===")
    h = rmsnorm(x, norm0, config["rms_norm_eps"])                        # [47, 2048]
    q = linear(h, weights["model.layers.0.self_attn.q_proj.weight"])     # [47, 2048]
    k = linear(h, weights["model.layers.0.self_attn.k_proj.weight"])     # [47, 512]
    print(f"q shape: {q.shape}")
    print(f"k shape: {k.shape}")

    print("\n=== split into heads ===")
    n_heads = config["num_attention_heads"]       # 32
    n_kv_heads = config["num_key_value_heads"]    # 8
    head_dim = config["head_dim"]                 # 64

    q_heads = q.view(T, n_heads, head_dim)
    k_heads = k.view(T, n_kv_heads, head_dim)
    print(f"q_heads shape: {q_heads.shape}")
    print(f"k_heads shape: {k_heads.shape}")
    print(f"head 1 = numbers 64-127: {torch.equal(q_heads[:, 1, :], q[:, 64:128])}")  # True

    print("\n=== rotate q and k ===")
    q_rot = apply_rope(q_heads, cos, sin)
    k_rot = apply_rope(k_heads, cos, sin)
    print(f"q_rot shape: {q_rot.shape}")                                  # [47, 32, 64]
    print(f"k_rot shape: {k_rot.shape}")                                  # [47, 8, 64]
    print(f"position 0 unchanged: {torch.equal(q_rot[0], q_heads[0])}")   # True: angle 0
    # rotation keeps each arrow's length
    len_before = q_heads[..., :32] ** 2 + q_heads[..., 32:] ** 2
    len_after = q_rot[..., :32] ** 2 + q_rot[..., 32:] ** 2
    print(f"arrow lengths kept: {torch.allclose(len_before, len_after, atol=1e-4)}")  # True