# Golden dump format (S08)

Golden files hold values from the Python reference (`ref/model.py`) for the C++ tests to compare against. Each `.bin` file holds one tensor.

Regenerate them all with:

```
python ref/make_golden.py
```

The output goes to `ref/golden/` (gitignored, about 90 MB).

## Byte layout

All values are **little-endian**.

| offset | size | type | meaning |
|---|---|---|---|
| 0 | 4 | bytes | magic: ASCII `GLD1` |
| 4 | 4 | int32 | `ndim` (number of dimensions) |
| 8 | 4 × ndim | int32 | dims, outermost first |
| 8 + 4·ndim | 4 × (product of dims) | float32 | data, row-major (last dim changes fastest) |

There's no padding and no alignment. File size = 8 + 4·ndim + 4·(product of dims).

The Python writer and reader are `save` / `load` in `ref/golden_io.py`, and `ref/check_s08.py` checks that a write followed by a read is bit-exact.

## Folders

| folder | prompt | T (tokens) |
|---|---|---|
| `ref/golden/1b/p0/` | `"The Capital of France is"` (plain text, starts with begin-of-text) | 6 |
| `ref/golden/1b/p1/` | the S01 chat prompt (`prompt_ids` in `hf_greedy_1b.json`) | 47 |

Both are **prefill only**: one forward pass over the whole prompt, starting at position 0, with an empty cache.

## Files (180 per folder)

`LNN` is the layer number, zero-padded (`L00` … `L15`).

| file | shape | what it is |
|---|---|---|
| `ids.bin` | [T] | prompt token ids, **stored as float32** (exact, since every id < 2^24) |
| `embed.bin` | [T, 2048] | embedding lookup output |
| `LNN_attn_norm.bin` | [T, 2048] | RMSNorm before attention |
| `LNN_q.bin` | [T, 32, 64] | query, before RoPE |
| `LNN_k.bin` | [T, 8, 64] | key, before RoPE |
| `LNN_v.bin` | [T, 8, 64] | value (RoPE never touches v) |
| `LNN_q_rope.bin` | [T, 32, 64] | query, after RoPE |
| `LNN_k_rope.bin` | [T, 8, 64] | key, after RoPE |
| `LNN_attn.bin` | [T, 2048] | attention output, heads joined, **before** o_proj |
| `LNN_attn_block.bin` | [T, 2048] | layer input + o_proj(attention), i.e. after the residual add |
| `LNN_mlp_norm.bin` | [T, 2048] | RMSNorm before the MLP |
| `LNN_mlp.bin` | [T, 2048] | MLP output (after down_proj), before the residual add |
| `LNN_out.bin` | [T, 2048] | layer output = attn_block + mlp |
| `final_norm.bin` | [T, 2048] | final RMSNorm |
| `logits.bin` | [T, 128256] | output logits (tied to the embedding table) |

Shapes are for Llama 3.2 1B: hidden 2048, 32 query heads, 8 key/value heads, head_dim 64.

## Notes for the C++ reader (S14)

- Check the magic first and fail loudly on a mismatch.
- Read `ndim`, then the dims, then exactly product-of-dims floats. A file with leftover or missing bytes is an error.
- To use `ids.bin`, cast each float to int.
