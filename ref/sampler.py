import torch
from torch import Tensor

"""
sampling means picking the next token randomly according to the probabilities, instead of always taking
the top one.

Sampling parameters:
- temperature
- top-k
- top-p
- u

u is the random number [0, 1) that decides which token gets picked.
Picture the ruler where every remaining tokens gets a stretch as long as its probability. u is a point
on the ruler, and the token whose segment contains u wins. u right at a split counts for the token on 
the right.

The caller supplies u, so the same (logits, temp, top_k, top_p, u) always
returns the same token.

The order of sampling is: temperature scaling -> sorting -> top-k filtering
-> top-p filtering -> softmax -> pick with u

temperature: if temp == 0, return the argmax (greedy); ties go to the lower id.
    Otherwise divide every logit by temp.

sort: best logit first; ties go to the lower id.

top-k: top_k == 0 turns it off. Otherwise keep the first top_k tokens
    (if top_k is bigger than the number of tokens, keep them all).

top-p: top_p >= 1.0 turns it off. Otherwise take the softmax of the tokens left
    after top-k, and keep the smallest group from the top whose running total
    is >= top_p. Always keep at least 1 token.

softmax: over the surviving tokens only, so their probabilities sum to 1.

pick: walk the survivors best first, adding up probabilities. Return the first
    one whose running total is > u. If rounding means none is, return the last.

Returns the original token id (its index in logits), not its position in the
sorted list.
"""
def sample(logits: Tensor, temp, top_k, top_p, u) -> int:
    if temp == 0:
        return torch.argmax(logits).item()
    scaled = logits/temp
    sorted_logits, sorted_ids = torch.sort(scaled, descending=True, stable=True)
    if top_k > 0:
        sorted_logits = sorted_logits[:top_k]
    if top_p < 1.0:
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        keep = int((cumulative < top_p).sum().item()) + 1
        sorted_logits = sorted_logits[:keep]
    probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(probs, dim=-1)
    index = int((cumulative <= u).sum().item())
    return sorted_ids[min(index, len(probs) -1)].item()


if __name__ == "__main__":
    print(sample(torch.log(torch.tensor([0.2, 0.5, 0.3])), 1, 2, 0.5, 0.9))
    print(sample(torch.log(torch.tensor([0.2, 0.5, 0.3])), 1, 2, 0.6, 0.9))
    print(sample(torch.log(torch.tensor([0.2, 0.5, 0.3])), 1, 2, 0.85, 0.9))
