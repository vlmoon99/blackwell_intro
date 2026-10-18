"""Lesson 23: sampling, one function per idea. Every function takes the logits of the next token ([vocab],
FP32) and returns new logits; tokens that are ruled out get -inf. `sample` turns logits into a token.

All of "decoding strategy" is here: the model gives one number per token, and these few lines decide
which token you see. Constrained decoding (JSON mode, tool calls) is the same trick as top-k: mask the
tokens that would break the format.
"""
import torch

NEG = float("-inf")


def temperature(logits, t):
    """t < 1 sharpens (more confident), t > 1 flattens (more random). t -> 0 is greedy (→ 06.04: softmax(z/t))."""
    return logits / t


def top_k(logits, k):
    """Keep only the k most likely tokens."""
    kth = logits.topk(k).values[-1]
    return logits.masked_fill(logits < kth, NEG)


def top_p(logits, p):
    """Nucleus: keep the smallest set of tokens whose probabilities add up to at least p."""
    sorted_l, idx = logits.sort(descending=True)
    cum = sorted_l.softmax(-1).cumsum(-1)
    drop = cum - sorted_l.softmax(-1) >= p          # tokens entirely past the p mark
    return logits.masked_fill(torch.zeros_like(drop).scatter(0, idx, drop), NEG)   # back to vocabulary order


def min_p(logits, p):
    """Keep tokens with probability >= p x (probability of the top token). Adapts to how confident the model is."""
    probs = logits.softmax(-1)
    return logits.masked_fill(probs < p * probs.max(), NEG)


def repetition_penalty(logits, history, penalty):
    """Make already-generated tokens less likely: divide positive logits by `penalty`, multiply negative ones."""
    if not history:
        return logits
    h = torch.tensor(sorted(set(history)), device=logits.device)
    l = logits[h]
    logits = logits.clone()
    logits[h] = torch.where(l > 0, l / penalty, l * penalty)
    return logits


def allow_only(logits, token_ids):
    """Constrained decoding in one line: everything not allowed gets -inf."""
    mask = torch.full_like(logits, NEG)
    mask[torch.as_tensor(token_ids, device=logits.device)] = 0
    return logits + mask


def sample(logits, generator=None):
    if torch.isinf(logits).all():
        raise ValueError("every token was ruled out")
    return int(torch.multinomial(logits.softmax(-1), 1, generator=generator))


def make_sampler(t=1.0, k=None, p=None, minp=None, rep=None, seed=0):
    """A sampler for engine.generate(..., sampler=...). t=0 means greedy."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def pick(logits, history):
        if rep:
            logits = repetition_penalty(logits, history, rep)
        if t == 0:
            return int(logits.argmax())
        logits = temperature(logits, t)
        if k:
            logits = top_k(logits, k)
        if p:
            logits = top_p(logits, p)
        if minp:
            logits = min_p(logits, minp)
        return sample(logits, g)
    return pick


def stats(logits):
    """Entropy (nats) of the resulting distribution, and how many tokens can still be picked."""
    probs = logits.softmax(-1)
    nz = probs > 0
    ent = max(0.0, -(probs[nz] * probs[nz].log()).sum().item())   # max(): no "-0.00" for greedy
    return ent, int(nz.sum())
