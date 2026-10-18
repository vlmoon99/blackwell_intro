"""Lesson 27: speculative decoding on top of lesson 23's engine.

    from spec import spec_greedy, spec_sample, ngram_greedy, plain_greedy
    out, st = spec_greedy(target, draft, prompt_ids, n_new=256, k=4)    # draft model proposes k, target checks
    out, st = ngram_greedy(target, prompt_ids, n_new=256, k=4)           # proposals copied from earlier text
    out, st = spec_sample(target, draft, prompt_ids, 256, k=4, t=0.8)    # sampling, same distribution as target

The trick in one line: the target model checks k proposed tokens in ONE forward pass ([cur, d1..dk] as a
chunk), which costs about the same as producing one token (decode is memory-bound, lesson 16).

KV caches never need a "rollback": positions past the accepted ones hold stale K/V, but the next forward
writes those positions before anything reads them (lesson 23's cache reads only 0..pos0+T).

Decode steps (the draft model's, and the plain baseline's) are CUDA graphs, like lesson 23, with a fix for a
lifetime bug in lesson 23's version (see graph_step). USE_GRAPH = False runs them eagerly instead.
"""
from __future__ import annotations

import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "23-inference-from-scratch"))
from engine import DEV, Qwen3  # noqa: E402,F401

USE_GRAPH = True


def eager_step(m: Qwen3, cache):
    """Same interface as a graph step: step(token, pos) -> logits [1, 1, vocab]. Slow: ~400 kernel launches."""
    def step(t: int, p: int):
        return m.forward(torch.tensor([[t]], device=DEV), cache, p)
    return step


def graph_step(m: Qwen3, cache, bucket):
    """Lesson 23's CUDA-graph decode step, with one fix. A graph stores raw GPU addresses, not Python objects:
    every tensor it reads must stay alive as long as the graph does. In lesson 23's version, the `ar` index
    tensor (used for the attention mask) was referenced only by the inner `run` function, which Python frees
    when graph_step returns. Its memory then went to the next allocation, and later replays built the mask
    from whatever was written there: correct output for one step, garbage after."""
    from engine import rms_norm
    tok = torch.zeros(1, 1, dtype=torch.long, device=DEV)
    pos = torch.full((1,), bucket - 1, dtype=torch.long, device=DEV)
    ar = torch.arange(bucket, device=DEV)

    def run():
        x = m.embed[tok]
        cos, sin = m.cos[pos][None], m.sin[pos][None]
        mask = (ar <= pos).view(1, 1, 1, bucket)
        for i, l in enumerate(m.layers):
            x = m.block(x, l, cos, sin, cache, i, pos, mask)
        return (rms_norm(x, m.norm, m.eps) @ m.lm_head.T).float()

    with torch.inference_mode():
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = run()

    def step(token_id: int, position: int):
        tok.fill_(token_id)
        pos.fill_(position)
        g.replay()
        return out
    step.keep_alive = (ar, tok, pos, g, out)   # THE FIX: everything the graph reads lives as long as `step`
    return step


def make_step(m: Qwen3, cache, bucket):
    return graph_step(m, cache, bucket) if USE_GRAPH else eager_step(m, cache)


def _sync():
    torch.cuda.synchronize()


class Stats:
    def __init__(self):
        self.rounds = self.drafted = self.accepted = self.rejected = self.target_fw = self.draft_fw = 0
        self.seconds = 0.0
        self.accept_hist = []

    def as_dict(self, n_out):
        return {"rounds": self.rounds, "drafted": self.drafted, "accepted": self.accepted,
                "acceptance": self.accepted / max(1, self.drafted),
                # the alpha of the iid formula: P(draft accepted | all earlier drafts in the round accepted)
                "per-position acceptance": self.accepted / max(1, self.accepted + self.rejected),
                "tokens per target forward": n_out / max(1, self.target_fw),
                "target forwards": self.target_fw, "draft forwards": self.draft_fw,
                "seconds": self.seconds, "tok/s": n_out / max(1e-9, self.seconds)}


# --------------------------------------------------------------------------------------- plain decoding
@torch.inference_mode()
def plain_greedy(m: Qwen3, prompt: list[int], n_new: int, bucket: int | None = None):
    """Lesson 23's loop: prefill, then one decode step per token (KV cache; CUDA graph if USE_GRAPH). The baseline."""
    total = len(prompt) + n_new
    _sync()
    t0 = time.perf_counter()
    cache = m.new_cache(bucket or total + 16)
    t = int(m.forward(torch.tensor([prompt], device=DEV), cache, 0, last_only=True)[0, -1].argmax())
    out = [t]
    step = make_step(m, cache, bucket or total + 16)
    _sync()
    t_start = time.perf_counter()               # time the decode loop only (graph capture excluded)
    for p in range(len(prompt), total - 1):
        t = int(step(t, p)[0, -1].argmax())
        out.append(t)
    _sync()
    st = Stats()
    st.target_fw = n_new
    st.seconds = time.perf_counter() - t_start
    st.setup_seconds = t_start - t0
    return out, st


# --------------------------------------------------------------------------------------- the draft side
class Drafter:
    """A small model that proposes tokens, one decode step each, in its own KV cache."""

    def __init__(self, d: Qwen3, prompt: list[int], max_len: int):
        self.m = d
        self.cache = d.new_cache(max_len)
        d.forward(torch.tensor([prompt[:-1]], device=DEV), self.cache, 0)     # all but the last prompt token
        self.step = make_step(d, self.cache, max_len)

    def propose(self, cur: int, pos: int, k: int, stats: Stats, probs_t: float | None = None, gen=None):
        """Feed `cur` at `pos`, then keep feeding its own guesses. Returns k tokens (and their probabilities
        q if probs_t is set: sampled at temperature probs_t instead of greedy)."""
        toks, qs, t = [], [], cur
        for i in range(k):
            logits = self.step(t, pos + i)[0, -1]
            stats.draft_fw += 1
            if probs_t is None:
                t = int(logits.argmax())
            else:
                q = torch.softmax(logits / probs_t, -1)
                t = int(torch.multinomial(q, 1, generator=gen))
                qs.append(q)
            toks.append(t)
        return toks, qs

    def catch_up(self, tok: int, pos: int, stats: Stats):
        """All k guesses accepted: the draft never processed its own last guess. Feed it now."""
        self.step(tok, pos)
        stats.draft_fw += 1


# --------------------------------------------------------------------------------------- greedy speculation
def _verify(m: Qwen3, cache, cur: int, drafts: list[int], pos: int) -> torch.Tensor:
    """One target forward over [cur, d1..dk] at positions pos..pos+k: logits for k+1 next tokens."""
    ids = torch.tensor([[cur] + drafts], device=DEV)
    return m.forward(ids, cache, pos)[0]                        # [k+1, vocab]


@torch.inference_mode()
def _greedy_loop(m: Qwen3, prompt, n_new, k, propose, on_accept_all=None, bucket=None):
    total = len(prompt) + n_new
    max_len = bucket or total + k + 16
    st = Stats()
    _sync()
    t0 = time.perf_counter()
    cache = m.new_cache(max_len)
    m.forward(torch.tensor([prompt[:-1]], device=DEV), cache, 0)     # cache holds 0..P-1, `cur` is not fed yet
    cur, pos, out = prompt[-1], len(prompt) - 1, []
    ctx = list(prompt)                                                # everything committed so far
    while len(out) < n_new:
        drafts = propose(cur, pos, k, st, ctx)
        logits = _verify(m, cache, cur, drafts, pos)
        st.target_fw += 1
        st.rounds += 1
        g = logits.argmax(-1).tolist()                                # target's own greedy choice at each slot
        n = 0
        while n < len(drafts) and drafts[n] == g[n]:
            n += 1
        st.drafted += len(drafts)
        st.accepted += n
        st.rejected += int(n < len(drafts))
        st.accept_hist.append(n)
        new = drafts[:n] + [g[n]]                                     # accepted drafts + one token for free
        if n == len(drafts) and on_accept_all and drafts:
            on_accept_all(drafts[-1], pos + n, st)
        out += new
        ctx += new
        cur, pos = new[-1], pos + n + 1
    _sync()
    st.seconds = time.perf_counter() - t0
    return out[:n_new], st


def spec_greedy(m: Qwen3, d: Qwen3, prompt, n_new, k=4, bucket=None):
    """Draft-model speculation, greedy. Same tokens as plain greedy decoding of `m` (up to BF16 ties)."""
    max_len = bucket or len(prompt) + n_new + k + 16
    dr = Drafter(d, prompt, max_len)
    return _greedy_loop(m, prompt, n_new, k,
                        propose=lambda cur, pos, k, st, ctx: dr.propose(cur, pos, k, st)[0],
                        on_accept_all=dr.catch_up, bucket=bucket)


def ngram_propose(ctx: list[int], k: int, n_max: int = 3) -> list[int]:
    """Prompt lookup: find the most recent earlier place where the last n tokens appeared, and propose the k
    tokens that followed it there. Tries n = 3, 2, 1. No model at all: costs microseconds."""
    for n in range(n_max, 0, -1):
        if len(ctx) <= n:
            continue
        tail = ctx[-n:]
        for i in range(len(ctx) - n - 1, -1, -1):
            if ctx[i:i + n] == tail:
                cont = ctx[i + n:i + n + k]
                if cont:
                    return cont
    return []


def ngram_greedy(m: Qwen3, prompt, n_new, k=4, bucket=None):
    """Speculation without a draft model. With no match it proposes nothing: a plain one-token step."""
    return _greedy_loop(m, prompt, n_new, k, propose=lambda cur, pos, k, st, ctx: ngram_propose(ctx, k),
                        bucket=bucket)


# --------------------------------------------------------------------------------------- sampling
def accept_or_resample(p: torch.Tensor, q: torch.Tensor, x: int, gen) -> tuple[bool, int]:
    """The rule that keeps sampling exact (Leviathan et al. 2023, Chen et al. 2023):
    draft token x ~ q is accepted with probability min(1, p[x]/q[x]); if rejected, sample from
    normalize(max(0, p - q)). The result is distributed exactly as p (→ 06.04)."""
    if torch.rand(1, generator=gen, device=p.device).item() < min(1.0, (p[x] / q[x]).item()):
        return True, x
    r = (p - q).clamp(min=0)
    return False, int(torch.multinomial(r / r.sum(), 1, generator=gen))


@torch.inference_mode()
def spec_sample(m: Qwen3, d: Qwen3, prompt, n_new, k=4, t=0.8, seed=0, bucket=None):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    total = len(prompt) + n_new
    max_len = bucket or total + k + 16
    dr = Drafter(d, prompt, max_len)
    st = Stats()
    _sync()
    t0 = time.perf_counter()
    cache = m.new_cache(max_len)
    m.forward(torch.tensor([prompt[:-1]], device=DEV), cache, 0)
    cur, pos, out = prompt[-1], len(prompt) - 1, []
    while len(out) < n_new:
        drafts, qs = dr.propose(cur, pos, k, st, probs_t=t, gen=gen)
        ps = torch.softmax(_verify(m, cache, cur, drafts, pos) / t, -1)
        st.target_fw += 1
        st.rounds += 1
        new = []
        for i, x in enumerate(drafts):
            ok, tok = accept_or_resample(ps[i], qs[i], x, gen)
            new.append(tok)
            if not ok:
                break
        else:                                                   # all accepted: one more token from p for free
            new.append(int(torch.multinomial(ps[len(drafts)], 1, generator=gen)))
            dr.catch_up(drafts[-1], pos + len(drafts), st)
        n_acc = len(new) - 1
        st.drafted += len(drafts)
        st.accepted += n_acc
        st.rejected += int(n_acc < len(drafts))
        st.accept_hist.append(n_acc)
        out += new
        cur, pos = new[-1], pos + n_acc + 1
    _sync()
    st.seconds = time.perf_counter() - t0
    return out[:n_new], st


def expected_tokens(alpha: float, k: int) -> float:
    """Tokens per target forward if each draft is accepted independently with probability alpha:
    1 + alpha + alpha^2 + ... + alpha^k = (1 - alpha^(k+1)) / (1 - alpha)."""
    return k + 1 if alpha >= 1 else (1 - alpha ** (k + 1)) / (1 - alpha)


def expected_speedup(alpha: float, k: int, c: float, v: float = 1.0) -> float:
    """c = draft step time / target step time; v = verify time for k+1 tokens / target step time (~1 when
    memory-bound). Time per round: k*c + v target steps; tokens per round: expected_tokens."""
    return expected_tokens(alpha, k) / (k * c + v)
