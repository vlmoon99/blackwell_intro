"""Lesson 24: attention kernels for Qwen3-8B shapes (32 query heads, 8 KV heads, head_dim 128).

Imported by check.py (correctness) and run.py (timings). Four ways to compute attention:
  naive_attention     PyTorch, materializes the full score matrix S = Q Kᵀ
  flash_prefill       Triton, FlashAttention-style: tiles over K/V with an online softmax, S never hits memory
  flash_decode        Triton, one new token vs a long KV cache, split over the context ("flash decoding")
  the same decode kernel reading K/V through a page table (paged KV cache, vLLM's PagedAttention idea)
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


# ---------------------------------------------------------------------------------------------------- naive
def naive_attention(q, k, v, causal=True):
    """q [B, Hq, T, D], k/v [B, Hkv, S, D]. Writes the whole [B, Hq, T, S] score matrix to memory (FP32)."""
    g = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)          # GQA: each KV head serves g query heads
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        T, S = q.shape[2], k.shape[2]
        mask = torch.ones(T, S, dtype=torch.bool, device=q.device).tril(S - T)   # query i sees keys <= i + (S - T)
        s = s.masked_fill(~mask, float("-inf"))
    return (s.softmax(-1) @ v.float()).to(q.dtype)


# ---------------------------------------------------------------------------------------------------- prefill
@triton.jit
def _flash_prefill_kernel(Q, K, V, O, sm_scale, T, HQ,
                          sqb, sqh, sqt, skb, skh, skt, sob, soh, sot,
                          GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, hq = bh // HQ, bh % HQ
    hk = hq // GROUP                                       # GQA: the KV head this query head reads
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)           # query rows of this program
    rd = tl.arange(0, D)
    q = tl.load(Q + b * sqb + hq * sqh + rm[:, None] * sqt + rd[None, :], mask=rm[:, None] < T, other=0.0)

    m = tl.full([BLOCK_M], float("-inf"), tl.float32)      # running max of the scores, per row
    l = tl.zeros([BLOCK_M], tl.float32)                    # running sum of exp(score - m), per row
    acc = tl.zeros([BLOCK_M, D], tl.float32)               # running (unnormalized) output
    qk_scale = sm_scale * 1.4426950408889634               # work in base 2: exp(x) = exp2(x * log2 e)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)              # causal: keys after the last row are never needed
    for n0 in range(0, hi, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        kv_mask = rn[:, None] < T
        k = tl.load(K + b * skb + hk * skh + rn[:, None] * skt + rd[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale              # [BLOCK_M, BLOCK_N] scores, in registers only
        s = tl.where((rm[:, None] >= rn[None, :]) & (rn[None, :] < T), s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        alpha = tl.exp2(m - m_new)                         # rescale what we had: old max -> new max
        p = tl.exp2(s - m_new[:, None])
        l = l * alpha + tl.sum(p, 1)
        v = tl.load(V + b * skb + hk * skh + rn[:, None] * skt + rd[None, :], mask=kv_mask, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    out = acc / l[:, None]
    tl.store(O + b * sob + hq * soh + rm[:, None] * sot + rd[None, :], out.to(O.dtype.element_ty), mask=rm[:, None] < T)


def flash_prefill(q, k, v, block_m=64, block_n=64, num_warps=4, num_stages=2):
    """Causal self-attention over a prompt: q [B, Hq, T, D], k/v [B, Hkv, T, D] (contiguous)."""
    B, HQ, T, D = q.shape
    o = torch.empty_like(q)
    grid = (triton.cdiv(T, block_m), B * HQ)
    _flash_prefill_kernel[grid](q, k, v, o, 1.0 / math.sqrt(D), T, HQ,
                                q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                                o.stride(0), o.stride(1), o.stride(2),
                                GROUP=HQ // k.shape[1], D=D, BLOCK_M=block_m, BLOCK_N=block_n,
                                num_warps=num_warps, num_stages=num_stages)
    return o


# ---------------------------------------------------------------------------------------------------- decode
@triton.jit
def _decode_split_kernel(Q, K, V, BT, LENS, MID_O, MID_LSE, sm_scale, split_len,
                         sqb, sqh, sbt, s_tok, s_head, smo_b, smo_h, smo_s, sml_b, sml_h,
                         GROUP: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                         PAGE: tl.constexpr, BLOCK_N: tl.constexpr):
    """One program = one (sequence, KV head, slice of the context). It handles all GROUP query heads that share
    this KV head at once (GQA), so each K/V byte is read once and used GROUP times.
    K/V live in a pool of pages [num_pages, PAGE, Hkv, D]; BT[b, i] says which page holds tokens i*PAGE...
    A contiguous cache is the special case PAGE = max length, one page per sequence."""
    b, hk, sp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    L = tl.load(LENS + b)
    start = sp * split_len
    end = tl.minimum(start + split_len, L)
    g = tl.arange(0, GP)                                   # query heads of this group, padded to >= 16 for tl.dot
    rd = tl.arange(0, D)
    hq = hk * GROUP + g
    q = tl.load(Q + b * sqb + hq[:, None] * sqh + rd[None, :], mask=g[:, None] < GROUP, other=0.0)
    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    for n0 in range(start, end, BLOCK_N):
        pos = n0 + tl.arange(0, BLOCK_N)
        valid = pos < end
        page = tl.load(BT + b * sbt + pos // PAGE, mask=valid, other=0)      # page table lookup, per token
        row = page.to(tl.int64) * PAGE + pos % PAGE                             # token slot in the pool
        k = tl.load(K + row[:, None] * s_tok + hk * s_head + rd[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(s - m_new[:, None])
        l = l * alpha + tl.sum(p, 1)
        v = tl.load(V + row[:, None] * s_tok + hk * s_head + rd[None, :], mask=valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
    has = l > 0                                            # an empty slice (past the end) contributes nothing
    o = acc / tl.where(has, l, 1.0)[:, None]
    lse = tl.where(has, m + tl.log2(tl.where(has, l, 1.0)), float("-inf"))    # log2-sum-exp2 of this slice
    gm = g < GROUP
    tl.store(MID_O + b * smo_b + hq[:, None] * smo_h + sp * smo_s + rd[None, :], o, mask=gm[:, None])
    tl.store(MID_LSE + b * sml_b + hq * sml_h + sp, lse, mask=gm)


@triton.jit
def _decode_reduce_kernel(MID_O, MID_LSE, O, n_splits, smo_b, smo_h, smo_s, sml_b, sml_h, sob, soh,
                          D: tl.constexpr, SP: tl.constexpr):
    """Combine the slices: out = Σ_s 2^(lse_s − max) · o_s / Σ_s 2^(lse_s − max). The online softmax, one level up."""
    b, h = tl.program_id(0), tl.program_id(1)
    s = tl.arange(0, SP)
    rd = tl.arange(0, D)
    lse = tl.load(MID_LSE + b * sml_b + h * sml_h + s, mask=s < n_splits, other=float("-inf"))
    w = tl.exp2(lse - tl.max(lse, 0))
    o = tl.load(MID_O + b * smo_b + h * smo_h + s[:, None] * smo_s + rd[None, :], mask=s[:, None] < n_splits, other=0.0)
    out = tl.sum(o * w[:, None], 0) / tl.sum(w, 0)
    tl.store(O + b * sob + h * soh + rd, out.to(O.dtype.element_ty))


def flash_decode(q, k_pool, v_pool, block_table, lens, page, max_len, n_splits=None, block_n=64, num_warps=4, num_stages=2):
    """q [B, Hq, D] (one new token per sequence). k_pool/v_pool [num_pages, page, Hkv, D].
    block_table [B, max_pages] int32, lens [B] int32 on the GPU. max_len: the longest length, as a Python int
    (an engine knows it on the CPU; reading it from `lens` would force a GPU->CPU sync on every call).
    Returns [B, Hq, D]."""
    B, HQ, D = q.shape
    HKV = k_pool.shape[2]
    group = HQ // HKV
    if n_splits is None:   # enough programs to fill the GPU (48 SMs on GB10) even at batch 1
        n_splits = max(1, min(64, triton.cdiv(2 * 48, B * HKV), triton.cdiv(max_len, 256)))
    split_len = triton.cdiv(triton.cdiv(max_len, n_splits), block_n) * block_n
    n_splits = triton.cdiv(max_len, split_len)
    mid_o = torch.empty(B, HQ, n_splits, D, device=q.device, dtype=torch.float32)
    mid_lse = torch.empty(B, HQ, n_splits, device=q.device, dtype=torch.float32)
    kf, vf = k_pool.view(-1, HKV, D), v_pool.view(-1, HKV, D)
    _decode_split_kernel[(B, HKV, n_splits)](
        q, kf, vf, block_table, lens, mid_o, mid_lse, 1.0 / math.sqrt(D), split_len,
        q.stride(0), q.stride(1), block_table.stride(0), kf.stride(0), kf.stride(1),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_lse.stride(0), mid_lse.stride(1),
        GROUP=group, GP=max(16, triton.next_power_of_2(group)), D=D, PAGE=page, BLOCK_N=block_n,
        num_warps=num_warps, num_stages=num_stages)
    o = torch.empty_like(q)
    _decode_reduce_kernel[(B, HQ)](mid_o, mid_lse, o, n_splits, mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
                                   mid_lse.stride(0), mid_lse.stride(1), o.stride(0), o.stride(1),
                                   D=D, SP=triton.next_power_of_2(n_splits))
    return o


# ---------------------------------------------------------------------------------------------------- KV layouts
def contiguous_cache(k, v):
    """k/v [B, S, Hkv, D] -> a 'pool' with one page per sequence, so flash_decode reads it directly."""
    B, S = k.shape[:2]
    bt = torch.arange(B, device=k.device, dtype=torch.int32)[:, None]
    return k, v, bt, S


def paged_cache(k, v, lens, page=16, shuffle=True, seed=0):
    """Copy a contiguous cache into a pool of fixed-size pages, scattered in random order (like a real allocator
    after many requests came and went). Only ceil(len / page) pages per sequence are used."""
    B, S, HKV, D = k.shape
    n_pages = [triton.cdiv(int(n), page) for n in lens.tolist()]
    total = sum(n_pages)
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(seed)) if shuffle else torch.arange(total)
    kp = torch.empty(total, page, HKV, D, device=k.device, dtype=k.dtype)
    vp = torch.empty_like(kp)
    bt = torch.zeros(B, max(n_pages), device=k.device, dtype=torch.int32)
    i = 0
    for b, n in enumerate(n_pages):
        pages = perm[i:i + n].to(k.device)
        i += n
        bt[b, :n] = pages.to(torch.int32)
        L = int(lens[b])
        pad = n * page - L
        kb = torch.nn.functional.pad(k[b, :L], (0, 0, 0, 0, 0, pad)).view(n, page, HKV, D)
        vb = torch.nn.functional.pad(v[b, :L], (0, 0, 0, 0, 0, pad)).view(n, page, HKV, D)
        kp[pages], vp[pages] = kb, vb
    return kp, vp, bt, page
