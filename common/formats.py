"""Low-precision number formats written out by hand, so nothing is magic.

NVFP4 = every value is a 4-bit float (E2M1), every block of 16 values shares
one FP8 (E4M3) scale, and the whole tensor has one FP32 scale on top.
"""
from __future__ import annotations

import torch

# All 8 non-negative values a 4-bit E2M1 float can hold (1 sign, 2 exponent, 1 mantissa bit).
# The code (0..7) of each value is its position in this list; bit 3 is the sign.
FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_BLOCK = 16


def fp4_encode(x: torch.Tensor) -> torch.Tensor:
    """Round each value to the nearest FP4 value; return 4-bit codes (uint8, 0..15)."""
    vals = FP4_VALUES.to(x.device)
    mag = x.abs().clamp(max=FP4_MAX)
    # nearest value; ties go to the smaller one here (good enough for learning)
    code = (mag.unsqueeze(-1) - vals).abs().argmin(-1).to(torch.uint8)
    sign = (x < 0).to(torch.uint8) << 3
    return code | sign


def fp4_decode(codes: torch.Tensor) -> torch.Tensor:
    vals = FP4_VALUES.to(codes.device)
    mag = vals[(codes & 0b0111).long()]
    return torch.where((codes & 0b1000) > 0, -mag, mag)


def pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    """Two 4-bit codes per byte: element 2i in the low nibble, 2i+1 in the high nibble."""
    lo, hi = codes[..., 0::2], codes[..., 1::2]
    return (lo | (hi << 4)).contiguous().view(torch.float4_e2m1fn_x2)


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    b = packed.view(torch.uint8)
    lo, hi = b & 0x0F, b >> 4
    return torch.stack([lo, hi], dim=-1).flatten(-2)


def nvfp4_quantize(x: torch.Tensor):
    """Quantize a 2-D tensor along its last dim (the K / reduction dim).

    Returns (packed_fp4 [R, C/2], block_scales_e4m3 [R, C/16], global_scale fp32).
    real value ~= fp4 * block_scale * global_scale
    """
    R, C = x.shape
    assert C % NVFP4_BLOCK == 0
    x = x.float()
    # 1) one FP32 scale for the whole tensor, chosen so block scales fit in FP8 E4M3
    global_scale = x.abs().max().clamp(min=1e-12) / (FP4_MAX * FP8_E4M3_MAX)
    blocks = x.view(R, C // NVFP4_BLOCK, NVFP4_BLOCK)
    # 2) one FP8 scale per 16 values: map the block's biggest value onto FP4's max (6)
    block_amax = blocks.abs().amax(-1)
    block_scale = (block_amax / FP4_MAX / global_scale).clamp(max=FP8_E4M3_MAX)
    block_scale_fp8 = block_scale.to(torch.float8_e4m3fn)
    # 3) divide by the (rounded!) scale and round every value to FP4
    s = (block_scale_fp8.float() * global_scale).clamp(min=1e-30).unsqueeze(-1)
    codes = fp4_encode(blocks / s).view(R, C)
    return pack_fp4(codes), block_scale_fp8, global_scale


def nvfp4_dequantize(packed, block_scale_fp8, global_scale) -> torch.Tensor:
    vals = fp4_decode(unpack_fp4(packed))
    R, C = vals.shape
    s = block_scale_fp8.float().unsqueeze(-1) * global_scale
    return (vals.view(R, C // NVFP4_BLOCK, NVFP4_BLOCK) * s).view(R, C)


def to_blocked(scales: torch.Tensor) -> torch.Tensor:
    """Rearrange a [rows, cols] scale matrix into the tiled layout the tensor cores read
    (128 rows x 4 cols per tile, interleaved 32x16). cuBLAS requires this 'swizzled' layout."""
    rows, cols = scales.shape
    pr, pc = -(-rows // 128) * 128, -(-cols // 4) * 4
    padded = torch.zeros(pr, pc, dtype=scales.dtype, device=scales.device)
    padded[:rows, :cols] = scales
    blocks = padded.view(pr // 128, 128, pc // 4, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def nvfp4_matmul(a_q, b_q, out_dtype=torch.bfloat16):
    """C = A @ B.T on the FP4 tensor cores. a_q / b_q come from nvfp4_quantize(A), nvfp4_quantize(B)
    where A is [M, K] and B is [N, K] (both quantized along K)."""
    (a, sa, ga), (b, sb, gb) = a_q, b_q
    out = torch._scaled_mm(a, b.t(), to_blocked(sa), to_blocked(sb), out_dtype=out_dtype)
    return out * (ga * gb).to(out_dtype)


def fp8_quantize(x: torch.Tensor, dtype=torch.float8_e4m3fn):
    """Per-tensor FP8: one FP32 scale for the whole tensor."""
    scale = x.abs().max().float().clamp(min=1e-12) / torch.finfo(dtype).max
    return (x.float() / scale).to(dtype), scale


def mx_quantize(x: torch.Tensor, kind: str = "fp8"):
    """MX formats (Open Compute standard): blocks of 32 values share a power-of-two scale (E8M0).
    kind='fp8' -> MXFP8 (E4M3 elements), kind='fp4' -> MXFP4 (E2M1 elements, packed)."""
    R, C = x.shape
    blocks = x.float().view(R, C // 32, 32)
    amax = blocks.abs().amax(-1).clamp(min=1e-30)
    elem_max_exp = 8 if kind == "fp8" else 2          # 448 = 1.75*2^8, 6 = 1.5*2^2
    scale = torch.exp2(torch.floor(torch.log2(amax)) - elem_max_exp)
    scaled = blocks / scale.unsqueeze(-1)
    if kind == "fp8":
        q = scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).view(R, C).to(torch.float8_e4m3fn)
    else:
        q = pack_fp4(fp4_encode(scaled).view(R, C))
    return q, scale.to(torch.float8_e8m0fnu)
