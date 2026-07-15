from __future__ import annotations
import torch

"""
Weight unpacking for DeepSeek-V4 checkpoints.

The checkpoint stores:
  - attention and shared experts: F8_E4M3 weights + F8_E8M0 scales, 128x128 blocks
  - routed experts:              I8 weights (two packed e2m1 values per byte)
                                 + F8_E8M0 scales, one per 32 elements along K

Torch 2.10 cannot cast float4_e2m1fn_x2 to float (device-side assert in fetch_and_cast),
so fp4 is unpacked through a lookup table instead. The nibble order (low nibble holds the
first element) and the value table are verified bit-exact against DeepSeek's own
fp4_act_quant kernel.
"""

FP8_BLOCK = 128
FP4_BLOCK = 32

# e2m1: sign(1) + exponent(2) + mantissa(1)
E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _expand_scale(scale: torch.Tensor, shape: torch.Size, blocks: tuple[int, ...]) -> torch.Tensor:
    """Broadcast a block scale up to the weight shape, trimming a ragged final block."""
    s = scale.float()
    for dim, blk in enumerate(blocks):
        if blk > 1:
            s = s.repeat_interleave(blk, dim = dim)
    return s[tuple(slice(0, n) for n in shape)]


def dequant_fp8_block(
    weight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.half,
) -> torch.Tensor:
    """F8_E4M3 [O, I] + F8_E8M0 [ceil(O/128), ceil(I/128)] -> out_dtype [O, I]"""
    assert weight.dim() == 2 and scale.dim() == 2, (weight.shape, scale.shape)
    exp = [(n + FP8_BLOCK - 1) // FP8_BLOCK for n in weight.shape]
    assert list(scale.shape) == exp, \
        f"scale {tuple(scale.shape)} does not match weight {tuple(weight.shape)}"
    s = _expand_scale(scale, weight.shape, (FP8_BLOCK, FP8_BLOCK))
    return (weight.float() * s).to(out_dtype)


def dequant_fp4(
    weight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.half,
) -> torch.Tensor:
    """I8 [O, I/2] (packed e2m1) + F8_E8M0 [O, I/32] -> out_dtype [O, I]"""
    assert weight.dim() == 2 and scale.dim() == 2, (weight.shape, scale.shape)
    o, half_i = weight.shape
    i = half_i * 2
    assert list(scale.shape) == [o, (i + FP4_BLOCK - 1) // FP4_BLOCK], \
        f"scale {tuple(scale.shape)} does not match fp4 weight [{o}, {i}]"

    raw = weight.view(torch.uint8)
    lut = torch.tensor(E2M1_LUT, dtype = torch.float32, device = weight.device)
    lo = lut[(raw & 0x0F).long()]      # low nibble is the first element
    hi = lut[(raw >> 4).long()]
    vals = torch.stack((lo, hi), dim = -1).flatten(-2)   # [O, I]

    s = _expand_scale(scale, vals.shape, (1, FP4_BLOCK))
    return (vals * s).to(out_dtype)
