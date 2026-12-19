"""FAST-GN — a GroupNorm whose *statistics* pass is parallel over spatial tiles.

Why this exists
---------------
PyTorch's native CUDA `GroupNorm` launches one block per (sample, group): for the NCM
VQ decoder that is **B*G = 8 blocks** on a GPU with 188 SMs. The kernel is not
conv-bound, it is *occupancy*-bound; on the RTX PRO 6000 it was measured at **64% of the
fp32 decoder** (38.2 ms of 59.3 ms, docs/OPT-INFER-3X-v3.md).

`torch.compile`/Inductor already fuses GroupNorm into the conv epilogue and fixes most of
that (it emits `triton_red_fused_convolution_gelu_group_norm_*`). This module is the
*next* step: a hand-written Triton **two-stage reduction** where the stats kernel is
launched with `(ceil(CG*HW/BLOCK), B*G)` programs — thousands of blocks instead of 8 —
so it stays saturated even for B=1.

  stage 1  `_gn_stats_*`   : per-tile partial sum / sum-of-squares -> fp32 atomics
  stage 2  tiny torch ops  : mean = sum/n, rstd = rsqrt(sumsq/n - mean^2 + eps)
  stage 3  `_gn_apply_*`   : y = (x - mean) * rstd * gamma[c] + beta[c]

It supports both contiguous NCHW and `channels_last` (NHWC) because the fast decoder
runs NHWC. Everything is **optional**: on CPU / no Triton / no CUDA-or-ROCm it falls
back to `F.group_norm`, which is exact.

Honesty: this file is *ready to run* on CUDA and ROCm, but it was written while no GPU
was available, so the GPU speedup is **NOT measured** here. `selftest()` prints the
max abs error vs `F.group_norm` so the first GPU run validates it before trusting it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # Triton ships with the CUDA and ROCm PyTorch wheels; CPU wheels usually lack it.
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    HAS_TRITON = False


# --------------------------------------------------------------------------- #
# Triton kernels                                                               #
# --------------------------------------------------------------------------- #
if HAS_TRITON:

    @triton.jit
    def _gn_stats_nchw(x, sums, sqs, HW, C, CG, G, NPG, BLOCK: tl.constexpr):
        tile = tl.program_id(0)
        bg = tl.program_id(1)
        b = bg // G
        g = bg - b * G
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NPG
        c = offs // HW                 # 0..CG-1 inside the group
        s = offs - c * HW
        ptr = x + b * C * HW + (g * CG + c) * HW + s
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(sums + bg, tl.sum(v, axis=0))
        tl.atomic_add(sqs + bg, tl.sum(v * v, axis=0))

    @triton.jit
    def _gn_apply_nchw(x, y, mean, rstd, w, bias, HW, C, CG, G, TOTAL,
                       BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        chw = offs % (C * HW)
        c = chw // HW
        bg = (offs // (C * HW)) * G + (c // CG)
        m = tl.load(mean + bg, mask=mask, other=0.0)
        r = tl.load(rstd + bg, mask=mask, other=1.0)
        gam = tl.load(w + c, mask=mask, other=1.0)
        bet = tl.load(bias + c, mask=mask, other=0.0)
        v = tl.load(x + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y + offs, (v - m) * r * gam + bet, mask=mask)

    @triton.jit
    def _gn_stats_nhwc(x, sums, sqs, HW, C, CG, G, NPG, BLOCK: tl.constexpr):
        tile = tl.program_id(0)
        bg = tl.program_id(1)
        b = bg // G
        g = bg - b * G
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NPG
        cg = offs % CG
        p = offs // CG
        ptr = x + (b * HW + p) * C + g * CG + cg
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(sums + bg, tl.sum(v, axis=0))
        tl.atomic_add(sqs + bg, tl.sum(v * v, axis=0))

    @triton.jit
    def _gn_apply_nhwc(x, y, mean, rstd, w, bias, HW, C, CG, G, TOTAL,
                       BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        c = offs % C
        bg = (offs // (HW * C)) * G + (c // CG)
        m = tl.load(mean + bg, mask=mask, other=0.0)
        r = tl.load(rstd + bg, mask=mask, other=1.0)
        gam = tl.load(w + c, mask=mask, other=1.0)
        bet = tl.load(bias + c, mask=mask, other=0.0)
        v = tl.load(x + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y + offs, (v - m) * r * gam + bet, mask=mask)


def _grid(n, block):
    return (triton.cdiv(n, block),)


def triton_group_norm(x, num_groups, weight, bias, eps=1e-5, block=4096):
    """GroupNorm with a tiled, occupancy-friendly stats pass. Returns same shape/dtype."""
    assert x.dim() == 4, "expected NCHW or NHWC 4-D input"
    B, C, H, W = x.shape
    G = num_groups
    CG = C // G
    HW = H * W
    dev = x.device
    w = weight if weight is not None else torch.ones(C, device=dev, dtype=torch.float32)
    b = bias if bias is not None else torch.zeros(C, device=dev, dtype=torch.float32)
    w = w.to(torch.float32)
    b = b.to(torch.float32)
    is_nhwc = x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous()
    if not is_nhwc:
        x = x.contiguous()
    y = torch.empty_like(x, memory_format=torch.channels_last if is_nhwc else torch.contiguous_format)
    sums = torch.zeros(B * G, device=dev, dtype=torch.float32)
    sqs = torch.zeros(B * G, device=dev, dtype=torch.float32)
    npg = CG * HW
    total = B * C * HW
    tiles = triton.cdiv(npg, block)
    if is_nhwc:
        _gn_stats_nhwc[(tiles, B * G,)](x, sums, sqs, HW, C, CG, G, npg, block)
        mean = sums / npg
        var = sqs / npg - mean * mean
        rstd = torch.rsqrt(var.clamp_min(0) + eps)
        _gn_apply_nhwc[(triton.cdiv(total, block),)](x, y, mean, rstd, w, b, HW, C, CG,
                                                     G, total, block)
    else:
        _gn_stats_nchw[(tiles, B * G,)](x, sums, sqs, HW, C, CG, G, npg, block)
        mean = sums / npg
        var = sqs / npg - mean * mean
        rstd = torch.rsqrt(var.clamp_min(0) + eps)
        _gn_apply_nchw[(triton.cdiv(total, block),)](x, y, mean, rstd, w, b, HW, C, CG,
                                                     G, total, block)
    return y


# --------------------------------------------------------------------------- #
# nn.Module wrapper + tree replacement                                         #
# --------------------------------------------------------------------------- #
class FastGroupNorm(nn.Module):
    """Drop-in `nn.GroupNorm` that uses `triton_group_norm` where it is safe.

    `use_triton=False` (default on CPU) is exactly `F.group_norm`.
    """

    def __init__(self, gn: nn.GroupNorm, use_triton=True):
        super().__init__()
        self.num_groups = gn.num_groups
        self.num_channels = gn.num_channels
        self.eps = gn.eps
        self.affine = gn.affine
        self.use_triton = bool(use_triton and HAS_TRITON)
        if gn.affine:
            self.weight = nn.Parameter(gn.weight.detach().clone())
            self.bias = nn.Parameter(gn.bias.detach().clone())
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        opt = self.use_triton and x.is_cuda
        if not opt:
            return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        return triton_group_norm(x, self.num_groups, self.weight, self.bias, self.eps)


def replace_groupnorm(module: nn.Module, use_triton=True, _prefix=""):
    """Recursively replace every `nn.GroupNorm` child with `FastGroupNorm`."""
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.GroupNorm):
            setattr(module, name, FastGroupNorm(child, use_triton=use_triton))
            n += 1
        else:
            n += replace_groupnorm(child, use_triton=use_triton, _prefix=_prefix + name + ".")
    return n


# --------------------------------------------------------------------------- #
# GPU self-test                                                                #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def selftest(device="cuda", B=1, C=128, H=128, W=128, groups=8, dtype=torch.float32):
    """Compare triton GN vs F.group_norm in both layouts. Returns max abs diff."""
    if not (HAS_TRITON and torch.cuda.is_available()):
        return {"ran": False, "reason": "triton/cuda unavailable"}
    out = {}
    for layout in ("nchw", "nhwc"):
        x = torch.randn(B, C, H, W, device=device, dtype=dtype)
        if layout == "nhwc":
            x = x.to(memory_format=torch.channels_last)
        w = torch.randn(C, device=device, dtype=torch.float32)
        b = torch.randn(C, device=device, dtype=torch.float32)
        ref = F.group_norm(x, groups, w, b, 1e-5)
        got = triton_group_norm(x, groups, w, b, 1e-5)
        d = (ref.float() - got.float()).abs().max().item()
        out[layout] = {"max_abs_d": d, "dtype": str(dtype).replace("torch.", "")}
    return {"ran": True, **out}


if __name__ == "__main__":
    print("HAS_TRITON", HAS_TRITON)
    print(selftest())
