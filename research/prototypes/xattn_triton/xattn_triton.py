"""Exact Triton cross-attention for NCM 1B (Q=6826, KV=16, hd=96, nh=16, bf16).

Shape is specialized but tolerates B and Q varying and arbitrary non-contiguous
BHSD input strides.  It is designed for the fastpath call:

    q2: [B, H, Q, 96]  (from F.linear -> view(B,L,H,96).transpose(1,2);
                       strides (Q*H*96, 96, H*96, 1), non-contiguous)
    k,v:[B, H, 16, 96] (from _xattn_kv; non-contiguous transpose)
    out: BSHD [B, Q, H, 96] contiguous, so out.reshape(B,Q,H*96) is a view
         (no BHSD->BSHD copy, unlike SDPA + transpose(1,2).reshape).

Math (identical semantics to F.scaled_dot_product_attention with no mask/dropout):
    S = (Q K^T) * (1/sqrt(96))                 fp32 accumulation
    P = softmax(S, dim=-1)                     fp32 max/exp/sum
    O = (P.to(bf16) @ V)                       bf16 tensor-core dot, fp32 accumulation
    output is cast to bf16; dQ, dK, dV are bf16.

Backward (full custom backward):
    dP = dO V^T                                fp32 accumulation
    delta = sum_j P_ij dP_ij                   fp32 (equivalent to sum(dO*O))
    dS = P * (dP - delta)                      fp32
    dQ = scale * dS_bf16 @ K                   fp32 accumulation, block-local (no atomics)
    dK = scale * sum_blocks dS_bf16^T @ Q      fp32 partial accum -> reduce kernel
    dV = sum_blocks P_bf16^T @ dO              fp32 partial accum -> reduce kernel
    The two-stage split-Q partial buffers are deterministic and avoid FP32 global
    atomics; SPLIT_Q controls parallelism (grid = B*H*SPLIT_Q).

Triton compatibility notes:
  * No tl.arange(0, 96): hd=96 is loaded as two power-of-two chunks, 64 + 32.
  * All tl.arange sizes are powers of two (16, 32, 64, 128).
  * All tl.dot shapes are >= 16 on every dimension.
  * Only stable Triton APIs are used (program_id, arange, load/store, dot,
    trans, max, sum, exp, where, zeros, static_range, constexpr).
  * Kernel literals are used directly (no module-global constants inside @jit).

Fallback:
  If Triton is missing, NCM_XATTN_TRITON=0 is set, or a forward/backward kernel
  compilation/launch raises synchronously, `xattn_triton` falls back to PyTorch
  SDPA/math (both forward and gradients), so gradients remain exact.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # CPU-only dev box, missing package, etc.
    triton = None
    tl = None
    _HAS_TRITON = False

_HD = 96
_KV = 16
_D0 = 64
_D1 = 32

# Tuned defaults; override from the wrapper / benchmark sweep.
DEFAULT_BLOCK_Q_FWD = 128
DEFAULT_BLOCK_Q_BWD = 64
DEFAULT_SPLIT_Q = 8
DEFAULT_WARPS_FWD = 8
DEFAULT_WARPS_BWD = 4
DEFAULT_NUM_STAGES = 1

_TRITON_BROKEN = False
_LAST_ERROR = None


def triton_state():
    """Diagnostics for fallback/parity scripts."""
    return {
        "has_triton": _HAS_TRITON,
        "triton_version": getattr(triton, "__version__", None) if _HAS_TRITON else None,
        "broken": _TRITON_BROKEN,
        "last_error": _LAST_ERROR,
        "env_disable": os.environ.get("NCM_XATTN_TRITON", "1") in ("0", "false", "False", "no"),
    }


def reset_triton_state():
    """Clear the sticky fallback flag (mainly for benchmark/test isolation)."""
    global _TRITON_BROKEN, _LAST_ERROR
    _TRITON_BROKEN = False
    _LAST_ERROR = None


if _HAS_TRITON:

    @triton.jit
    def _xattn_fwd_kernel(
        Q, K, V, O,
        sqb, sqh, sqq, sqd,
        skb, skh, skk, skd,
        svb, svh, svk, svd,
        sob, soh, soq, sod,
        Q_LEN, H, scale,
        BLOCK_Q: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        mask_q = offs_q < Q_LEN
        offs_n = tl.arange(0, 16)
        offs_d0 = tl.arange(0, 64)
        offs_d1 = 64 + tl.arange(0, 32)

        q_base = Q + b * sqb + h * sqh
        k_base = K + b * skb + h * skh
        v_base = V + b * svb + h * svh
        o_base = O + b * sob + h * soh

        q0 = tl.load(q_base + offs_q[:, None] * sqq + offs_d0[None, :] * sqd,
                     mask=mask_q[:, None], other=0.0)
        q1 = tl.load(q_base + offs_q[:, None] * sqq + offs_d1[None, :] * sqd,
                     mask=mask_q[:, None], other=0.0)
        k0 = tl.load(k_base + offs_n[:, None] * skk + offs_d0[None, :] * skd)
        k1 = tl.load(k_base + offs_n[:, None] * skk + offs_d1[None, :] * skd)

        s = tl.dot(q0, tl.trans(k0))
        s += tl.dot(q1, tl.trans(k1))
        s = s * scale

        # Stable fp32 softmax over KV=16.
        s = s - tl.max(s, axis=1)[:, None]
        p = tl.exp(s)
        p = p / tl.sum(p, axis=1)[:, None]
        p = tl.where(mask_q[:, None], p, 0.0)
        p_bf = p.to(tl.bfloat16)

        v0 = tl.load(v_base + offs_n[:, None] * svk + offs_d0[None, :] * svd)
        v1 = tl.load(v_base + offs_n[:, None] * svk + offs_d1[None, :] * svd)
        o0 = tl.dot(p_bf, v0)
        o1 = tl.dot(p_bf, v1)

        # O is viewed as BHSD by the launcher; strides carry BSHD/BHSD layout.
        tl.store(o_base + offs_q[:, None] * soq + offs_d0[None, :] * sod,
                 o0.to(tl.bfloat16), mask=mask_q[:, None])
        tl.store(o_base + offs_q[:, None] * soq + offs_d1[None, :] * sod,
                 o1.to(tl.bfloat16), mask=mask_q[:, None])


    @triton.jit
    def _xattn_bwd_kernel(
        Q, K, V, DO, DQ, PDK, PDV,
        sqb, sqh, sqq, sqd,
        skb, skh, skk, skd,
        svb, svh, svk, svd,
        sdob, sdoh, sdoq, sdod,
        sdqb, sdqh, sdqq, sdqd,
        Q_LEN, H, BH, scale,
        BLOCK_Q: tl.constexpr,
        SPLIT_Q: tl.constexpr,
        ITERS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        split = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_n = tl.arange(0, 16)
        offs_d0 = tl.arange(0, 64)
        offs_d1 = 64 + tl.arange(0, 32)

        k_base = K + b * skb + h * skh
        v_base = V + b * svb + h * svh
        q_base = Q + b * sqb + h * sqh
        do_base = DO + b * sdob + h * sdoh
        dq_base = DQ + b * sdqb + h * sdqh

        # K/V are tiny (16x96) and reused for every Q block of this program.
        k0 = tl.load(k_base + offs_n[:, None] * skk + offs_d0[None, :] * skd)
        k1 = tl.load(k_base + offs_n[:, None] * skk + offs_d1[None, :] * skd)
        v0 = tl.load(v_base + offs_n[:, None] * svk + offs_d0[None, :] * svd)
        v1 = tl.load(v_base + offs_n[:, None] * svk + offs_d1[None, :] * svd)

        # Local fp32 partial accumulators for dK/dV (reduced by a second kernel).
        dk0 = tl.zeros((16, 64), dtype=tl.float32)
        dk1 = tl.zeros((16, 32), dtype=tl.float32)
        dv0 = tl.zeros((16, 64), dtype=tl.float32)
        dv1 = tl.zeros((16, 32), dtype=tl.float32)

        # Static-trip-count loop: program `split` handles blocks split, split+S,
        # ...; extra iterations (when n_blocks is not a multiple of SPLIT_Q)
        # are fully masked (q rows >= Q_LEN, p=ds=0, no stores).  This avoids a
        # dynamic-start `range(split, ...)` and compiles identically in Triton
        # 3.x (including TRITON_INTERPRET=1).
        for it in range(0, ITERS):
            qb = split + it * SPLIT_Q
            offs_q = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
            mask_q = offs_q < Q_LEN

            q0 = tl.load(q_base + offs_q[:, None] * sqq + offs_d0[None, :] * sqd,
                         mask=mask_q[:, None], other=0.0)
            q1 = tl.load(q_base + offs_q[:, None] * sqq + offs_d1[None, :] * sqd,
                         mask=mask_q[:, None], other=0.0)
            do0 = tl.load(do_base + offs_q[:, None] * sdoq + offs_d0[None, :] * sdod,
                          mask=mask_q[:, None], other=0.0)
            do1 = tl.load(do_base + offs_q[:, None] * sdoq + offs_d1[None, :] * sdod,
                          mask=mask_q[:, None], other=0.0)

            # Recompute scores/softmax in fp32 (same math as forward).
            s = tl.dot(q0, tl.trans(k0))
            s += tl.dot(q1, tl.trans(k1))
            s = s * scale
            s = s - tl.max(s, axis=1)[:, None]
            p = tl.exp(s)
            p = p / tl.sum(p, axis=1)[:, None]
            p = tl.where(mask_q[:, None], p, 0.0)
            p_bf = p.to(tl.bfloat16)

            # dP = dO V^T, delta_i = sum_j P_ij dP_ij, dS = P*(dP-delta).
            dp = tl.dot(do0, tl.trans(v0))
            dp += tl.dot(do1, tl.trans(v1))
            delta = tl.sum(p * dp, axis=1)
            ds = p * (dp - delta[:, None])
            ds = tl.where(mask_q[:, None], ds, 0.0)
            ds_bf = ds.to(tl.bfloat16)

            # dQ directly to the requested grad layout (bshd or bhsd storage).
            dq0 = tl.dot(ds_bf, k0) * scale
            dq1 = tl.dot(ds_bf, k1) * scale
            tl.store(dq_base + offs_q[:, None] * sdqq + offs_d0[None, :] * sdqd,
                     dq0.to(tl.bfloat16), mask=mask_q[:, None])
            tl.store(dq_base + offs_q[:, None] * sdqq + offs_d1[None, :] * sdqd,
                     dq1.to(tl.bfloat16), mask=mask_q[:, None])

            # Partial dK/dV accumulation in fp32 over KV=16 rows.
            dk0 += tl.dot(tl.trans(ds_bf), q0)
            dk1 += tl.dot(tl.trans(ds_bf), q1)
            dv0 += tl.dot(tl.trans(p_bf), do0)
            dv1 += tl.dot(tl.trans(p_bf), do1)

        # Partial buffer layout: [SPLIT_Q, B*H, KV, 96] fp32 contiguous.
        part_base = (split * BH + pid_bh) * (16 * 96)
        pdk0 = PDK + part_base + offs_n[:, None] * 96 + offs_d0[None, :]
        pdk1 = PDK + part_base + offs_n[:, None] * 96 + offs_d1[None, :]
        pdv0 = PDV + part_base + offs_n[:, None] * 96 + offs_d0[None, :]
        pdv1 = PDV + part_base + offs_n[:, None] * 96 + offs_d1[None, :]
        tl.store(pdk0, dk0 * scale)
        tl.store(pdk1, dk1 * scale)
        tl.store(pdv0, dv0)
        tl.store(pdv1, dv1)


    @triton.jit
    def _xattn_bwd_reduce_kernel(
        PDK, PDV, DK, DV,
        BH,
        SPLIT_Q: tl.constexpr,
    ):
        # One program per (b,h,kv_token): 16*B*H programs; each sums SPLIT_Q rows.
        pid = tl.program_id(0)
        bh = pid // 16
        kv = pid % 16
        offs_d0 = tl.arange(0, 64)
        offs_d1 = 64 + tl.arange(0, 32)

        adk0 = tl.zeros((64,), dtype=tl.float32)
        adk1 = tl.zeros((32,), dtype=tl.float32)
        adv0 = tl.zeros((64,), dtype=tl.float32)
        adv1 = tl.zeros((32,), dtype=tl.float32)
        for s in tl.static_range(0, SPLIT_Q):
            base = ((s * BH + bh) * 16 + kv) * 96
            adk0 += tl.load(PDK + base + offs_d0)
            adk1 += tl.load(PDK + base + offs_d1)
            adv0 += tl.load(PDV + base + offs_d0)
            adv1 += tl.load(PDV + base + offs_d1)

        out_base = (bh * 16 + kv) * 96
        tl.store(DK + out_base + offs_d0, adk0.to(tl.bfloat16))
        tl.store(DK + out_base + offs_d1, adk1.to(tl.bfloat16))
        tl.store(DV + out_base + offs_d0, adv0.to(tl.bfloat16))
        tl.store(DV + out_base + offs_d1, adv1.to(tl.bfloat16))


def _validate(q, k, v):
    if not (torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v)):
        raise TypeError("q, k, v must be tensors")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q/k/v must be 4-D BHSD tensors")
    B, H, Q, D = q.shape
    if D != _HD:
        raise ValueError("xattn_triton specialized for head_dim=96, got %d" % D)
    if k.shape != (B, H, _KV, _HD) or v.shape != (B, H, _KV, _HD):
        raise ValueError("xattn_triton requires k,v shape [B,H,16,96], got k=%s v=%s"
                         % (tuple(k.shape), tuple(v.shape)))
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("xattn_triton requires CUDA tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must be on the same device")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("xattn_triton requires bfloat16 q/k/v, got %s/%s/%s"
                         % (q.dtype, k.dtype, v.dtype))
    if Q <= 0:
        raise ValueError("Q must be positive")
    return B, H, Q


def _bhsd_view_layout(t, layout):
    """Return a BHSD-shaped view of t with the actual strides of its memory."""
    if layout == "bhsd":
        return t
    if layout == "bshd":
        return t.transpose(1, 2)
    raise ValueError("layout must be 'bhsd' or 'bshd', got %r" % (layout,))


def _bshd_like(q):
    """True if q (BHSD shape) has BSHD-contiguous memory (fastpath q2 layout)."""
    B, H, Q, D = q.shape
    return tuple(q.stride()) == (Q * H * D, D, H * D, 1)


class _XAttnTritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, out_layout, block_q_fwd, block_q_bwd,
                split_q, num_warps_fwd, num_warps_bwd, num_stages):
        B, H, Q = _validate(q, k, v)
        if out_layout not in ("bshd", "bhsd"):
            raise ValueError("out_layout must be 'bshd' or 'bhsd'")
        if block_q_fwd not in (32, 64, 128) or block_q_bwd not in (32, 64, 128):
            raise ValueError("block_q_fwd/block_q_bwd must be 32, 64, or 128")
        if split_q < 1:
            raise ValueError("split_q must be >= 1")

        if out_layout == "bshd":
            out = torch.empty((B, Q, H, _HD), device=q.device, dtype=q.dtype)
            out_bhsd = out.transpose(1, 2)
        else:
            out = torch.empty((B, H, Q, _HD), device=q.device, dtype=q.dtype)
            out_bhsd = out

        scale = 1.0 / math.sqrt(float(_HD))
        grid_fwd = (triton.cdiv(Q, block_q_fwd), B * H)
        _xattn_fwd_kernel[grid_fwd](
            q, k, v, out_bhsd,
            *q.stride(), *k.stride(), *v.stride(), *out_bhsd.stride(),
            Q, H, scale,
            BLOCK_Q=block_q_fwd,
            num_warps=num_warps_fwd,
            num_stages=num_stages,
        )

        ctx.save_for_backward(q, k, v)
        ctx.cfg = (out_layout, block_q_bwd, split_q, num_warps_bwd, num_stages)
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v = ctx.saved_tensors
        out_layout, block_q_bwd, split_q, num_warps_bwd, num_stages = ctx.cfg
        B, H, Q = _validate(q, k, v)

        if do is None:
            return (None,) * 10
        if do.dtype != q.dtype:
            do = do.to(q.dtype)
        expect_shape = (B, Q, H, _HD) if out_layout == "bshd" else (B, H, Q, _HD)
        if tuple(do.shape) != expect_shape:
            raise ValueError("grad_output shape %s does not match out_layout=%s"
                             % (tuple(do.shape), out_layout))

        # Under torch.compile Dynamo/AOT traces this branch directly (clean
        # launch graph, no Python try/except); compile failures happen during
        # warmup before training.  Eager keeps the exact fallback safety net.
        if torch.compiler.is_compiling():
            dq_out, dk, dv = _launch_backward_core(
                q, k, v, do, out_layout, block_q_bwd, split_q,
                num_warps_bwd, num_stages)
        else:
            try:
                dq_out, dk, dv = _launch_backward_core(
                    q, k, v, do, out_layout, block_q_bwd, split_q,
                    num_warps_bwd, num_stages)
            except Exception as exc:
                # Backward kernel compile/launch failure: exact PyTorch
                # autograd fallback for this call, disable Triton afterwards.
                _mark_broken(exc)
                dq_out, dk, dv = _xattn_fallback_grads(q, k, v, do, out_layout)
        return (dq_out, dk, dv, None, None, None, None, None, None, None)


def _mark_broken(exc):
    global _TRITON_BROKEN, _LAST_ERROR
    _TRITON_BROKEN = True
    _LAST_ERROR = "%s: %s" % (type(exc).__name__, str(exc)[:300])


def _launch_backward_core(q, k, v, do, out_layout, block_q_bwd, split_q,
                          num_warps_bwd, num_stages):
    B, H, Q = _validate(q, k, v)
    do_bhsd = _bhsd_view_layout(do, out_layout)

    # Allocate dq in the same memory layout as q when q is the fastpath
    # view(B,Q,H,96).transpose(1,2), avoiding a grad transpose copy.
    if _bshd_like(q):
        dq_bshd = torch.empty((B, Q, H, _HD), device=q.device, dtype=q.dtype)
        dq_bhsd = dq_bshd.transpose(1, 2)
        dq_out = dq_bhsd
    else:
        dq_bhsd = torch.empty((B, H, Q, _HD), device=q.device, dtype=q.dtype)
        dq_out = dq_bhsd

    dk = torch.empty((B, H, _KV, _HD), device=k.device, dtype=k.dtype)
    dv = torch.empty((B, H, _KV, _HD), device=v.device, dtype=v.dtype)

    n_blocks = triton.cdiv(Q, block_q_bwd)
    eff_split = max(1, min(int(split_q), int(n_blocks)))
    iters = triton.cdiv(n_blocks, eff_split)
    bh = B * H
    part_dk = torch.empty((eff_split, bh, _KV, _HD), device=q.device,
                          dtype=torch.float32)
    part_dv = torch.empty((eff_split, bh, _KV, _HD), device=q.device,
                          dtype=torch.float32)

    scale = 1.0 / math.sqrt(float(_HD))
    grid_bwd = (bh, eff_split)
    _xattn_bwd_kernel[grid_bwd](
        q, k, v, do_bhsd, dq_bhsd, part_dk, part_dv,
        *q.stride(), *k.stride(), *v.stride(),
        *do_bhsd.stride(), *dq_bhsd.stride(),
        Q, H, bh, scale,
        BLOCK_Q=block_q_bwd,
        SPLIT_Q=eff_split,
        ITERS=iters,
        num_warps=num_warps_bwd,
        num_stages=num_stages,
    )
    _xattn_bwd_reduce_kernel[(bh * _KV,)](
        part_dk, part_dv, dk, dv,
        bh,
        SPLIT_Q=eff_split,
        num_warps=4,
        num_stages=1,
    )
    return dq_out, dk, dv


def _xattn_fallback_grads(q, k, v, do, out_layout):
    """Compute exact gradients for xattn_sdpa_fallback via PyTorch autograd."""
    with torch.enable_grad():
        q_ = q.detach().requires_grad_(True)
        k_ = k.detach().requires_grad_(True)
        v_ = v.detach().requires_grad_(True)
        y_ = xattn_sdpa_fallback(q_, k_, v_, out_layout=out_layout)
        g = do.detach()
        if g.dtype != y_.dtype:
            g = g.to(y_.dtype)
        dq, dk, dv = torch.autograd.grad(y_, (q_, k_, v_), grad_outputs=g)
    return dq, dk, dv


def xattn_sdpa_fallback(q, k, v, out_layout="bshd"):
    """Autograd-correct fallback using PyTorch SDPA (then explicit math if needed)."""
    if out_layout not in ("bshd", "bhsd"):
        raise ValueError("out_layout must be 'bshd' or 'bhsd'")
    try:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    except Exception:
        scale = 1.0 / math.sqrt(float(q.shape[-1]))
        s = torch.matmul(q, k.transpose(-2, -1)).float() * scale
        p = torch.softmax(s, dim=-1).to(q.dtype)
        y = torch.matmul(p, v)
    if out_layout == "bshd":
        # Contiguous [B,Q,H,D] BSHD; reshape(B,Q,H*D) is a zero-copy view.
        return y.transpose(1, 2).contiguous()
    return y


def xattn_triton(q, k, v, *, out_layout="bshd",
                 block_q_fwd=DEFAULT_BLOCK_Q_FWD,
                 block_q_bwd=DEFAULT_BLOCK_Q_BWD,
                 split_q=DEFAULT_SPLIT_Q,
                 num_warps_fwd=DEFAULT_WARPS_FWD,
                 num_warps_bwd=DEFAULT_WARPS_BWD,
                 num_stages=DEFAULT_NUM_STAGES):
    """Custom bf16 cross-attention [B,H,Q,96] x [B,H,16,96] -> BSHD or BHSD.

    out_layout='bshd' returns [B,Q,H,96] contiguous (fastpath zero-copy path).
    out_layout='bhsd' returns [B,H,Q,96] contiguous (SDPA-compatible shape).

    Set NCM_XATTN_TRITON=0 to force the PyTorch SDPA fallback.  Any synchronous
    Triton compile/launch error flips a sticky fallback flag and re-runs this
    call through SDPA; call reset_triton_state() to retry Triton.
    """
    env_on = os.environ.get("NCM_XATTN_TRITON", "1") not in ("0", "false", "False", "no")

    # torch.compile/Dynamo path: call the autograd.Function directly without
    # Python try/except so the fwd/bwd Triton launches can be traced into the
    # compiled graph.  Kernel compile errors surface at compile/warmup time.
    if torch.compiler.is_compiling():
        if _HAS_TRITON and env_on:
            return _XAttnTritonFn.apply(
                q, k, v, out_layout, int(block_q_fwd), int(block_q_bwd),
                int(split_q), int(num_warps_fwd), int(num_warps_bwd), int(num_stages),
            )
        return xattn_sdpa_fallback(q, k, v, out_layout=out_layout)

    can_try = _HAS_TRITON and env_on and (not _TRITON_BROKEN)
    if not can_try:
        return xattn_sdpa_fallback(q, k, v, out_layout=out_layout)

    # Validate before the try so programming mistakes do not silently fall back.
    _validate(q, k, v)
    try:
        return _XAttnTritonFn.apply(
            q, k, v, out_layout, int(block_q_fwd), int(block_q_bwd),
            int(split_q), int(num_warps_fwd), int(num_warps_bwd), int(num_stages),
        )
    except Exception as exc:
        # Compile failures (unsupported arch/API/shape) -> sticky fallback.
        _mark_broken(exc)
        return xattn_sdpa_fallback(q, k, v, out_layout=out_layout)


__all__ = [
    "xattn_triton",
    "xattn_sdpa_fallback",
    "triton_state",
    "reset_triton_state",
    "DEFAULT_BLOCK_Q_FWD",
    "DEFAULT_BLOCK_Q_BWD",
    "DEFAULT_SPLIT_Q",
    "DEFAULT_WARPS_FWD",
    "DEFAULT_WARPS_BWD",
    "DEFAULT_NUM_STAGES",
]
