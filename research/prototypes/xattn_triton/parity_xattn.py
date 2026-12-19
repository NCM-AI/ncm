"""GPU parity test: xattn_triton vs torch SDPA FLASH (output, dQ, dK, dV).

Run on the RTX 6000 Ada (torch 2.14.1+cu130, Triton bundled):

    python logs/research_xattn_triton/parity_xattn.py

Optional:
    --B 2 --Q 6826 --H 16
    --kv-layout both|chunk|separate
    --tol 0.03                 # max relative-L2 for PASS/FAIL
    --fp32-ref                 # also compare both kernels to exact fp32 autograd
    --skip-layout-test
    --skip-fallback-test

What is tested:
  1. Production strides: q = contiguous[B,Q,H,D].view(B,Q,H,D).transpose(1,2)
     (BSHD memory viewed as BHSD; strides (Q*H*D, D, H*D, 1));
     k/v chunked from one contiguous [B,KV,2*H*D] tensor (the _xattn_kv layout)
     and separately contiguous k/v (strides (KV*H*D, D, H*D, 1)).
  2. out_layout='bshd' and out_layout='bhsd', with backward using a random
     upstream gradient (not sum, so gradient cancellation is not hidden).
  3. Full fastpath-like autograd path: q_lin leaf -> view/transpose -> custom
     kernel -> BSHD reshape (zero-copy) -> F.linear -> sum-loss -> backward.
     Checks the gradients arriving at q_lin and at the k/v projection tensor.
  4. SDPA/math fallback helper: output + gradients vs flash.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from xattn_triton import xattn_triton, xattn_sdpa_fallback, triton_state


def _diff_metrics(name, a, b):
    af = a.detach().float()
    bf = b.detach().float()
    if not torch.isfinite(af).all():
        print("  %-8s NON-FINITE in custom" % name)
        return {"name": name, "finite": False, "max_abs": float("inf"),
                "rel_l2": float("inf"), "rmse": float("inf")}
    d = (af - bf).abs()
    max_abs = d.max().item()
    rmse = d.pow(2).mean().sqrt().item()
    denom = bf.pow(2).sum().sqrt().item()
    rel_l2 = d.pow(2).sum().sqrt().item() / max(denom, 1e-20)
    print("  %-8s max_abs=%.6g  rmse=%.6g  rel_l2=%.6g  ref_rms=%.6g"
          % (name, max_abs, rmse, rel_l2, bf.pow(2).mean().sqrt().item()))
    return {"name": name, "finite": True, "max_abs": max_abs, "rel_l2": rel_l2,
            "rmse": rmse}


def _make_raw_data(B, H, Q, KV, D, seed, device, kv_layout):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q_data = torch.randn(B, Q, H * D, device=device, dtype=torch.bfloat16, generator=g)
    if kv_layout == "chunk":
        # Mimics _xattn_kv: one [B,KV,2*d] projection output, chunked into k/v.
        kv_data = (torch.randn(B, KV, 2 * H * D, device=device,
                               dtype=torch.bfloat16, generator=g),)
    elif kv_layout == "separate":
        # Strides (KV*H*D, D, H*D, 1) after view(B,KV,H,D).transpose(1,2).
        kv_data = (
            torch.randn(B, KV, H * D, device=device, dtype=torch.bfloat16, generator=g),
            torch.randn(B, KV, H * D, device=device, dtype=torch.bfloat16, generator=g),
        )
    else:
        raise ValueError(kv_layout)
    g_bhsd = torch.randn(B, H, Q, D, device=device, dtype=torch.bfloat16, generator=g)
    g_bshd = g_bhsd.transpose(1, 2).contiguous()
    return q_data, kv_data, g_bhsd, g_bshd


def _build_leaves(q_data, kv_data, kv_layout, B, H, KV, D, requires_grad=True):
    q = q_data.view(B, -1, H, D).transpose(1, 2).detach()
    if requires_grad:
        q.requires_grad_(True)
    if kv_layout == "chunk":
        kk, vv = kv_data[0].chunk(2, -1)
        k = kk.view(B, KV, H, D).transpose(1, 2).detach()
        v = vv.view(B, KV, H, D).transpose(1, 2).detach()
    else:
        k = kv_data[0].view(B, KV, H, D).transpose(1, 2).detach()
        v = kv_data[1].view(B, KV, H, D).transpose(1, 2).detach()
    if requires_grad:
        k.requires_grad_(True)
        v.requires_grad_(True)
    return q, k, v


def _flash_sdpa(q, k, v):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)


def run_full_parity(B=2, H=16, Q=6826, KV=16, D=96, kv_layout="chunk",
                    out_layout="bshd", tol=0.03, fp32_ref=False, seed=1234):
    device = "cuda"
    print("\n=== full parity B=%d H=%d Q=%d KV=%d D=%d kv_layout=%s out=%s ==="
          % (B, H, Q, KV, D, kv_layout, out_layout))
    q_data, kv_data, g_bhsd, g_bshd = _make_raw_data(B, H, Q, KV, D, seed, device, kv_layout)
    qc, kc, vc = _build_leaves(q_data, kv_data, kv_layout, B, H, KV, D)
    qr, kr, vr = _build_leaves(q_data, kv_data, kv_layout, B, H, KV, D)

    if out_layout == "bshd":
        yc = xattn_triton(qc, kc, vc, out_layout="bshd")
        assert yc.is_contiguous(), "BSHD output must be contiguous"
        assert yc.shape == (B, Q, H, D), yc.shape
        yc_bhsd = yc.transpose(1, 2)
        g_for_c = g_bshd
    else:
        yc = xattn_triton(qc, kc, vc, out_layout="bhsd")
        assert yc.is_contiguous(), "BHSD output must be contiguous"
        assert yc.shape == (B, H, Q, D), yc.shape
        yc_bhsd = yc
        g_for_c = g_bhsd

    st = triton_state()
    if st["broken"]:
        raise SystemExit("Triton kernel failed and fell back: %s" % st["last_error"])

    yr = _flash_sdpa(qr, kr, vr)
    yc.backward(g_for_c)
    yr.backward(g_bhsd)

    res = []
    res.append(_diff_metrics("output", yc_bhsd, yr))
    res.append(_diff_metrics("dQ", qc.grad, qr.grad))
    res.append(_diff_metrics("dK", kc.grad, kr.grad))
    res.append(_diff_metrics("dV", vc.grad, vr.grad))
    for nm, t, ref in (("dQ", qc.grad, qc), ("dK", kc.grad, kc), ("dV", vc.grad, vc)):
        assert t is not None and t.shape == ref.shape and t.dtype == torch.bfloat16, \
            "%s bad grad %s %s" % (nm, None if t is None else t.shape, ref.shape)

    if fp32_ref:
        q32 = qc.detach().float().contiguous().requires_grad_(True)
        k32 = kc.detach().float().contiguous().requires_grad_(True)
        v32 = vc.detach().float().contiguous().requires_grad_(True)
        s32 = torch.matmul(q32, k32.transpose(-2, -1)) * (D ** -0.5)
        p32 = torch.softmax(s32, dim=-1, dtype=torch.float32)
        y32 = torch.matmul(p32, v32)
        y32.backward(g_bhsd.float())
        print("  -- vs exact fp32 autograd (same bf16 inputs) --")
        _diff_metrics("output", yc_bhsd, y32)
        _diff_metrics("dQ", qc.grad, q32.grad)
        _diff_metrics("dK", kc.grad, k32.grad)
        _diff_metrics("dV", vc.grad, v32.grad)
        print("  -- flash vs exact fp32 autograd --")
        _diff_metrics("output", yr, y32)
        _diff_metrics("dQ", qr.grad, q32.grad)
        _diff_metrics("dK", kr.grad, k32.grad)
        _diff_metrics("dV", vr.grad, v32.grad)

    bad = [r for r in res if (not r["finite"]) or r["rel_l2"] > tol]
    print("  %s (tol rel_l2 <= %.3g)" % ("PASS" if not bad else "FAIL", tol))
    if bad:
        print("  failed metrics:", [(r["name"], r["rel_l2"]) for r in bad])
    return not bad


def run_layout_integration(B=2, H=16, Q=6826, KV=16, D=96, seed=7):
    """Mimic fastpath autograd: linear q -> transpose -> xattn BSHD -> view -> linear."""
    print("\n=== fastpath autograd layout integration B=%d Q=%d ===" % (B, Q))
    device = "cuda"
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    d = H * D

    def make():
        q_lin = torch.randn(B, Q, d, device=device, dtype=torch.bfloat16, generator=g)
        q_lin.requires_grad_(True)
        kkv = torch.randn(B, KV, 2 * d, device=device, dtype=torch.bfloat16, generator=g)
        kkv.requires_grad_(True)
        w = torch.randn(d, d, device=device, dtype=torch.bfloat16, generator=g) * (d ** -0.5)
        w.requires_grad_(True)
        bias = torch.randn(d, device=device, dtype=torch.bfloat16, generator=g) * 0.01
        bias.requires_grad_(True)
        gout = torch.randn(B, Q, d, device=device, dtype=torch.bfloat16, generator=g)
        return q_lin, kkv, w, bias, gout

    # Re-seeding gives custom and flash identical data without sharing autograd graphs.
    q_lin_c, kkv_c, w_c, b_c, gout = make()
    g.manual_seed(seed)
    q_lin_r, kkv_r, w_r, b_r, _ = make()

    def forward_custom(q_lin, kkv, w, b):
        q2 = q_lin.view(B, Q, H, D).transpose(1, 2)
        kk, vv = kkv.chunk(2, -1)
        k2 = kk.view(B, KV, H, D).transpose(1, 2)
        v2 = vv.view(B, KV, H, D).transpose(1, 2)
        y = xattn_triton(q2, k2, v2, out_layout="bshd")
        assert y.is_contiguous() and y.shape == (B, Q, H, D)
        y_flat = y.reshape(B, Q, d)
        assert y_flat.data_ptr() == y.data_ptr(), "BSHD reshape must be zero-copy"
        return F.linear(y_flat, w, b)

    def forward_flash(q_lin, kkv, w, b):
        q2 = q_lin.view(B, Q, H, D).transpose(1, 2)
        kk, vv = kkv.chunk(2, -1)
        k2 = kk.view(B, KV, H, D).transpose(1, 2)
        v2 = vv.view(B, KV, H, D).transpose(1, 2)
        y = _flash_sdpa(q2, k2, v2)
        # This is the copy we want to eliminate in fastpath production:
        y_flat = y.transpose(1, 2).reshape(B, Q, d)
        return F.linear(y_flat, w, b)

    out_c = forward_custom(q_lin_c, kkv_c, w_c, b_c)
    out_r = forward_flash(q_lin_r, kkv_r, w_r, b_r)
    if triton_state()["broken"]:
        raise SystemExit("Triton kernel failed and fell back: %s" % triton_state()["last_error"])
    out_c.backward(gout)
    out_r.backward(gout)

    res = [
        _diff_metrics("out_lin", out_c, out_r),
        _diff_metrics("dQ_lin", q_lin_c.grad, q_lin_r.grad),
        _diff_metrics("dKKV", kkv_c.grad, kkv_r.grad),
        _diff_metrics("dW", w_c.grad, w_r.grad),
        _diff_metrics("db", b_c.grad, b_r.grad),
    ]
    assert q_lin_c.grad.is_contiguous(), "dQ_lin should arrive contiguous (zero-copy path)"
    bad = [r for r in res if (not r["finite"]) or r["rel_l2"] > 0.03]
    print("  %s" % ("PASS" if not bad else "FAIL"))
    return not bad


def run_fallback_test(B=1, H=2, Q=257, KV=16, D=96, seed=99):
    print("\n=== fallback (SDPA/math) parity B=%d H=%d Q=%d ===" % (B, H, Q))
    device = "cuda"
    q_data, kv_data, g_bhsd, g_bshd = _make_raw_data(B, H, Q, KV, D, seed, device, "chunk")
    for out_layout in ("bshd", "bhsd"):
        qc, kc, vc = _build_leaves(q_data, kv_data, "chunk", B, H, KV, D)
        qr, kr, vr = _build_leaves(q_data, kv_data, "chunk", B, H, KV, D)
        yc = xattn_sdpa_fallback(qc, kc, vc, out_layout=out_layout)
        yc_bhsd = yc.transpose(1, 2) if out_layout == "bshd" else yc
        yr = _flash_sdpa(qr, kr, vr)
        yc.backward(g_bshd if out_layout == "bshd" else g_bhsd)
        yr.backward(g_bhsd)
        res = [
            _diff_metrics("output", yc_bhsd, yr),
            _diff_metrics("dQ", qc.grad, qr.grad),
            _diff_metrics("dK", kc.grad, kr.grad),
            _diff_metrics("dV", vc.grad, vr.grad),
        ]
        bad = [r for r in res if (not r["finite"]) or r["rel_l2"] > 0.03]
        print("  out_layout=%s %s" % (out_layout, "PASS" if not bad else "FAIL"))
        if bad:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--Q", type=int, default=6826)
    ap.add_argument("--KV", type=int, default=16)
    ap.add_argument("--D", type=int, default=96)
    ap.add_argument("--kv-layout", choices=["both", "chunk", "separate"], default="both")
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--fp32-ref", action="store_true")
    ap.add_argument("--skip-layout-test", action="store_true")
    ap.add_argument("--skip-fallback-test", action="store_true")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (run on the RTX 6000 Ada host)")
    if a.KV != 16 or a.D != 96:
        raise SystemExit("script tests the specialized KV=16, D=96 kernel")
    st = triton_state()
    print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__,
          "cuda", torch.version.cuda, flush=True)
    print("triton_state", st, flush=True)
    if not st["has_triton"]:
        raise SystemExit("Triton is not importable; parity test needs bundled Triton")
    if st["env_disable"]:
        raise SystemExit("NCM_XATTN_TRITON=0 forces fallback; unset it for kernel parity")

    ok = True
    layouts = ["chunk", "separate"] if a.kv_layout == "both" else [a.kv_layout]
    for kv_layout in layouts:
        for out_layout in ("bshd", "bhsd"):
            ok = run_full_parity(a.B, a.H, a.Q, a.KV, a.D, kv_layout=kv_layout,
                                 out_layout=out_layout, tol=a.tol,
                                 fp32_ref=a.fp32_ref) and ok
            if triton_state()["broken"]:
                raise SystemExit("Triton broke mid-test: %s" % triton_state()["last_error"])
    if not a.skip_layout_test:
        ok = run_layout_integration(a.B, a.H, a.Q, a.KV, a.D) and ok
        if triton_state()["broken"]:
            raise SystemExit("Triton broke mid-test: %s" % triton_state()["last_error"])
    if not a.skip_fallback_test:
        ok = run_fallback_test(1, 2, 257, a.KV, a.D) and ok

    print("\nOVERALL_PASS" if ok else "\nOVERALL_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
