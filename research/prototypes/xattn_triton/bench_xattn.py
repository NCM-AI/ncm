"""GPU microbenchmark: torch SDPA FLASH vs custom Triton cross-attention.

Production shape: B=2 (and B=4), H=16, Q=6826, KV=16, D=96, bf16, with the
same non-contiguous input strides as fastpath (q BSHD-memory viewed BHSD;
k/v chunked contiguous projection output transposed BHSD).

Run on the RTX 6000 Ada host:

    python logs/research_xattn_triton/bench_xattn.py
    python logs/research_xattn_triton/bench_xattn.py --sweep
    python logs/research_xattn_triton/bench_xattn.py --B 2,4 --iters 100 \
        --configs "64,64,8,4,4,1;128,64,8,8,4,1;128,128,16,8,8,1"

Config string: block_q_fwd,block_q_bwd,split_q,warps_fwd,warps_bwd,num_stages.
Timing uses CUDA events around each call (fwd only under no_grad; fwd+bwd builds
a fresh autograd graph and calls backward with a random upstream gradient each
iteration).  Per-step estimate multiplies per-call ms by 54 calls/step
(27 layers x 2 accum microbatches, the RTX 6000 Ada bs2 accum2 config).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from xattn_triton import xattn_triton, triton_state

DEFAULT_CONFIGS = [(128, 64, 8, 8, 4, 1)]
SWEEP_CONFIGS = [
    (64, 64, 8, 4, 4, 1),
    (128, 64, 8, 8, 4, 1),
    (128, 64, 8, 8, 8, 1),
    (128, 64, 4, 8, 4, 1),
    (128, 64, 16, 8, 4, 1),
    (128, 32, 8, 8, 4, 1),
    (128, 128, 16, 8, 8, 1),
    (64, 32, 8, 4, 4, 1),
]
CALLS_PER_STEP_BS2_ACCUM2 = 54  # 27 layers * 2 microbatches


def parse_configs(text):
    out = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = tuple(int(x.strip()) for x in part.split(","))
        if len(vals) != 6:
            raise ValueError("config must have 6 comma-separated ints: %r" % part)
        out.append(vals)
    return out


def _flash_ctx():
    from torch.nn.attention import sdpa_kernel, SDPBackend
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION])


def _make_bench_tensors(B, H, Q, KV, D, seed=123, device="cuda"):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q_data = torch.randn(B, Q, H * D, device=device, dtype=torch.bfloat16, generator=g)
    kkv_data = torch.randn(B, KV, 2 * H * D, device=device, dtype=torch.bfloat16, generator=g)
    g_bhsd = torch.randn(B, H, Q, D, device=device, dtype=torch.bfloat16, generator=g)
    g_bshd = g_bhsd.transpose(1, 2).contiguous()

    def leaves():
        q = q_data.view(B, Q, H, D).transpose(1, 2).detach().requires_grad_(True)
        kk, vv = kkv_data.chunk(2, -1)
        k = kk.view(B, KV, H, D).transpose(1, 2).detach().requires_grad_(True)
        v = vv.view(B, KV, H, D).transpose(1, 2).detach().requires_grad_(True)
        return q, k, v

    return leaves(), leaves(), g_bhsd, g_bshd


def _time_cuda(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / float(iters)


def _make_flash_fns(q, k, v, g_bhsd):
    def fwd():
        with torch.no_grad():
            with _flash_ctx():
                return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    def fwd_bwd():
        q.grad = k.grad = v.grad = None
        with _flash_ctx():
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y.backward(g_bhsd)

    return fwd, fwd_bwd


def _make_custom_fns(q, k, v, g_bhsd, g_bshd, cfg, out_layout):
    bf, bw, sp, wf, wb, ns = cfg
    kwargs = dict(out_layout=out_layout, block_q_fwd=bf, block_q_bwd=bw,
                  split_q=sp, num_warps_fwd=wf, num_warps_bwd=wb, num_stages=ns)
    g = g_bshd if out_layout == "bshd" else g_bhsd

    def fwd():
        with torch.no_grad():
            return xattn_triton(q, k, v, **kwargs)

    def fwd_bwd():
        q.grad = k.grad = v.grad = None
        y = xattn_triton(q, k, v, **kwargs)
        y.backward(g)

    return fwd, fwd_bwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", default="2,4", help="comma-separated batch sizes")
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--Q", type=int, default=6826)
    ap.add_argument("--KV", type=int, default=16)
    ap.add_argument("--D", type=int, default=96)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out-layout", choices=["bshd", "bhsd"], default="bshd")
    ap.add_argument("--configs", default=None,
                    help="semicolon-separated bf,bw,split,wf,wb,stages list")
    ap.add_argument("--sweep", action="store_true", help="use built-in config sweep")
    ap.add_argument("--json", default=None, help="optional path to write JSON results")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (run on the RTX 6000 Ada host)")
    if a.KV != 16 or a.D != 96:
        raise SystemExit("benchmark targets specialized KV=16, D=96 kernel")
    st = triton_state()
    print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__,
          "cuda", torch.version.cuda, "triton_state", st, flush=True)
    if not st["has_triton"]:
        raise SystemExit("Triton is not importable; benchmark needs bundled Triton")
    if st["env_disable"]:
        raise SystemExit("NCM_XATTN_TRITON=0 forces fallback; unset it for kernel benchmark")

    if a.configs:
        configs = parse_configs(a.configs)
    elif a.sweep:
        configs = SWEEP_CONFIGS
    else:
        configs = DEFAULT_CONFIGS

    records = []
    for B in [int(x) for x in a.B.split(",") if x.strip()]:
        print("\n=== B=%d H=%d Q=%d KV=%d D=%d out_layout=%s ==="
              % (B, a.H, a.Q, a.KV, a.D, a.out_layout), flush=True)
        # Measure flash once per B; custom per config.
        (qc, kc, vc), (qr, kr, vr), g_bhsd, g_bshd = _make_bench_tensors(
            B, a.H, a.Q, a.KV, a.D, seed=123 + B)
        flash_fwd_fn, flash_fb_fn = _make_flash_fns(qr, kr, vr, g_bhsd)
        try:
            flash_fwd = _time_cuda(flash_fwd_fn, a.warmup, a.iters)
            flash_fb = _time_cuda(flash_fb_fn, a.warmup, a.iters)
        except Exception as exc:
            raise SystemExit("flash SDPA failed on this GPU: %s: %s"
                             % (type(exc).__name__, str(exc)[:200]))
        print("flash   fwd=%8.4f ms  fwd+bwd=%8.4f ms  (x54=%7.2f ms/step)"
              % (flash_fwd, flash_fb, flash_fb * CALLS_PER_STEP_BS2_ACCUM2), flush=True)
        for cfg in configs:
            print("  running config bf,bw,split,wf,wb,stages=%s ..." % (cfg,), flush=True)
            cust_fwd_fn, cust_fb_fn = _make_custom_fns(
                qc, kc, vc, g_bhsd, g_bshd, cfg, a.out_layout)
            cust_fwd = _time_cuda(cust_fwd_fn, a.warmup, a.iters)
            if triton_state()["broken"]:
                raise SystemExit("custom Triton forward failed and fell back: %s"
                                 % triton_state()["last_error"])
            cust_fb = _time_cuda(cust_fb_fn, a.warmup, a.iters)
            if triton_state()["broken"]:
                raise SystemExit("custom Triton backward failed and fell back: %s"
                                 % triton_state()["last_error"])
            bwd_est = cust_fb - cust_fwd
            saving = (flash_fb - cust_fb) * CALLS_PER_STEP_BS2_ACCUM2
            rec = {
                "B": B, "H": a.H, "Q": a.Q, "KV": a.KV, "D": a.D,
                "out_layout": a.out_layout, "config": list(cfg),
                "flash_fwd_ms": flash_fwd, "flash_fb_ms": flash_fb,
                "custom_fwd_ms": cust_fwd, "custom_fb_ms": cust_fb,
                "custom_bwd_ms_est": bwd_est,
                "fwd_speedup": flash_fwd / cust_fwd,
                "fb_speedup": flash_fb / cust_fb,
                "custom_fb_x54_ms": cust_fb * CALLS_PER_STEP_BS2_ACCUM2,
                "flash_fb_x54_ms": flash_fb * CALLS_PER_STEP_BS2_ACCUM2,
                "saving_x54_ms": saving,
            }
            records.append(rec)
            print("custom  cfg=%-22s fwd=%8.4f ms (%.2fx)  fwd+bwd=%8.4f ms (%.2fx)"
                  "  bwd~%.4f ms  x54=%7.2f ms/step  saving=%+7.2f ms/step"
                  % (cfg, cust_fwd, rec["fwd_speedup"], cust_fb, rec["fb_speedup"],
                     bwd_est, rec["custom_fb_x54_ms"], saving), flush=True)
            del cust_fwd_fn, cust_fb_fn
        del qc, kc, vc, qr, kr, vr, g_bhsd, g_bshd
        torch.cuda.empty_cache()

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print("\nwrote", a.json)


if __name__ == "__main__":
    main()
