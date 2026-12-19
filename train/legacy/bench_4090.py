"""Benchmark rapido em GPU unica (RTX 4090 24GB etc): 1B/533M com fast3, bf16_res,
contig, grad_ckpt, AdamW 8-bit, SDPA flash, torch.compile e grad accumulation.

Dados aleatorios na GPU (nao precisa dataset). Mede VRAM pico, step/s, samp/s, MFU.
Ex. (1B bs2 accum4):
  python -u exp/bench_4090.py --d 1536 --nl 27 --nh 16 --tc_nl 27 \
    --bs 2 --accum 4 --steps 20 --warmup 3 --grad-ckpt 1 --optim adamw8bit \
    --sdpa flash --compile default --fast3 1 --bf16-res 1 --contig 1
"""
import argparse
import os
import sys
import time
from contextlib import nullcontext

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("HF_TOKEN", "x")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "opt"))
import torch
import torch.nn.functional as F

import exp6_text_xattn as E6
from infer_opt import K_HIRES, TX
import ncm_fastpath as NF
import ncm_fastpath3 as NF3

log = lambda *a: print(*a, flush=True)


def sdpa_ctx(name):
    if name in ("auto", ""):
        return nullcontext()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    m = {"flash": SDPBackend.FLASH_ATTENTION, "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
         "math": SDPBackend.MATH}
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        m["cudnn"] = SDPBackend.CUDNN_ATTENTION
    return sdpa_kernel([m[name]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--nl", type=int, default=27)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=27)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--optim", default="adamw8bit", choices=["adamw", "adamw8bit"])
    ap.add_argument("--sdpa", default="flash")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--fast3", type=int, default=1)
    ap.add_argument("--bf16-res", type=int, default=1)
    ap.add_argument("--contig", type=int, default=1)
    ap.add_argument("--peak-tf", type=float, default=165.0)
    a = ap.parse_args()
    fl = NF.flops_per_sample(a.d, a.nl, a.tc_nl, a.nh)["train_tflop"]
    log("CONFIG d=%d nl=%d nh=%d tc=%d bs=%d accum=%d grad_ckpt=%d optim=%s sdpa=%s compile=%s fast3=%d bc=%d/%d | %.2f TF/sample | GPU %s mem %.1fGB peak %.0fTF"
        % (a.d, a.nl, a.nh, a.tc_nl, a.bs, a.accum, a.grad_ckpt, a.optim, a.sdpa,
           a.compile, a.fast3, a.bf16_res, a.contig, fl,
           torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9, a.peak_tf))
    torch.manual_seed(0)
    net = TX(K_HIRES, E6.SCALES, E6.LSUM, d=a.d, nl=a.nl, nh=a.nh).cuda().train()
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl).cuda().train()
    ps = list(net.parameters()) + list(tc.parameters())
    if a.optim == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(ps, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    if a.fast3:
        fn0 = lambda net, tc, x, tk: NF3.loss_fn_fast3(
            net, tc, x, tk, scale_weight="equal", bf16_res=bool(a.bf16_res),
            contig=bool(a.contig), grad_ckpt=bool(a.grad_ckpt))
    else:
        fn0 = lambda net, tc, x, tk: NF.loss_fn_fast(
            net, tc, x, tk, scale_weight="equal", bf16_res=bool(a.bf16_res),
            contig=bool(a.contig), grad_ckpt=bool(a.grad_ckpt))
    fn = fn0
    if a.compile not in ("off", ""):
        try:
            fn = torch.compile(fn0, mode=a.compile, dynamic=False)
        except Exception as e:
            log("compile erro:", str(e)[:140])
    x = torch.randint(0, K_HIRES, (a.bs, 5461), device="cuda")
    tk = torch.randn(a.bs, 16, 512, device="cuda", dtype=torch.bfloat16)
    ctx = lambda: sdpa_ctx(a.sdpa)

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            with ctx(), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(net, tc, x, tk) / a.accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        return float(loss) * a.accum

    try:
        t0 = time.time()
        for i in range(a.warmup):
            ce = one_step()
        torch.cuda.synchronize()
        tw = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for i in range(a.steps):
            ce = one_step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        sps = a.steps / dt
        samp = sps * a.bs * a.accum
        mfu = fl * 1e12 * samp / (a.peak_tf * 1e12) * 100.0
        alloc = torch.cuda.max_memory_allocated() / 1e9
        res = torch.cuda.max_memory_reserved() / 1e9
        log("OK warmup %.1fs | %.2f step/s (optimizer steps) | %.3f samp/s | MFU %.1f%% | CE %.4f | vram alloc %.2f reserved %.2f GB"
            % (tw, sps, samp, mfu, ce, alloc, res))
    except Exception as e:
        log("FALHOU:", str(e).split("\n")[0][:200])
        try:
            log("max alloc %.2f reserved %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9,
                                                     torch.cuda.max_memory_reserved() / 1e9))
        except Exception:
            pass


if __name__ == "__main__":
    main()
