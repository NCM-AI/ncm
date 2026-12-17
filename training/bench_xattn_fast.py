"""Benchmark variants for exp22 xattn-aligned training (architecture preserved).

Usage on pod:
  HF_TOKEN=... python -u exp/bench_xattn_fast.py --configs base,bs16,bs32 ...
  HF_TOKEN=... python -u exp/bench_xattn_fast.py --profile
"""
import argparse
import copy
import json
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp6_text_xattn as E6  # noqa
from infer_opt import K_HIRES, TX  # noqa

DEV = "cuda"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
CACHE = "/workspace/ncm/cache"
CKPT = os.environ.get("BENCH_CKPT", "/marimo/hirespar_512_xattn_aligned_40k.pt")


def build():
    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    tc = E6.TextCond()
    tc.load_state_dict(sd["textcond"])
    net.to(DEV).train(); tc.to(DEV).train()
    print("ckpt step", sd.get("step"), flush=True)
    return net, tc, copy.deepcopy((net.state_dict(), tc.state_dict()))


def load_data():
    t0 = time.time()
    codes = np.load(CACHE + "/codes.npy")
    toks = np.load(CACHE + "/toks.npy")
    print("data", codes.shape, toks.shape, "%.1fs" % (time.time() - t0), flush=True)
    return codes, toks


def make_batch(codes, toks, idx):
    x = torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True)
    tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True)
    return x, tk


def run(cfg, net, tc, codes, toks, params, weights0):
    bs = cfg.get("bs", 8)
    iters = cfg.get("iters", 6)
    warm = cfg.get("warm", 2)
    net.load_state_dict(weights0[0]); tc.load_state_dict(weights0[1])
    net.train(); tc.train()
    ps = list(net.parameters()) + list(tc.parameters())
    fused = cfg.get("fused", False)
    opt = torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=fused)
    fn = E6.loss_fn
    if cfg.get("compile"):
        mode = cfg["compile"]
        fn = torch.compile(E6.loss_fn, mode=mode, dynamic=False)
    rng = np.random.RandomState(1234)
    idxs = [rng.randint(0, len(codes), bs) for _ in range(warm + iters)]
    # fixed batch for CE parity
    torch.manual_seed(1234)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ce0 = float(fn(net, tc, *make_batch(codes, toks, idxs[0])))
    torch.cuda.synchronize()
    # warmup (also triggers compile)
    t0 = time.time()
    for i in range(warm):
        x, tk = make_batch(codes, toks, idxs[i])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fn(net, tc, x, tk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not cfg.get("noclip"):
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
    torch.cuda.synchronize()
    tw = time.time() - t0
    ts = []
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(warm, warm + iters):
        x, tk = make_batch(codes, toks, idxs[i])
        ev0 = torch.cuda.Event(True); ev1 = torch.cuda.Event(True)
        ev0.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fn(net, tc, x, tk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not cfg.get("noclip"):
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        ev1.record()
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1) / 1000.0)
    wall = time.time() - t0
    ts = np.array(ts)
    mem = torch.cuda.max_memory_allocated() / 1e9
    res = dict(name=cfg["name"], bs=bs, step_s=float(np.median(ts)),
               gpu_s_per_step=float(ts.mean()), samples_s=float(bs / np.median(ts)),
               ce=ce0, compile_warm_s=tw, peak_gb=mem,
               min_ms=float(ts.min() * 1e3), max_ms=float(ts.max() * 1e3))
    print(json.dumps(res), flush=True)
    del opt
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="base")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--matmul-high", action="store_true")
    ap.add_argument("--flash", action="store_true")
    a = ap.parse_args()

    if a.matmul_high:
        torch.set_float32_matmul_precision("high")
    if a.flash:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        sdpa_kernel([SDPBackend.FLASH_ATTENTION]).__enter__()

    net, tc, w0 = build()
    codes, toks = load_data()

    if a.profile:
        ps = list(net.parameters()) + list(tc.parameters())
        opt = torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.95))
        rng = np.random.RandomState(1)
        idxs = [rng.randint(0, len(codes), 8) for _ in range(6)]
        for i in range(3):
            x, tk = make_batch(codes, toks, idxs[i])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = E6.loss_fn(net, tc, x, tk)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for i in range(3, 6):
                x, tk = make_batch(codes, toks, idxs[i])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = E6.loss_fn(net, tc, x, tk)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18))
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12))
        return

    cfgs = []
    for c in a.configs.split(","):
        c = c.strip()
        if not c:
            continue
        d = dict(iters=a.iters)
        if c == "base":
            d.update(name="base_bs8", bs=8)
        elif c.startswith("bs"):
            n = int(c[2:].split("+")[0])
            d.update(name=c, bs=n)
        else:
            d.update(name=c, bs=8)
        if "+fused" in c:
            d["fused"] = True
        if "+comp" in c:
            d["compile"] = "default"
        if "+cudag" in c:
            d["compile"] = "reduce-overhead"
        if "+noclip" in c:
            d["noclip"] = True
        cfgs.append(d)

    out = []
    for cfg in cfgs:
        try:
            out.append(run(cfg, net, tc, codes, toks, None, w0))
        except Exception as ex:
            print("FAIL", cfg["name"], repr(ex)[:300], flush=True)
            torch.cuda.empty_cache()
    print("SUMMARY", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
