"""PROFILING PROFUNDO do NCM (treino E inferencia) — acha o que mais suga tempo.

Objetivo: quantificar, no MESMO device (A10G), onde o tempo vai:
  * % de tempo em GAPS (GPU ociosa entre kernels) vs compute;
  * top kernels por tempo de GPU;
  * syncs de host (.item(), .cpu(), cudaStreamSynchronize);
  * roofline (TFLOPS atingido vs pico pratico medido do device).

Metodo: torch.profiler com CUDA -> exporta chrome trace -> analisa os intervalos
dos kernels no container (merge de intervalos => busy vs wall). Nao precisa de rede.

Uso (no pod, com os .py no /tmp):
    python prof_deep.py infer --sz 1024 --runs 3
    python prof_deep.py train --sz 512 --down 32 --dw 768 --nl 14 --nh 12 --steps 30
    python prof_deep.py peak
    python prof_deep.py vq --sz 1024

Saida: linhas "PROF_JSON {...}" + tabelas legiveis.
"""
import argparse
import json
import logging
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

logging.getLogger("torch._inductor").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CU = DEV == "cuda"


# --------------------------------------------------------------------------- #
# analise de trace: busy vs gaps, top kernels, syncs                           #
# --------------------------------------------------------------------------- #
def analyze_trace(path, topn=18):
    j = json.load(open(path))
    ev = j["traceEvents"]
    gpu = []           # (ts, dur, name) de kernels + memcpy/memset na GPU
    top = {}
    nk = 0
    syncs = 0
    launches = 0
    memcpys = 0
    kind_time = {}
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        dur = e.get("dur", 0)
        name = e.get("name", "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu.append((e["ts"], dur, name))
            top[name] = top.get(name, 0) + dur
            kind_time[cat] = kind_time.get(cat, 0) + dur
            if cat == "kernel":
                nk += 1
        elif cat == "cuda_runtime":
            if "Synchronize" in name:
                syncs += 1
            elif "LaunchKernel" in name:
                launches += 1
            elif "Memcpy" in name:
                memcpys += 1
    if not gpu:
        return {"n_kernels": 0}
    gpu.sort()
    # merge de intervalos
    busy = 0
    cs, ce = gpu[0][0], gpu[0][0] + gpu[0][1]
    for ts, dur, _ in gpu[1:]:
        s, e2 = ts, ts + dur
        if s <= ce:
            ce = max(ce, e2)
        else:
            busy += ce - cs
            cs, ce = s, e2
    busy += ce - cs
    span = (gpu[-1][0] + gpu[-1][1]) - gpu[0][0]
    gap_us = max(span - busy, 0)
    topitems = sorted(top.items(), key=lambda kv: -kv[1])[:topn]
    nsync_per_sync = syncs
    return {
        "n_kernels": nk,
        "n_launches": launches,
        "n_memcpy": memcpys,
        "n_sync": syncs,
        "span_ms": span / 1e3,
        "busy_ms": busy / 1e3,
        "gap_ms": gap_us / 1e3,
        "gap_pct": 100.0 * gap_us / span if span else 0.0,
        "mean_kernel_us": (busy / nk) if nk else 0.0,
        "kind": {k: round(v / 1e3, 3) for k, v in kind_time.items()},
        "top": [{"name": n[:70], "ms": round(v / 1e3, 3), "pct": round(100.0 * v / busy, 2)}
                for n, v in topitems],
    }


def print_analysis(tag, a):
    print("---- %s ----" % tag, flush=True)
    if not a.get("n_kernels"):
        print("  (sem kernels no trace)", flush=True)
        return
    print("  wall(span)=%.3fms  gpu_busy=%.3fms  GAP=%.3fms (%.1f%%)  kernels=%d  launches=%d  syncs=%d"
          % (a["span_ms"], a["busy_ms"], a["gap_ms"], a["gap_pct"], a["n_kernels"], a["n_launches"], a["n_sync"]),
          flush=True)
    print("  mean_kernel=%.1fus  kind(kernel/memcpy/memset ms)=%s"
          % (a["mean_kernel_us"], a["kind"]), flush=True)
    print("  top kernels (ms, %):", flush=True)
    for k in a["top"]:
        print("    %8.3f  %5.1f%%  %s" % (k["ms"], k["pct"], k["name"]), flush=True)


# --------------------------------------------------------------------------- #
# roofline: pico pratico do device                                             #
# --------------------------------------------------------------------------- #
def cmd_peak():
    out = {}
    if not CU:
        return out
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        try:
            a = torch.randn(8192, 8192, device=DEV, dtype=dt)
            b = torch.randn(8192, 8192, device=DEV, dtype=dt)
            for _ in range(3):
                a @ b
            torch.cuda.synchronize()
            t = time.time()
            n = 10
            for _ in range(n):
                a @ b
            torch.cuda.synchronize()
            dt_s = (time.time() - t) / n
            tf = 2 * 8192 ** 3 / dt_s / 1e12
            out[str(dt).replace("torch.", "")] = round(tf, 1)
            print("  matmul 8192^3 %-14s %8.2f TFLOPS" % (dt, tf), flush=True)
            del a, b
        except Exception as e:
            print("  matmul %s falhou %s" % (dt, str(e)[:60]), flush=True)
    # conv pratica (fp16, channels_last) 256ch @ 256^2 -> igual ao decoder
    try:
        x = torch.randn(4, 128, 256, 256, device=DEV).half().to(memory_format=torch.channels_last)
        c = nn.Conv2d(128, 128, 3, 1, 1).half().to(DEV).to(memory_format=torch.channels_last)
        for _ in range(3):
            c(x)
        torch.cuda.synchronize()
        t = time.time()
        n = 20
        for _ in range(n):
            c(x)
        torch.cuda.synchronize()
        dt_s = (time.time() - t) / n
        macs = 4 * 128 * 128 * 256 * 256 * 9
        tf = 2 * macs / dt_s / 1e12
        out["conv_fp16_tflops"] = round(tf, 1)
        print("  conv 128->128 @256^2 fp16 %8.2f TFLOPS" % tf, flush=True)
        # bench fp32
        xf = x.float().contiguous(memory_format=torch.channels_last)
        cf = nn.Conv2d(128, 128, 3, 1, 1).float().to(DEV).to(memory_format=torch.channels_last)
        for _ in range(3):
            cf(xf)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(n):
            cf(xf)
        torch.cuda.synchronize()
        d2 = (time.time() - t) / n
        out["conv_fp32_tflops"] = round(2 * macs / d2 / 1e12, 1)
        print("  conv 128->128 @256^2 fp32 %8.2f TFLOPS" % (2 * macs / d2 / 1e12), flush=True)
    except Exception as e:
        print("  conv peak falhou %s" % str(e)[:80], flush=True)
    try:
        out["gpu"] = torch.cuda.get_device_name(0)
        out["mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:
        pass
    print("PEAK_JSON " + json.dumps(out), flush=True)
    return out


# --------------------------------------------------------------------------- #
# INFERENCIA                                                                   #
# --------------------------------------------------------------------------- #
def _profile_call(fn, n, tag, extra=None):
    for _ in range(2):
        fn()
    if CU:
        torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if CU else [])
    with profile(activities=acts) as prof:
        for _ in range(n):
            fn()
        if CU:
            torch.cuda.synchronize()
    path = "/tmp/_trace_%s.json" % tag
    try:
        prof.export_chrome_trace(path)
        a = analyze_trace(path)
    except Exception as e:
        print("  trace err %s" % str(e)[:120], flush=True)
        a = {}
    print_analysis(tag, a)
    if extra:
        a.update(extra)
    return a


def _timeit(fn, runs=5, warm=2):
    for _ in range(warm):
        fn()
    if CU:
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(runs):
            fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / 1e3 / runs
    t = time.time()
    for _ in range(runs):
        fn()
    return (time.time() - t) / runs


def cmd_infer(sz, runs, local_dir):
    import copy
    from infer_opt import load_image_model, _amp_ctx, cfg_for
    from scale_par import ParGen
    from scale_par_fast import FastParGen
    if local_dir:
        os.environ["NCM_LOCAL_DIR"] = local_dir
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    cf, vq, net = load_image_model(sz, DEV)
    vq.eval(); net.eval()
    print("=== INFER sz=%d LSUM=%d G=%d device=%s ===" % (sz, cf["lsum"], cf["g"], torch.cuda.get_device_name(0)), flush=True)
    out = {"sz": sz, "lsum": cf["lsum"], "device": torch.cuda.get_device_name(0)}

    # 1) baseline ParGen eager fp32
    pg = ParGen(net, cf)
    t = _timeit(lambda: pg.gen(B=1, seed=0), 3)
    out["pargen_fp32_ms"] = t * 1e3
    print("  ParGen fp32        : %8.3f ms" % (t * 1e3), flush=True)
    out["prof_pargen_fp32"] = _profile_call(lambda: pg.gen(B=1, seed=0), 3, "pargen")

    # 2) FastParGen eager fp32
    fg = FastParGen(net, cf, amp=None)
    t = _timeit(lambda: fg.gen(B=1, seed=0), 3)
    out["fast_eager_fp32_ms"] = t * 1e3
    print("  FastParGen eager   : %8.3f ms" % (t * 1e3), flush=True)
    out["prof_fast_eager"] = _profile_call(lambda: fg.gen(B=1, seed=0), 3, "fast_eager")

    # 3) FastParGen graph bf16 (atual melhor)
    fgb = FastParGen(net, cf, compile_scale=True, compile_mode="reduce-overhead", amp="bf16")

    def run_graph():
        with _amp_ctx(DEV, "bf16"):
            return fgb.gen(B=1, seed=0)
    t = _timeit(run_graph, 5)
    out["fast_graph_bf16_ms"] = t * 1e3
    print("  FastParGen graph   : %8.3f ms" % (t * 1e3), flush=True)
    out["prof_fast_graph"] = _profile_call(run_graph, 5, "fast_graph")

    # 3b) max-autotune
    try:
        fga = FastParGen(net, cf, compile_scale=True, compile_mode="max-autotune-no-cudagraphs", amp="bf16")
        with _amp_ctx(DEV, "bf16"):
            t = _timeit(lambda: fga.gen(B=1, seed=0), 3)
        out["fast_maxautotune_ms"] = t * 1e3
        print("  FastParGen maxauto : %8.3f ms" % (t * 1e3), flush=True)
    except Exception as e:
        print("  maxautotune falhou %s" % str(e)[:80], flush=True)

    # 4) per-scale timing (graph) com sync por escala (isolando overhead python)
    try:
        with _amp_ctx(DEV, "bf16"):
            fgb.gen(B=1, seed=0)
            _, ts = fgb.gen_timed(B=1, seed=0, greedy=True)
        out["per_scale_graph_ms"] = ts
        print("  per-scale (graph)  : %s sum=%.2f" % (["%.2f" % x for x in ts], sum(ts)), flush=True)
    except Exception as e:
        print("  gen_timed falhou %s" % str(e)[:80], flush=True)

    # 5) AMP dt check
    print("PROF_JSON " + json.dumps(out), flush=True)
    return out, (cf, vq, net)


def cmd_vq(sz, runs, local_dir):
    import copy
    from infer_opt import load_image_model, VQ, _amp_ctx
    if local_dir:
        os.environ["NCM_LOCAL_DIR"] = local_dir
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    cf, vq, net = load_image_model(sz, DEV)
    vq.eval()
    g = cf["g"]
    idx = torch.randint(0, 256, (1, g, g), device=DEV)
    out = {}
    print("=== VQ decode sz=%d G=%d ===" % (sz, g), flush=True)
    with torch.inference_mode():
        t = _timeit(lambda: vq.decode(idx), 5)
    out["vq_fp32_ms"] = t * 1e3
    print("  vq fp32            : %8.3f ms" % (t * 1e3), flush=True)
    out["prof_vq_fp32"] = _profile_call(lambda: vq.decode(idx), 3, "vq_fp32")

    # fast: fp16 + channels_last + inductor max-autotune
    vq2 = VQ(cf).to(DEV); vq2.load_state_dict(vq.state_dict()); vq2.eval()
    vq2 = vq2.half().to(memory_format=torch.channels_last)
    try:
        vq2.dec = torch.compile(vq2.dec, mode="max-autotune-no-cudagraphs", dynamic=False)
    except Exception as e:
        print("  compile falhou %s" % str(e)[:60], flush=True)
    m = vq2.to_map(vq2.codebook(idx.reshape(-1)))
    m = m.half().contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        t = _timeit(lambda: vq2.dec(m), 5)
    out["vq_fast_ms"] = t * 1e3
    print("  vq fp16+CL+inductor: %8.3f ms" % (t * 1e3), flush=True)
    with torch.inference_mode():
        out["prof_vq_fast"] = _profile_call(lambda: vq2.dec(m), 3, "vq_fast")

    # per-op breakdown of the decoder (individual layers, fp16 CL)
    print("  -- decoder por camada (fp16+CL, ms) --", flush=True)
    layers = []
    x = m
    names = []
    for i, mod in enumerate(vq2.dec):
        layers.append(mod); names.append(type(mod).__name__)
    cur = m
    for i, mod in enumerate(vq2.dec):
        t1 = _timeit(lambda _m=mod, _x=cur: _m(_x), 5)
        print("    [%2d] %-16s %8.3f ms  shape %s" % (i, type(mod).__name__, t1 * 1e3, tuple(cur.shape)), flush=True)
        with torch.inference_mode():
            cur = mod(cur)
    out["gpu"] = torch.cuda.get_device_name(0)
    print("PROF_VQ_JSON " + json.dumps(out), flush=True)
    return out


# --------------------------------------------------------------------------- #
# TREINO                                                                       #
# --------------------------------------------------------------------------- #
def _build_tx(lsum, scales, dw, nl, nh, dev):
    K = 256
    CLS = K
    LEV = torch.cat([torch.full((s * s,), k) for k, s in enumerate(scales)]).long().to(dev)
    POS = torch.arange(lsum + 1).to(dev)

    class FastTX(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(K + 1, dw)
            self.lev = nn.Embedding(len(scales), dw)
            self.pos = nn.Embedding(lsum + 1, dw)
            layer = nn.TransformerEncoderLayer(dw, nh, 4 * dw, batch_first=True, norm_first=True,
                                               dropout=0.1, activation="gelu")
            self.blocks = nn.TransformerEncoder(layer, nl)
            self.ln = nn.LayerNorm(dw)
            self.head = nn.Linear(dw, K)

        def forward(self, codes):
            B, L = codes.shape
            ce = self.tok(codes) + self.lev(LEV)[None, :L] + self.pos(POS[1:L + 1])[None]
            cl = (self.tok.weight[CLS] + self.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
            x = torch.cat([cl, ce], 1)
            for lyr in self.blocks.layers:
                h = lyr.norm1(x)
                B2, L2, _ = h.shape
                nhh = lyr.self_attn.num_heads
                qkv = F.linear(h, lyr.self_attn.in_proj_weight, lyr.self_attn.in_proj_bias)
                q, k, v = qkv.chunk(3, dim=-1)
                q = q.view(B2, L2, nhh, -1).transpose(1, 2)
                k = k.view(B2, L2, nhh, -1).transpose(1, 2)
                v = v.view(B2, L2, nhh, -1).transpose(1, 2)
                dp = lyr.dropout1.p if lyr.training else 0.0
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
                y = y.transpose(1, 2).reshape(B2, L2, -1)
                x = x + lyr.dropout1(lyr.self_attn.out_proj(y))
                h = lyr.norm2(x)
                x = x + lyr.dropout2(lyr.linear2(lyr.dropout(lyr.activation(lyr.linear1(h)))))
            return self.head(self.ln(x))

    return FastTX().to(dev)


def _tx_flops(lsum, dw, nl, nh, bs):
    # MACs aprox (fwd): linear 12*B*L*d^2 por camada + attn ~ B*L^2*d (causal)
    macs = nl * (12 * bs * lsum * dw * dw + bs * lsum * lsum * dw)
    return 2 * macs


def cmd_train(sz, down, dw, nl, nh, steps, bs_list, local_dir):
    import numpy as np
    G = sz // down
    SCALES = [1 << i for i in range(0, int(round(math.log2(G))) + 1)]
    LSUM = sum(s * s for s in SCALES)
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    print("=== TRAIN sz=%d DOWN=%d G=%d LSUM=%d DW=%d NL=%d NH=%d device=%s ==="
          % (sz, down, G, LSUM, dw, nl, nh, torch.cuda.get_device_name(0)), flush=True)
    net0 = _build_tx(LSUM, SCALES, dw, nl, nh, DEV)
    NV = 2000
    seq_all = torch.randint(0, 256, (NV, LSUM), device=DEV)
    print("  params %.2fM" % (sum(p.numel() for p in net0.parameters()) / 1e6), flush=True)
    out = {"sz": sz, "down": down, "lsum": LSUM, "dw": dw, "nl": nl, "nh": nh,
           "device": torch.cuda.get_device_name(0), "params_m": round(sum(p.numel() for p in net0.parameters()) / 1e6, 2)}

    def run_variant(tag, bs, mode, amp="bf16", profile=False, extra=None):
        import copy
        net = copy.deepcopy(net0)
        fwd = net
        tcomp = 0.0
        if mode:
            t0 = time.time()
            try:
                fwd = torch.compile(net, mode=mode)
            except Exception as e:
                print("  compile falhou %s" % str(e)[:70], flush=True); fwd = net; mode = None
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01, fused=(DEV == "cuda"))
        net.train()
        use_amp = amp in ("bf16", "fp16")
        AMPD = torch.bfloat16 if amp == "bf16" else torch.float16
        g = torch.Generator(device=DEV); g.manual_seed(0)

        def step():
            b = torch.randint(0, NV, (bs,), device=DEV, generator=g)
            tgt = seq_all[b]
            with torch.autocast("cuda", dtype=AMPD, enabled=use_amp):
                logits = fwd(tgt[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            return loss

        # warmup (compila)
        t0 = time.time()
        for _ in range(3):
            step()
        if CU:
            torch.cuda.synchronize()
        tcomp = time.time() - t0
        t = _timeit(step, runs=steps, warm=0)
        sps = 1.0 / t
        fl = _tx_flops(LSUM, dw, nl, nh, bs)
        tf = sps * fl / 1e12
        out["%s" % tag] = {"bs": bs, "mode": mode, "amp": amp, "step_s": round(sps, 3),
                           "ms_step": round(t * 1e3, 2), "tflops": round(tf, 1),
                           "compile_warm_s": round(tcomp, 1)}
        print("  %-26s bs=%-3d step/s=%7.3f ms=%7.2f TFLOPS=%6.1f (warm %.0fs)"
              % (tag, bs, sps, t * 1e3, tf, tcomp), flush=True)
        if profile:
            out["prof_%s" % tag] = _profile_call(step, 5, "tr_%s" % tag)
        del net, fwd, opt
        if CU:
            torch.cuda.empty_cache()
        return sps

    run_variant("eager_fp32", 16, None, amp="none")
    run_variant("bf16_eager", 16, None, amp="bf16")
    run_variant("bf16_compile_default", 16, "default", amp="bf16", profile=True)
    run_variant("bf16_compile_reduce", 16, "reduce-overhead", amp="bf16", profile=True)
    run_variant("bf16_maxautotune", 16, "max-autotune-no-cudagraphs", amp="bf16")
    run_variant("bf16_maxautotune_cg", 16, "max-autotune", amp="bf16", profile=True)
    for bs in bs_list:
        if bs != 16:
            run_variant("bf16_compile_bs%d" % bs, bs, "default", amp="bf16")
    print("PROF_TRAIN_JSON " + json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["peak", "infer", "vq", "train", "all"])
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--down", type=int, default=32)
    ap.add_argument("--dw", type=int, default=768)
    ap.add_argument("--nl", type=int, default=14)
    ap.add_argument("--nh", type=int, default=12)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--bs", default="32,64")
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    print("torch %s cudnn %s gpu %s" % (torch.__version__,
          torch.backends.cudnn.version() if CU else "-", torch.cuda.get_device_name(0) if CU else "cpu"), flush=True)
    bs_list = [int(x) for x in a.bs.split(",")]
    if a.cmd in ("peak", "all"):
        cmd_peak()
    if a.cmd == "infer":
        cmd_infer(a.sz, a.runs, a.local_dir)
    elif a.cmd == "vq":
        cmd_vq(a.sz, a.runs, a.local_dir)
    elif a.cmd == "train":
        cmd_train(a.sz, a.down, a.dw, a.nl, a.nh, a.steps, bs_list, a.local_dir)
    elif a.cmd == "all":
        cmd_infer(a.sz, a.runs, a.local_dir)
        cmd_vq(a.sz, a.runs, a.local_dir)
        cmd_train(a.sz, a.down, a.dw, a.nl, a.nh, a.steps, bs_list, a.local_dir)
    print("PROF_DEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
