"""Benchmark A100 de MFU / backend SDPA / paridade p/ o NCM (P0+P3 do MFU-65-PLAN).

Uso (na A100, dentro de ~/work com cache pronto):
  python -u exp/bench_mfu_a100.py --d 1280 --nl 20 --nh 16 --tc_nl 20 --bs 8 \
      --cache-dir cache --cache-tag old --steps 100 --out bench_533m.json
  python -u exp/bench_mfu_a100.py --d 1536 --nl 28 --nh 16 --tc_nl 24 --bs 4 \
      --cache-dir cache --cache-tag general --short-frac 0.5 --steps 100 --out bench_1b.json

Faz: (1) sonda SDPA (flash/mem_eff/math/cudnn) nos shapes grandes hd=80/96;
(2) paridade CE E6 vs ncm_fastpath (e fast2);
(3) A/B de modos: eager, fast, fast+compile, fast+compile+sdpa...
Reporta step/s, samp/s, MFU corrigido (pico A100 bf16 dense 312 TF), VRAM max.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("HF_TOKEN", "x")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "opt"))

import numpy as np
import torch
import torch.nn.functional as F

import exp6_text_xattn as E6
from infer_opt import K_HIRES, TX
import ncm_fastpath as NF
try:
    import ncm_fastpath2 as NF2
except Exception:
    NF2 = None
try:
    import ncm_fastpath3 as NF3
except Exception:
    NF3 = None

DEV = "cuda"
log = lambda *a: print(*a, flush=True)


def sdpa_ctx(name):
    from contextlib import nullcontext
    if name in (None, "", "auto"):
        return nullcontext()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    m = {"flash": SDPBackend.FLASH_ATTENTION, "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
         "math": SDPBackend.MATH}
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        m["cudnn"] = SDPBackend.CUDNN_ATTENTION
    if name not in m:
        log("backend desconhecido", name)
        return nullcontext()
    return sdpa_kernel([m[name]])


def probe_sdpa(hd, nh, out):
    log("\n=== SDPA probe (hd=%d nh=%d) ===" % (hd, nh))
    B = 1
    shapes = [("scale64_q", 4096, 5462), ("scale64_pre", 1366, 1366), ("scale32_q", 1024, 1366)]
    res = {}
    for tag, Q, K in shapes:
        for bname in ("auto", "flash", "mem_eff", "math", "cudnn"):
            try:
                q = torch.randn(B, nh, Q, hd, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                k = torch.randn(B, nh, K, hd, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                v = torch.randn(B, nh, K, hd, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                with sdpa_ctx(bname):
                    for _ in range(2):
                        y = F.scaled_dot_product_attention(q, k, v, is_causal=(tag == "scale64_pre"))
                        y.sum().backward()
                torch.cuda.synchronize()
                t0 = time.time()
                it = 8
                for _ in range(it):
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=(tag == "scale64_pre"))
                    y.sum().backward()
                    q.grad = k.grad = v.grad = None
                torch.cuda.synchronize()
                ms = (time.time() - t0) / it * 1000
                res["%s/%s" % (tag, bname)] = round(ms, 2)
                log("  %-10s %-8s %.2f ms fwd+bwd" % (tag, bname, ms))
            except Exception as e:
                res["%s/%s" % (tag, bname)] = "ERR:" + str(e).split("\n")[0][:80]
                log("  %-10s %-8s ERRO: %s" % (tag, bname, str(e).split("\n")[0][:100]))
            finally:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    out["sdpa_probe"] = res


def make_batches(a, nb):
    if os.path.exists(os.path.join(a.cache_dir, "codes_%s.npy" % a.cache_tag)):
        C = np.load(os.path.join(a.cache_dir, "codes_%s.npy" % a.cache_tag), mmap_mode="r")
        T = np.load(os.path.join(a.cache_dir, "toks_%s.npy" % a.cache_tag), mmap_mode="r")
        S = None
        sp = os.path.join(a.cache_dir, "toks_s_%s.npy" % a.cache_tag)
        if a.short_frac > 0 and os.path.exists(sp):
            S = np.load(sp, mmap_mode="r")
        g = np.random.default_rng(0)
        bs = []
        for i in range(nb):
            idx = g.integers(0, len(C), a.bs)
            cc = np.array(C[idx], dtype=np.uint8)
            tt = np.array(T[idx], dtype=np.float16)
            if S is not None:
                ms = g.random(a.bs) < a.short_frac
                if ms.any():
                    tt[ms] = S[idx[ms]]
            x = torch.from_numpy(cc).long().to(DEV)
            tk = torch.from_numpy(tt).bfloat16().to(DEV)
            bs.append((x, tk))
        return bs
    log("cache ausente -> batches aleatorios")
    bs = []
    for i in range(nb):
        x = torch.randint(0, K_HIRES, (a.bs, 5461), device=DEV)
        tk = torch.randn(a.bs, 16, 512, device=DEV, dtype=torch.bfloat16)
        bs.append((x, tk))
    return bs


def bench_mode(net, tc, fn, a, batches, sdpa_name, label, out):
    opt = torch.optim.AdamW(list(net.parameters()) + list(tc.parameters()), lr=1e-4,
                            betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    torch.cuda.empty_cache()
    try:
        # warmup (inclui compile)
        t_c = time.time()
        for i in range(max(3, a.warmup)):
            x, tk = batches[i % len(batches)]
            with sdpa_ctx(sdpa_name), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(net, tc, x, tk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(tc.parameters()), 1.0)
            opt.step()
        torch.cuda.synchronize()
        t_warm = time.time() - t_c
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        ce_last = 0.0
        for i in range(a.steps):
            x, tk = batches[i % len(batches)]
            with sdpa_ctx(sdpa_name), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(net, tc, x, tk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(tc.parameters()), 1.0)
            opt.step()
            ce_last = float(loss)
        torch.cuda.synchronize()
        dt = time.time() - t0
        sps = a.steps / dt
        samp = sps * a.bs
        mfu = (a._fl * 1e12 * samp) / 312e12 * 100.0
        alloc = torch.cuda.max_memory_allocated() / 1e9
        res = torch.cuda.max_memory_reserved() / 1e9
        log("%-26s %6.2f step/s %5.2f samp/s MFU %5.1f%% | ce %.4f | alloc %.1f reserved %.1f GB | warm %.1fs"
            % (label, sps, samp, mfu, ce_last, alloc, res, t_warm))
        out["modes"][label] = {"step_s": round(sps, 4), "samp_s": round(samp, 3),
                               "mfu_pct": round(mfu, 2), "ce_last": round(ce_last, 5),
                               "max_alloc_gb": round(alloc, 2), "max_reserved_gb": round(res, 2),
                               "warm_s": round(t_warm, 1)}
    except Exception as e:
        msg = str(e).split("\n")[0][:160]
        log("%-26s FALHOU: %s" % (label, msg))
        out["modes"][label] = {"error": msg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=1280)
    ap.add_argument("--nl", type=int, default=20)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=20)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--cache-tag", default="old")
    ap.add_argument("--short-frac", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--nbatches", type=int, default=8)
    ap.add_argument("--probe", type=int, default=1)
    ap.add_argument("--maxat", type=int, default=0)
    ap.add_argument("--out", default="bench_mfu.json")
    a = ap.parse_args()

    fl = NF.flops_per_sample(a.d, a.nl, a.tc_nl, a.nh)
    a._fl = fl["train_tflop"]
    log("model d=%d nl=%d nh=%d tc_nl=%d bs=%d | %.2f TFLOPs/sample (fwd %.2f, attn %.1f%%)"
        % (a.d, a.nl, a.nh, a.tc_nl, a.bs, a._fl, fl["fwd_tflop"], 100.0 * fl["attn_tflop"] / max(1e-9, fl["fwd_tflop"])))
    log("torch", torch.__version__, "gpu", torch.cuda.get_device_name(0),
        "cap", torch.cuda.get_device_capability(0),
        "mem %.1fGB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
    out = {"config": vars(a), "flops": fl, "modes": {}}
    try:
        del out["config"]["_fl"]
    except Exception:
        pass
    torch.manual_seed(0)
    net = TX(K_HIRES, E6.SCALES, E6.LSUM, d=a.d, nl=a.nl, nh=a.nh).to(DEV).train()
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl).to(DEV).train()
    n_params = sum(p.numel() for p in net.parameters()) + sum(p.numel() for p in tc.parameters())
    out["params"] = n_params
    log("params %.1fM" % (n_params / 1e6))
    batches = make_batches(a, a.nbatches)

    if a.probe:
        probe_sdpa(a.d // a.nh, a.nh, out)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x, tk = batches[0]
        ce_e6 = float(E6.loss_fn(net, tc, x, tk, scale_weight="equal"))
        ce_f = float(NF.loss_fn_fast(net, tc, x, tk, scale_weight="equal"))
        out["parity"] = {"E6": ce_e6, "fast": ce_f, "delta_fast": abs(ce_e6 - ce_f)}
        log("\nparity (fixed batch) E6 %.5f fast %.5f delta %.2e" % (ce_e6, ce_f, abs(ce_e6 - ce_f)))
        for tag, kw in (("fast_bf16res", dict(bf16_res=True)),
                        ("fast_contig", dict(contig=True)),
                        ("fast_bf16res_contig", dict(bf16_res=True, contig=True))):
            try:
                ce = float(NF.loss_fn_fast(net, tc, x, tk, scale_weight="equal", **kw))
                out["parity"][tag] = ce
                out["parity"]["delta_" + tag] = abs(ce_e6 - ce)
                log("parity %-20s %.5f delta %.2e" % (tag, ce, abs(ce_e6 - ce)))
            except Exception as e:
                log("parity %s erro: %s" % (tag, str(e)[:120]))
        if NF2 is not None:
            try:
                ce_f2 = float(NF2.loss_fn_fast2(net, tc, x, tk, scale_weight="equal"))
                out["parity"]["fast2"] = ce_f2
                out["parity"]["delta_fast2"] = abs(ce_e6 - ce_f2)
                log("parity fast2 %.5f delta %.2e" % (ce_f2, abs(ce_e6 - ce_f2)))
            except Exception as e:
                log("fast2 parity erro:", str(e)[:120])
        if NF3 is not None:
            for tag, kw in (("fast3", dict()), ("fast3_bf16res_contig", dict(bf16_res=True, contig=True))):
                try:
                    ce_f3 = float(NF3.loss_fn_fast3(net, tc, x, tk, scale_weight="equal", **kw))
                    out["parity"][tag] = ce_f3
                    out["parity"]["delta_" + tag] = abs(ce_e6 - ce_f3)
                    log("parity %-20s %.5f delta %.2e" % (tag, ce_f3, abs(ce_e6 - ce_f3)))
                except Exception as e:
                    log("fast3 parity %s erro: %s" % (tag, str(e)[:120]))

    from functools import partial
    log("\n=== A/B modos (%d steps cada) ===" % a.steps)
    # A: baseline E6 eager
    bench_mode(net, tc, E6.loss_fn, a, batches, "auto", "eager_E6", out)
    # B: fastpath/fast2/fast3 eager
    bench_mode(net, tc, NF.loss_fn_fast, a, batches, "auto", "fast_eager", out)
    if NF2 is not None:
        bench_mode(net, tc, NF2.loss_fn_fast2, a, batches, "auto", "fast2_eager", out)
    if NF3 is not None:
        bench_mode(net, tc, NF3.loss_fn_fast3, a, batches, "auto", "fast3_eager", out)
    # C: fastpath + compile default (+flash)
    try:
        f_c = torch.compile(NF.loss_fn_fast, mode="default", dynamic=False)
    except Exception as e:
        log("compile erro", str(e)[:120]); f_c = NF.loss_fn_fast
    bench_mode(net, tc, f_c, a, batches, "auto", "fast_compile", out)
    bench_mode(net, tc, f_c, a, batches, "flash", "fast_compile_flash", out)
    # E: bf16 residual + contig (eager)
    fn_bc = partial(NF.loss_fn_fast, bf16_res=True, contig=True)
    bench_mode(net, tc, fn_bc, a, batches, "auto", "fast_bc_eager", out)
    # F/G: fast3 + bf16 residual + contig + compile (+flash)
    if NF3 is not None:
        fn3 = partial(NF3.loss_fn_fast3, bf16_res=True, contig=True)
        try:
            f3_c = torch.compile(fn3, mode="default", dynamic=False)
        except Exception as e:
            log("compile fast3 erro", str(e)[:120]); f3_c = fn3
        bench_mode(net, tc, f3_c, a, batches, "auto", "fast3_bc_compile", out)
        bench_mode(net, tc, f3_c, a, batches, "flash", "fast3_bc_compile_flash", out)
    # H: max-autotune-no-cudagraphs (opcional; lento no compile)
    if getattr(a, "maxat", 0):
        try:
            f_m = torch.compile(NF.loss_fn_fast, mode="max-autotune-no-cudagraphs", dynamic=False)
            bench_mode(net, tc, f_m, a, batches, "auto", "fast_compile_maxat", out)
        except Exception as e:
            log("max-autotune erro", str(e)[:120])
    open(a.out, "w").write(json.dumps(out, indent=1))
    log("SAVED", a.out)


if __name__ == "__main__":
    main()
