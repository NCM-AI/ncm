"""TREINO do TX (coarse->fine) — profiling + caca de gargalos fase 3.

Mede, no MESMO device, o step de treino em variantes robustas (OOM em uma nao derruba
as outras): bf16 eager, fwd compilado (default/reduce-overhead), step INTEIRO
compilado, e CUDA GRAPH MANUAL do step. Reporta step/s, TFLOPS/MFU (pico bf16 medido)
e, via prof_deep, % de GAPS e top kernels.

Uso:
    python _opt/train3.py --sz 512 --down 16 --dw 768 --nl 14 --nh 12 --steps 12
    python _opt/train3.py --sz 1024 --down 32 --dw 384 --nl 6 --nh 6 --steps 12
"""
import argparse
import copy
import gc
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
from prof_deep import _build_tx, _tx_flops, _profile_call, _timeit, DEV, CU  # noqa: E402

PEAK = 66.0


def _mk_opt(net):
    return torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01, fused=(DEV == "cuda"))


def _ce(logits, tgt):
    return F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1))


def run(sz, down, dw, nl, nh, steps, bs_list, use_peak):
    G = sz // down
    SCALES = [1 << i for i in range(0, int(round(math.log2(G))) + 1)]
    LSUM = sum(s * s for s in SCALES)
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    dev = torch.cuda.get_device_name(0)
    print("=== TRAIN3 sz=%d DOWN=%d G=%d LSUM=%d DW=%d NL=%d NH=%d device=%s ==="
          % (sz, down, G, LSUM, dw, nl, nh, dev), flush=True)
    net0 = _build_tx(LSUM, SCALES, dw, nl, nh, DEV)
    NV = 2000
    seq_all = torch.randint(0, 256, (NV, LSUM), device=DEV)
    pm = sum(p.numel() for p in net0.parameters()) / 1e6
    print("  params %.2fM   pico_bf16=%.0f TFLOPS" % (pm, PEAK), flush=True)
    out = {"sz": sz, "down": down, "lsum": LSUM, "dw": dw, "nl": nl, "nh": nh,
           "params_m": round(pm, 2), "device": dev, "peak_tflops": PEAK}

    def report(tag, bs, t, comp_s=0.0, profile=None):
        sps = 1.0 / t
        # _tx_flops devolve FLOPs de FORWARD; treino = fwd + bwd ~ 3x
        tf = 3.0 * sps * _tx_flops(LSUM, dw, nl, nh, bs) / 1e12
        out[tag] = {"bs": bs, "step_s": round(sps, 3), "ms_step": round(t * 1e3, 2),
                    "tflops": round(tf, 1), "mfu": round(100 * tf / PEAK, 1),
                    "compile_s": round(comp_s, 1)}
        print("  %-30s bs=%-3d %7.3f step/s  %7.2f ms  %5.1f TFLOPS  MFU=%4.1f%%"
              % (tag, bs, sps, t * 1e3, tf, 100 * tf / PEAK), flush=True)
        if profile is not None:
            out["prof_" + tag] = profile

    def cleanup(*objs):
        del objs
        gc.collect()
        if CU:
            torch.cuda.empty_cache()

    # ---------------- variante: fwd compilado (puro ou fwd+bwd+opt) ----------
    def run_fwd(tag, mode, bs, do_profile, do_clip=True):
        try:
            net = copy.deepcopy(net0)
            opt = _mk_opt(net)
            net.train()
            fwd = net
            t0 = time.time()
            if mode:
                fwd = torch.compile(net, mode=mode)
            g = torch.Generator(device=DEV); g.manual_seed(0)

            def step():
                b = torch.randint(0, NV, (bs,), device=DEV, generator=g)
                tgt = seq_all[b]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = _ce(fwd(tgt[:, :-1]), tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if do_clip:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            for _ in range(3):
                step()
            if CU:
                torch.cuda.synchronize()
            comp = time.time() - t0
            t = _timeit(step, runs=steps, warm=0)
            pr = _profile_call(step, 5, "tr_" + tag) if do_profile else None
            report(tag, bs, t, comp, pr)
            cleanup(net, opt, fwd)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("  %-30s FALHOU %s" % (tag, str(e)[:100]), flush=True)
            cleanup()

    # ---------------- variante: step INTEIRO compilado ---------------------
    def run_full(tag, mode, bs, do_profile):
        try:
            net = copy.deepcopy(net0)
            opt = _mk_opt(net)
            net.train()
            g = torch.Generator(device=DEV); g.manual_seed(0)

            def full(tgt):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = _ce(net(tgt[:, :-1]), tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                return loss
            t0 = time.time()
            cfull = torch.compile(full, mode=mode)

            def step():
                b = torch.randint(0, NV, (bs,), device=DEV, generator=g)
                cfull(seq_all[b])
            for _ in range(3):
                step()
            if CU:
                torch.cuda.synchronize()
            comp = time.time() - t0
            t = _timeit(step, runs=steps, warm=0)
            pr = _profile_call(step, 5, "tr_" + tag) if do_profile else None
            report(tag, bs, t, comp, pr)
            cleanup(net, opt, cfull)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("  %-30s FALHOU %s" % (tag, str(e)[:100]), flush=True)
            cleanup()

    # ---------------- variante: CUDA GRAPH MANUAL do step ------------------
    def run_manual(tag, bs, do_profile):
        try:
            net = copy.deepcopy(net0)
            opt = _mk_opt(net)
            net.train()
            tgt_s = torch.zeros(bs, LSUM - 1, dtype=torch.long, device=DEV)
            lbl_s = torch.zeros(bs, LSUM, dtype=torch.long, device=DEV)
            g = torch.Generator(device=DEV); g.manual_seed(0)

            def body():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = _ce(net(tgt_s), lbl_s)
                opt.zero_grad(set_to_none=False)
                loss.backward()
                opt.step()
                return loss
            ss = torch.cuda.Stream(); ss.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(ss):
                for _ in range(4):
                    b = torch.randint(0, NV, (bs,), device=DEV, generator=g)
                    tgt_s.copy_(seq_all[b][:, :-1]); lbl_s.copy_(seq_all[b])
                    body()
            torch.cuda.current_stream().wait_stream(ss)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                body()

            def step():
                b = torch.randint(0, NV, (bs,), device=DEV, generator=g)
                tgt_s.copy_(seq_all[b][:, :-1]); lbl_s.copy_(seq_all[b])
                cg.replay()
            t = _timeit(step, runs=steps, warm=2)
            pr = _profile_call(step, 6, "tr_" + tag) if do_profile else None
            report(tag, bs, t, 0.0, pr)
            cleanup(net, opt, tgt_s, lbl_s, cg)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("  %-30s FALHOU %s" % (tag, str(e)[:110]), flush=True)
            cleanup()

    run_fwd("bf16_eager", None, 16, False)
    run_fwd("bf16_fwd_default", "default", 16, True)
    run_fwd("bf16_fwd_default_noclip", "default", 16, False, do_clip=False)
    run_fwd("bf16_fwd_reduce", "reduce-overhead", 16, True)
    run_full("bf16_full_default", "default", 16, True)
    run_full("bf16_full_reduce", "reduce-overhead", 16, True)
    run_manual("bf16_manual_graph", 16, True)
    for bs in bs_list:
        if bs != 16:
            run_fwd("bf16_fwd_default_bs%d" % bs, "default", bs, False)

    print("TRAIN3_JSON " + json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sz", type=int, default=512)
    ap.add_argument("--down", type=int, default=16)
    ap.add_argument("--dw", type=int, default=768)
    ap.add_argument("--nl", type=int, default=14)
    ap.add_argument("--nh", type=int, default=12)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--bs", default="")
    ap.add_argument("--local-dir", default=None)
    a = ap.parse_args()
    print("torch %s gpu %s" % (torch.__version__, torch.cuda.get_device_name(0)), flush=True)
    bs = [int(x) for x in a.bs.split(",") if x.strip()]
    run(a.sz, a.down, a.dw, a.nl, a.nh, a.steps, bs, True)
    print("TRAIN3_DONE", flush=True)


if __name__ == "__main__":
    main()