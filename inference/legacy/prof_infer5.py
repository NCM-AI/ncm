"""PROF-INfer5 — onde o tempo REALMENTE vai (geracao NCM + decoder VQ).

Objetivo: responder com numeros, nao com achismo:

  1. geracao paralela (`ParGen4`): quanto e' matmul, quanto e' atencao, quanto e'
     overhead de despacho/pointwise, e como isso se distribui POR ESCALA;
  2. decoder VQ: quanto custa CADA modulo (Upsample / Conv / GroupNorm / GELU) e
     qual e' o gargalo (FLOP vs banda de memoria vs overhead);
  3. o que sobra: end-to-end honesto (geracao + decode).

Roda em CPU (`python _opt/prof_infer5.py --sz 1024`) e em GPU (mesmo comando, ele
detecta). Saida: tabela no stdout + JSON.

IMPORTANTE (honestidade): profiling com `torch.profiler` adiciona overhead (~5-15%)
ao wall-clock; por isso os totais do profiler NAO sao usados como benchmark - o
benchmark e' `bench_fast4.py`. Aqui o profiler serve para a DIVISAO relativa.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_opt import load_image_model  # noqa: E402
from scale_par import ParGen  # noqa: E402
from fast4 import ParGen4, scale_step4  # noqa: E402
from scale_par_fast import encoder_sdpa  # noqa: E402


def dev_name():
    if torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda"
    return "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device="cpu", reps=1):
    sync(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
    sync(device)
    return (time.perf_counter() - t0) / reps, out


# --------------------------------------------------------------------------- #
# 1) geracao: por escala + por operacao                                       #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def prof_gen(p4, cf, device, B=1, reps=3):
    net = p4.net
    res = {"per_scale_ms": [], "scales": cf["scales"]}

    # por escala (mesmo caminho do gen, medido isolado)
    codes = [None] * len(cf["scales"])
    for si, s in enumerate(cf["scales"]):
        if si == 0:
            acc = 0.0
            for _ in range(reps):
                t, lg = timed(lambda: net.head(net.ln(encoder_sdpa(
                    net, p4.cls_vec.expand(B, 1, -1), 1, p4.force_causal_q)))[:, 0], device)
                acc += t
            dt = acc / reps
            codes[0] = lg.argmax(-1).reshape(B, 1)
        else:
            sp = cf["scales"][si - 1]
            Ls = s * s
            pc = torch.cat(codes[:si], 1)
            up = p4._upsample(codes[si - 1], sp, s, s // sp)
            acc = 0.0
            for _ in range(reps):
                t, lg = timed(lambda: scale_step4(net, pc, up, p4.offs[si], p4.pl_pre[si],
                                                  p4.pl_q[si], p4.cls_vec, p4.force_causal_q),
                              device)
                acc += t
            dt = acc / reps
            codes[si] = lg.argmax(-1).reshape(B, Ls)
        res["per_scale_ms"].append(dt * 1e3)

    # FLOPs por escala (matmul + atencao) e tempo -> GFLOPS efetivo por escala
    d = net.tok.embedding_dim
    nl = len(net.blocks.layers)
    kk = net.K
    off = 0
    per_scale = []
    for si, s in enumerate(cf["scales"]):
        Q = s * s
        L = 1 if si == 0 else off + 1 + Q
        mm = nl * L * (24 * d * d) + (Q if si > 0 else 1) * 2 * d * kk
        at = 0.0
        if si > 0:
            P = off + 1
            at = nl * (4 * d * Q * (P + Q) + 2 * d * P * P)
        ms = res["per_scale_ms"][si]
        per_scale.append({"scale": s, "Q": Q, "L": L, "gflop_mm": mm / 1e9,
                          "gflop_att": at / 1e9,
                          "gflop": (mm + at) / 1e9,
                          "ms": ms,
                          "gflops_eff": (mm + at) / (ms / 1e3)})
        if si > 0:
            off += Q
    res["per_scale"] = per_scale
    res["gen_total_ms"] = sum(res["per_scale_ms"])
    res["gen_gflop"] = sum(p["gflop"] for p in per_scale)
    res["gen_gflop_mm"] = sum(p["gflop_mm"] for p in per_scale)
    res["gen_gflop_attn"] = sum(p["gflop_att"] for p in per_scale)
    return res


@torch.no_grad()
def prof_gen_ops(p4, device, B=1):
    """Divisao por OPERACAO (torch.profiler) de uma geracao completa."""
    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    p4.gen(B=B, greedy=True, seed=0)                      # warmup
    with profile(activities=acts, record_shapes=False) as prof:
        p4.gen(B=B, greedy=True, seed=0)
    rows = []
    tot = 0.0
    for e in prof.key_averages():
        t = e.self_device_time_total if device == "cuda" else e.self_cpu_time_total
        if t <= 0:
            continue
        tot += t
        rows.append({"op": e.key, "us": t, "n": e.count})
    rows.sort(key=lambda r: -r["us"])
    for r in rows:
        r["pct"] = 100.0 * r["us"] / tot if tot else 0.0
    return {"total_us": tot, "ops": rows[:14]}


# --------------------------------------------------------------------------- #
# 2) decoder VQ: por modulo + por operacao                                    #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def prof_dec(vq, codes, g, device, reps=3):
    idx = codes[:, -g * g:].reshape(-1, g, g)
    z = vq.codebook(idx)                                  # (B,g,g,64)
    x = vq.to_map(z)
    res = {"modules": [], "shapes": []}
    cur = x
    tot = 0.0
    for i, m in enumerate(vq.dec):
        name = m.__class__.__name__
        if name == "Sequential":
            sub = "|".join(c.__class__.__name__ for c in m)
        else:
            sub = name
        t, cur = timed(lambda m=m, cur=cur: m(cur), device, reps)
        tot += t
        flops = 0.0
        convs = ([m] if isinstance(m, nn.Conv2d)
                 else [c for c in m if isinstance(c, nn.Conv2d)] if isinstance(m, nn.Sequential)
                 else [])
        for cv in convs:
            oc, ic, kh, kw = cv.weight.shape
            out_px = cur.shape[-2] * cur.shape[-1]
            flops += 2.0 * out_px * oc * ic * kh * kw * cur.shape[0]
        res["modules"].append({"i": i, "mod": sub,
                               "shape": list(cur.shape),
                               "ms": t * 1e3,
                               "gflop": flops / 1e9})
    res["total_ms"] = tot * 1e3
    # re-medir o decoder inteiro (sem overhead por modulo)
    t, img = timed(lambda: vq.decode(idx).clamp(0, 1), device, reps)
    res["decode_ms"] = t * 1e3
    res["decode_gflop"] = sum(m["gflop"] for m in res["modules"])
    res["gflops_eff"] = res["decode_gflop"] / t
    res["img_range"] = [img.min().item(), img.max().item()]
    return res, img, idx


@torch.no_grad()
def prof_dec_ops(vq, idx, device):
    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    vq.decode(idx)
    with profile(activities=acts, record_shapes=False) as prof:
        vq.decode(idx)
    rows, tot = [], 0.0
    for e in prof.key_averages():
        t = e.self_device_time_total if device == "cuda" else e.self_cpu_time_total
        if t <= 0:
            continue
        tot += t
        rows.append({"op": e.key, "us": t, "n": e.count})
    rows.sort(key=lambda r: -r["us"])
    for r in rows:
        r["pct"] = 100.0 * r["us"] / tot if tot else 0.0
    return {"total_us": tot, "ops": rows[:14]}


# --------------------------------------------------------------------------- #
# 3) roofline local: pico de GEMM e de CONV (mesma rodada)                     #
# --------------------------------------------------------------------------- #
def roofline(device, threads):
    res = {}
    n = 1024
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    for _ in range(4):
        a @ b
    t, _ = timed(lambda: a @ b, device, 5)
    res["gemm_gflops_1024"] = 2 * n ** 3 / t / 1e9
    # conv 3x3 128->128 @ 512x512 fp32 (mesmo shape do decoder)
    x = torch.randn(1, 128, 512, 512, device=device)
    w = torch.randn(128, 128, 3, 3, device=device)
    f = lambda: F.conv2d(x, w, padding=1)
    for _ in range(2):
        f()
    t, _ = timed(f, device, 3)
    res["conv3x3_128_512_gflops"] = 2 * 128 * 128 * 9 * 512 * 512 / t / 1e9
    # bandwidth: copy de 512 MB
    big = torch.empty(128 * 1024 * 1024 // 4, device=device)
    dst = torch.empty_like(big)
    t, _ = timed(lambda: dst.copy_(big), device, 3)
    res["copy_GBs"] = 2 * big.numel() * 4 / t / 1e9
    res["threads"] = threads
    return res


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir
    if a.threads <= 0:
        a.threads = min(os.cpu_count() or 1, 8)
    if not torch.cuda.is_available():
        torch.set_num_threads(a.threads)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cf, vq, net = load_image_model(a.sz, device)
    vq.eval(); net.eval()
    p4 = ParGen4(net, cf)
    B = a.batch

    print("=== PROF sz=%d B=%d device=%s threads=%d scales=%s LSUM=%d ==="
          % (a.sz, B, dev_name(), torch.get_num_threads(), cf["scales"], cf["lsum"]),
          flush=True)

    rl = roofline(device, torch.get_num_threads())
    print("--- roofline local ---", flush=True)
    print("  GEMM 1024^3            %8.1f GFLOPS" % rl["gemm_gflops_1024"], flush=True)
    print("  conv3x3 128->128@512   %8.1f GFLOPS" % rl["conv3x3_128_512_gflops"], flush=True)
    print("  copy                   %8.1f GB/s" % rl["copy_GBs"], flush=True)

    g = prof_gen(p4, cf, device, B, a.reps)
    print("--- geracao (%d passes, %.1f ms total, %.2f GFLOP = %.1f GFLOPS eff) ---"
          % (len(cf["scales"]), g["gen_total_ms"], g["gen_gflop"],
             g["gen_gflop"] / (g["gen_total_ms"] / 1e3)), flush=True)
    print("  %-6s %-7s %-6s %9s %9s %9s %8s"
          % ("escala", "Q", "L", "gflop_mm", "gflop_att", "ms", "GFLOPS"), flush=True)
    for p in g["per_scale"]:
        print("  %-6d %-7d %-6d %9.3f %9.3f %9.2f %8.1f"
              % (p["scale"], p["Q"], p["L"], p["gflop_mm"], p["gflop_att"],
                 p["ms"], p["gflops_eff"]), flush=True)
    o = prof_gen_ops(p4, device, B)
    print("  -- por operacao (profiler, %s) --"
          % ("CUDA" if device == "cuda" else "CPU"), flush=True)
    for r in o["ops"]:
        print("  %-42s %8.2f ms  %5.1f%%  n=%d"
              % (r["op"][:42], r["us"] / 1e3, r["pct"], r["n"]), flush=True)

    codes = p4.gen(B=B, greedy=True, seed=0)
    dd, img, idx = prof_dec(vq, codes, cf["g"], device, max(2, a.reps - 1))
    print("--- decoder VQ (%dpx, %.1f ms, %.1f GFLOP = %.1f GFLOPS eff) ---"
          % (a.sz, dd["decode_ms"], dd["decode_gflop"], dd["gflops_eff"]), flush=True)
    for m in dd["modules"]:
        print("  %-2d %-38s %-22s %9.2f ms %8.3f GFLOP"
              % (m["i"], m["mod"], str(m["shape"]), m["ms"], m["gflop"]), flush=True)
    od = prof_dec_ops(vq, idx, device)
    print("  -- por operacao (profiler) --", flush=True)
    for r in od["ops"]:
        print("  %-42s %8.2f ms  %5.1f%%  n=%d"
              % (r["op"][:42], r["us"] / 1e3, r["pct"], r["n"]), flush=True)

    e2e = g["gen_total_ms"] + dd["decode_ms"]
    print("--- fim-a-fim honesto (ParGen4 + VQ fp32) ---", flush=True)
    print("  geracao %.1f ms (%.1f%%) + decode %.1f ms (%.1f%%) = %.1f ms/img"
          % (g["gen_total_ms"], 100 * g["gen_total_ms"] / e2e,
             dd["decode_ms"], 100 * dd["decode_ms"] / e2e, e2e), flush=True)

    res = {"sz": a.sz, "batch": B, "device": dev_name(), "threads": torch.get_num_threads(),
           "roofline": rl, "gen": g, "gen_ops": o, "dec": dd, "dec_ops": od,
           "e2e_ms": e2e}
    out = a.out or os.path.join(HERE, "prof_infer5_%d_b%d_%s.json" % (a.sz, B, device))
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("-> %s" % out, flush=True)
    print("PROF_INFER5_DONE", flush=True)


if __name__ == "__main__":
    main()
