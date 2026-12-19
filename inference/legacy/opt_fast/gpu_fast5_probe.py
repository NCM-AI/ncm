"""Probe CURTO para rodar DENTRO do pod GPU (molab), via `cloud/marimo_exec.py`.

Ele NÃO é importado por nada: é enviado como CÉLULA marimo, junto com o conteúdo de
`_opt/fast5.py` (para não depender de upload de arquivo). Por isso os nomes caem no
namespace global da célula:

    python _opt/send_gpu.py --url U --token T --stage dec1

Também roda local (se `fast5.py` estiver no sys.path):

    python _opt/gpu_fast5_probe.py            # stage=all

Estágios (curtos de propósito — a GPU é compartilhada com o builder de códigos):
    env    : ambiente + uso da GPU
    theory : piso de conv/matmul no MESMO instante (quanto o hardware entrega)
    dec1   : decoder 1024px B=1 (baseline fp32 eager vs variantes)
    dec8   : decoder 1024px B=8 (throughput)
    gen    : geração 1024px (scale_par / pargen4 / graph4 / fullgraph) + paridade
"""
import json
import os
import subprocess
import sys
import time

import torch

STAGE = globals().get("STAGE") or os.environ.get("FAST5_STAGE", "all")
SZS = [int(x) for x in str(globals().get("SZS", os.environ.get("FAST5_SZ", "1024"))).split(",")]
ROUNDS = int(globals().get("ROUNDS", os.environ.get("FAST5_ROUNDS", "3")))
AMP = bool(globals().get("AMP", True))

for p in ("/marimo/_opt", os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NCM_LOCAL_DIR", "/marimo/_opt/w")
# ATENCAO: o pod roda treino com HIRES_DOWN=8/NCM_D=1024 exportados no ambiente; isso
# MUDA a arquitetura (VQ g=128, TX d1024) e os checkpoints publicos nao carregam.
# O default do `cfg_for` (down=32 p/ >=1024, 16 p/ 256) e' o correto p/ esses pesos.
if not os.environ.get("FAST5_KEEP_ENV"):
    os.environ.pop("HIRES_DOWN", None)
    for k in ("NCM_D", "NCM_NL", "NCM_NH"):
        os.environ.pop(k, None)


def load_vq_only(sz):
    """Só o decoder (7 MB) — não precisa do transformer nem dos pesos do TX."""
    from infer_opt import VQ, cfg_for, resolve_weight
    cf = cfg_for(sz)
    p = resolve_weight("hiresvq_%d.pt" % sz)
    vq = VQ(cf)
    vq.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["vq"])
    return cf, vq.eval().to("cuda")


from infer_opt import K_HIRES  # noqa: E402  (256 para todos os checkpoints hires)

# nomes vindos da célula (fast5.py concatenado) ou do import local
if "FastVQ" not in globals():
    from fast5 import FastVQ, bench_decoder, verify, bench_gen, _full_graph_gen  # noqa


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=25).stdout.strip()
    except Exception as e:
        return "ERR %s" % e


def gpu_state():
    return sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,"
              "temperature.gpu,clocks.sm --format=csv,noheader")


def free_gb():
    return torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0.0


print("=" * 78, flush=True)
print("GPU_PROBE stage=%s sz=%s rounds=%d" % (STAGE, SZS, ROUNDS), flush=True)
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| dev", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
      "| sm", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else "-",
      "| free %.1f GB" % free_gb(), flush=True)
print("gpu (util,mem,total,temp,clk):", gpu_state(), flush=True)
print("=" * 78, flush=True)

RES = {"stage": STAGE, "gpu_before": gpu_state(), "torch": torch.__version__}


# --------------------------------------------------------------------------- #
# piso do hardware NO MESMO INSTANTE (contende com o builder de códigos)       #
# --------------------------------------------------------------------------- #
def theory():
    out = {}
    dev = "cuda"
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(1, 128, 512, 512, device=dev, dtype=dt)
        w = torch.randn(128, 128, 3, 3, device=dev, dtype=dt)
        cl_x = x.to(memory_format=torch.channels_last)
        cl_w = w.to(memory_format=torch.channels_last)
        gflop = 2 * 128 * 128 * 9 * 512 * 512 / 1e9
        for tag, xx, ww in (("nchw", x, w), ("nhwc", cl_x, cl_w)):
            try:
                for _ in range(2):
                    torch.nn.functional.conv2d(xx, ww, padding=1)
                torch.cuda.synchronize()
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    torch.nn.functional.conv2d(xx, ww, padding=1)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                ts.sort()
                out["conv3x3_128_512_%s_%s_tflops" % (str(dt).replace("torch.", ""), tag)] = \
                    round(gflop / ts[0] / 1e3, 2)
            except Exception as e:
                out["conv3x3_128_512_%s_%s" % (dt, tag)] = "ERR %s" % str(e)[:60]
    a = torch.randn(2048, 2048, device=dev)
    for _ in range(3):
        a @ a
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        a @ a
    torch.cuda.synchronize()
    out["gemm_2048_fp32_tflops"] = round(2 * 2048 ** 3 * 5 / (time.perf_counter() - t0) / 1e12, 2)
    a16 = a.to(torch.float16)
    for _ in range(3):
        a16 @ a16
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        a16 @ a16
    torch.cuda.synchronize()
    out["gemm_2048_fp16_tflops"] = round(2 * 2048 ** 3 * 5 / (time.perf_counter() - t0) / 1e12, 2)
    return out


if STAGE in ("theory", "all", "dec1", "dec8"):
    try:
        RES["theory"] = theory()
        for k, v in RES["theory"].items():
            print("  theory %-44s %s" % (k, v), flush=True)
    except Exception as e:
        print("  theory FALHOU %s" % str(e)[:120], flush=True)


# --------------------------------------------------------------------------- #
# decoder                                                                      #
# --------------------------------------------------------------------------- #
def do_dec(sz, B):
    tag = "dec%s" % B
    if STAGE not in (tag, "all"):
        return
    if free_gb() < (3.5 + 1.0 * B):
        print("  [%s] SKIP: só %.1f GB livres" % (tag, free_gb()), flush=True)
        return
    cf, vq = load_vq_only(sz)
    torch.manual_seed(0)
    codes = torch.randint(0, K_HIRES, (B, cf["lsum"]), device="cuda")
    print("--- decoder %dpx B=%d (free %.1f GB) g=%d scales=%s ---"
          % (sz, B, free_gb(), cf["g"], cf["scales"]), flush=True)
    only = globals().get("ONLY") or os.environ.get("FAST5_ONLY")
    res, _ = bench_decoder(sz, B, "cuda", rounds=ROUNDS, amp=AMP, codes=codes,
                          only=only, vq=vq, cf=cf)
    RES[tag] = res
    RES[tag + "_gpu_after"] = gpu_state()
    del vq, codes
    torch.cuda.empty_cache()
    print("  gpu after:", gpu_state(), flush=True)


for sz in SZS:
    if STAGE in ("all", "dec1", "dec8"):
        try:
            do_dec(sz, 1)
        except Exception as e:
            print("  dec1 FALHOU: %s" % str(e)[:200], flush=True)
        try:
            do_dec(sz, 8)
        except Exception as e:
            print("  dec8 FALHOU: %s" % str(e)[:200], flush=True)


# --------------------------------------------------------------------------- #
# perfil no GPU: por escala + por operação (matmul / atenção / ponto-a-ponto)   #
# --------------------------------------------------------------------------- #
def op_breakdown(fn, n=5, label=""):
    from torch.profiler import profile, ProfilerActivity
    with torch.inference_mode():
        fn()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
    rows = []
    for e in prof.key_averages():
        t = e.self_device_time_total
        if t > 0:
            rows.append((e.key, t / 1e3 / n, e.count))
    rows.sort(key=lambda r: -r[1])
    tot = sum(r[1] for r in rows)
    out = [(k, round(ms, 3), round(100 * ms / tot, 1) if tot else 0, c)
           for k, ms, c in rows[:12]]
    print("  -- ops %s (%.3f ms/iter, soma) --" % (label, tot), flush=True)
    for k, ms, pct, c in out:
        print("     %-46s %8.3f ms %5.1f%% n=%d" % (k[:46], ms, pct, c), flush=True)
    return {"total_ms": tot, "ops": out}


def do_prof(sz, B):
    if STAGE not in ("prof", "all"):
        return
    from infer_opt import load_image_model
    from fast4 import ParGen4, GraphParGen4
    from scale_par import ParGen
    from scale_par_fast import FastParGen
    from fast5 import FastVQ, _full_graph_gen

    cf, vq, net = load_image_model(sz, "cuda")
    vq.eval()
    p4 = ParGen4(net, cf)
    fp = FastParGen(net, cf)
    RES["prof"] = {}
    print("--- per-escala (eager SDPA, B=%d) ---" % B, flush=True)
    _, ts = fp.gen_timed(B=B, seed=0)
    codes = p4.gen(B=B, greedy=True, seed=0)
    g = cf["g"]
    tot = sum(ts)
    print("  escalas %s  soma %.2f ms" % (" ".join("%.2f" % t for t in ts), tot), flush=True)
    RES["prof"]["per_scale_ms"] = ts
    RES["prof"]["gen_eager_ms"] = tot

    print("--- ops: geração eager (pargen4) ---", flush=True)
    RES["prof"]["gen_eager_ops"] = op_breakdown(lambda: p4.gen(B=B, greedy=True, seed=0),
                                                n=5, label="gen eager")
    g4 = GraphParGen4(net, cf, B=B, compile_=True)
    g4.gen(B=B, greedy=True, seed=0)
    print("--- ops: geração graph4+inductor ---", flush=True)
    RES["prof"]["gen_graph_ops"] = op_breakdown(
        lambda: g4.gen(B=B, greedy=True, seed=0), n=10, label="gen graph4+ind")
    print("--- ops: decoder fp32 eager (baseline) ---", flush=True)
    idx = codes[:, -g * g:].reshape(B, g, g)
    RES["prof"]["dec_eager_ops"] = op_breakdown(
        lambda: vq.decode(idx).clamp(0, 1), n=3, label="dec fp32 eager")
    fv = FastVQ(vq, cf, "cuda", dtype=torch.float16, subpixel=True, channels_last=True,
                cudagraph=True, B=B, compile_mode="max-autotune-no-cudagraphs",
                verbose=False)
    fv.decode(codes)
    print("--- ops: decoder fp16 cl graph+inductor ---", flush=True)
    RES["prof"]["dec_fast_ops"] = op_breakdown(lambda: fv.decode(codes).clone(), n=10,
                                               label="dec fp16 best")
    del vq, net, p4, g4, fv
    torch.cuda.empty_cache()


for sz in SZS:
    do_prof(sz, 1)


# --------------------------------------------------------------------------- #
# fim-a-fim honesto: geração + decode, no MESMO pipeline (intercalado)          #
# --------------------------------------------------------------------------- #
def do_e2e(sz, B):
    if STAGE not in ("e2e", "all"):
        return
    from infer_opt import load_image_model
    from scale_par import ParGen
    from fast4 import ParGen4, GraphParGen4
    from fast5 import FastVQ, _full_graph_gen

    cf, vq, net = load_image_model(sz, "cuda")
    vq.eval()
    g = cf["g"]
    pg = ParGen(net, cf)
    g4 = GraphParGen4(net, cf, B=B, compile_=True)
    FG = _full_graph_gen()
    fg = FG(net, cf, B=B, compile_=True)
    import copy
    net16 = copy.deepcopy(net).to(torch.bfloat16).eval()
    g4_16 = GraphParGen4(net16, cf, B=B, compile_=True)
    p4_16 = ParGen4(net16, cf)
    best_dec = FastVQ(vq, cf, "cuda", dtype=torch.float16, subpixel=True,
                      channels_last=True, cudagraph=True, B=B,
                      compile_mode="max-autotune-no-cudagraphs", verbose=False)
    exact_dec = FastVQ(vq, cf, "cuda", dtype=torch.float32, subpixel=False,
                       channels_last=False, cudagraph=True,
                       compile_mode="max-autotune-no-cudagraphs", B=B, verbose=False)

    def dec_eager(codes):
        return vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)

    fns = [("scale_par + vq_eager (BASE)", lambda: dec_eager(pg.gen(B=B, greedy=True, seed=0))),
           ("graph4+ind + vq_eager", lambda: dec_eager(g4.gen(B=B, greedy=True, seed=0))),
           ("fullgraph+ind + vq_eager", lambda: dec_eager(fg.gen(B=B, greedy=True, seed=0))),
           ("graph4+ind + decay_fp32_exact", lambda: exact_dec.decode(
               g4.gen(B=B, greedy=True, seed=0)).clone()),
           ("graph4+ind + dec_fp16", lambda: best_dec.decode(
               g4.gen(B=B, greedy=True, seed=0)).clone()),
           ("fullgraph+ind + dec_fp16", lambda: best_dec.decode(
               fg.gen(B=B, greedy=True, seed=0)).clone()),
           ("graph4+ind_bf16w + dec_fp16 (MAX)", lambda: best_dec.decode(
               g4_16.gen(B=B, greedy=True, seed=0)).clone())]
    # paridade do caminho bf16-w (pesos bf16) contra a referência fp32
    try:
        c_ref = pg.gen(B=B, greedy=True, seed=0)
        c16 = g4_16.gen(B=B, greedy=True, seed=0)
        print("  code match bf16-weights vs fp32 ParGen: %.6f"
              % (c_ref == c16).float().mean().item(), flush=True)
        RES.setdefault("code_match_bf16w_b%d" % B,
                       (c_ref == c16).float().mean().item())
    except Exception as e:
        print("  match bf16 falhou %s" % str(e)[:120], flush=True)
    for _, fn in fns:
        fn()
    times = {t: [] for t, _ in fns}
    for r in range(max(2, ROUNDS)):
        order = fns[r % len(fns):] + fns[:r % len(fns)]
        for t, fn in order:
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times[t].append(time.perf_counter() - t0)
    res = {}
    base = min(times[fns[0][0]])
    print("--- fim-a-fim %dpx B=%d (geração + decode, intercalado) ---" % (sz, B), flush=True)
    for t, _ in fns:
        ts = sorted(times[t])
        res[t] = {"min_ms": ts[0] * 1e3, "median_ms": ts[len(ts) // 2] * 1e3,
                  "ms_per_img": ts[0] * 1e3 / B,
                  "speedup_vs_base": base / ts[0],
                  "img_s": B / ts[0]}
        print("  %-32s min %9.2f ms | %8.2f ms/img | %6.2f img/s | %.2fx"
              % (t, ts[0] * 1e3, ts[0] * 1e3 / B, B / ts[0], base / ts[0]), flush=True)
    RES["e2e_b%d" % B] = res
    del vq, net, pg, g4, fg, best_dec, exact_dec
    torch.cuda.empty_cache()


for sz in SZS:
    try:
        do_e2e(sz, 1)
    except Exception as e:
        print("  e2e B=1 FALHOU: %s" % str(e)[:200], flush=True)
    try:
        if free_gb() > 12:
            do_e2e(sz, 8)
        else:
            print("  e2e B=8 SKIP (free %.1f GB)" % free_gb(), flush=True)
    except Exception as e:
        print("  e2e B=8 FALHOU: %s" % str(e)[:200], flush=True)


# --------------------------------------------------------------------------- #
# geração                                                                      #
# --------------------------------------------------------------------------- #
if STAGE in ("gen", "all", "genbf16"):
    for sz in SZS:
        for amp_w in ([False] if STAGE != "genbf16" else [True]):
            print("--- geração %dpx B=1/8 (pesos %s) ---"
                  % (sz, "bf16" if amp_w else "fp32"), flush=True)
            for B in (1, 8):
                if B == 8 and free_gb() < 8:
                    print("  gen B=8 SKIP (free %.1f GB)" % free_gb(), flush=True)
                    continue
                try:
                    RES["gen_b%d%s" % (B, "_bf16" if amp_w else "")] = bench_gen(
                        sz, B, "cuda", rounds=ROUNDS, compile_=True, amp=amp_w)
                except Exception as e:
                    print("  gen B=%d FALHOU %s" % (B, str(e)[:150]), flush=True)
        try:
            print("--- paridade (n=2, precisa de VRAM) ---", flush=True)
            RES["equiv"] = verify(sz, "cuda", n=2)
        except Exception as e:
            print("  equiv FALHOU %s" % str(e)[:200], flush=True)

RES["gpu_after"] = gpu_state()
print(json.dumps(RES, indent=2, default=str), flush=True)
print("GPU_PROBE_DONE", flush=True)
