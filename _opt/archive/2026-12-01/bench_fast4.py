"""Benchmark reproduzivel: NCM imagem — baseline atual vs caminho novo (`fast4`).

Mede, no MESMO device e com os MESMOS pesos, em rodadas INTERCALADAS (min e mediana):

  * `baseline_ar`   -- `infer_opt.sample_baseline` (AR token-a-token SEM cache; o
                       `sample()` original). So' com `--baseline` (e' O(L^2) forwards).
  * `ar_cache`      -- `infer_opt.sample_cached` (AR + KV cache; 1365 passos).
  * `scale_par`     -- `_opt/scale_par.py::ParGen` (o **melhor caminho atual** documentado).
  * `fast_par`      -- `_opt/scale_par_fast.py::FastParGen` (SDPA).
  * `pargen4`       -- `_opt/fast4.py::ParGen4` (embeddings fundidos, buffer reuso).
  * `graph4`        -- `_opt/fast4.py::GraphParGen4` (CUDA graphs manuais por escala [+inductor])
                       -> SO' no GPU.

E o fim-a-fim (geracao + decode do VQ): `vq_fp32` vs decoder rapido do device.

Prova de paridade (mesma saida numerica): codigos GREEDY identicos + max|dlogit|
teacher-forced + PSNR da imagem decodificada.

Uso (CPU, este PC):
    python _opt/bench_fast4.py bench --sz 1024 --batch 1 --rounds 3
    python _opt/bench_fast4.py equiv --sz 1024 --n 4

Uso (GPU — RTX PRO 6000 / A10G):
    python _opt/bench_fast4.py bench --sz 1024 --batch 1 --rounds 5 --gpu --compile
    python _opt/bench_fast4.py bench --sz 1024 --batch 8 --rounds 5 --gpu --compile --bf16-weights

Saida: tabela no stdout + `_opt/bench_fast4_<sz>_<device>.json`.
"""
import argparse
import gc
import json
import math
import os
import platform
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_opt import (load_image_model, sample_baseline,  # noqa: E402
                       sample_cached, build_cached, K_HIRES)
from scale_par import ParGen  # noqa: E402
from scale_par_fast import FastParGen  # noqa: E402
from fast4 import ParGen4, GraphParGen4, verify as verify4  # noqa: E402


# --------------------------------------------------------------------------- #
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


def _timed(fn, device):
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return time.perf_counter() - t0, out


def interleaved(fns, rounds, device, warmup=1):
    """fns: list of (tag, fn). Roda `warmup` de cada e depois `rounds` rodadas
    intercaladas (round-robin) -> {tag: [tempos]}. O interleave protege contra
    throttling termico (este PC e' um laptop de 2 nucleos). Uma variante que
    falhe (ex.: captura de CUDA graph) e' reportada e removida sem derrubar o bench."""
    ok = {tag: True for tag, _ in fns}
    for tag, fn in fns:
        try:
            for _ in range(warmup):
                fn()
        except Exception as e:
            ok[tag] = False
            print("  [%s] FALHOU (%s)" % (tag, str(e)[:140]), flush=True)
    times = {tag: [] for tag, _ in fns}
    for r in range(rounds):
        # rotaciona a ordem a cada rodada: em laptop (15 W) o 1o medido pega a CPU
        # mais fria, o que viciaria a comparacao se a ordem fosse fixa.
        order = fns[r % len(fns):] + fns[:r % len(fns)]
        for tag, fn in order:
            if not ok[tag]:
                continue
            try:
                dt, _ = _timed(fn, device)
                times[tag].append(dt)
            except Exception as e:
                ok[tag] = False
                print("  [%s] FALHOU no meio (%s)" % (tag, str(e)[:140]), flush=True)
    return {tag: v for tag, v in times.items() if v}


def summarize(ts):
    s = sorted(ts)
    return {"min": s[0], "median": s[len(s) // 2],
            "max": s[-1], "rounds": len(s)}


def psnr(a, b):
    m = F.mse_loss(a.float(), b.float()).item()
    if m <= 1e-12:
        return float("inf")
    return 10 * math.log10(1.0 / m)


def decode_img(vq, codes, g):
    with torch.no_grad():
        return vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1).float()


def measure_roofline(p4, cf, device, warmup=8, reps=5):
    """FLOPs de UMA geracao + pico SUSTENTADO de matmul do device.

    NOTA: o `FlopCounterMode` conta as matmuls (qkv/out/mlp/head) mas NAO decompoe o
    SDPA; as FLOPs de atencao (~2 matmuls por par query-key) sao somadas analiticamente.
    O pico e' medido APOS ~8 matmuls de aquecimento (turbo de burst engana: num laptop
    de 15 W o 1o matmul chega a 130 GFLOPS e o regime sustentado fica em ~75-85)."""
    net = p4.net
    d = net.tok.embedding_dim
    nl = len(net.blocks.layers)
    kk = getattr(net, "K", K_HIRES)
    attn_flops = 0
    mm_flops = 0
    off = 0
    for si, s in enumerate(cf["scales"]):
        Q = s * s
        L = off + 1 + Q
        mm_flops += nl * L * (24 * d * d)          # qkv+out+mlp por token por camada (MAC->FLOP)
        mm_flops += Q * 2 * d * kk                 # head (so queries)
        if si > 0:
            P = off + 1
            attn_flops += 4 * d * Q * (P + Q)      # queries x [prefixo|queries]
            attn_flops += 2 * d * P * P            # prefixo causal (aprox. metade)
        off += Q
    attn_flops *= nl

    n = 1024
    a = torch.randn(n, n, device=device, dtype=torch.float32)
    for _ in range(warmup):
        a @ a
    sync(device)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        a @ a
        sync(device)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    peak = 2 * n ** 3 / ts[len(ts) // 2] / 1e9       # mediana = regime sustentado
    return {"gen_gflop_matmul": mm_flops / 1e9, "gen_gflop_attn": attn_flops / 1e9,
            "gen_gflop": (mm_flops + attn_flops) / 1e9,
            "matmul_peak_gflops": peak,
            "matmul_peak_gflops_best": 2 * n ** 3 / ts[0] / 1e9}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="bench", choices=["bench", "equiv"])
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n", type=int, default=4, help="imagens p/ a verificacao de paridade")
    ap.add_argument("--gpu", action="store_true", help="forca os caminhos de GPU (graph/inductor)")
    ap.add_argument("--compile", action="store_true", help="GraphParGen4: passo compilado (inductor)")
    ap.add_argument("--bf16-weights", action="store_true", help="GraphParGen4 com pesos bf16")
    ap.add_argument("--baseline", action="store_true", help="mede tambem o AR sem cache (MUITO lento)")
    ap.add_argument("--ar-cache", action="store_true", help="mede tambem o AR com KV cache")
    ap.add_argument("--sample", action="store_true", help="bench com amostragem (default: greedy)")
    ap.add_argument("--no-vq", action="store_true", help="pula o decode do VQ")
    ap.add_argument("--roofline", action="store_true",
                    help="mede GFLOP de 1 geracao + pico de matmul -> %% de pico (MFU)")
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    ap.add_argument("--threads", type=int, default=0,
                    help="threads de CPU (0 = todos os nucleos logicos; so' CPU)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir

    if a.threads <= 0:
        a.threads = min(os.cpu_count() or 1, 8)
    if not torch.cuda.is_available():
        torch.set_num_threads(a.threads)

    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_gpu = a.gpu and device == "cuda"
    greedy = not a.sample

    cf, vq, net = load_image_model(a.sz, device)
    net.eval(); vq.eval()
    lsum, g = cf["lsum"], cf["g"]
    B = a.batch
    print("=== bench_fast4 sz=%d LSUM=%d G=%d batch=%d rounds=%d mode=%s ===" %
          (a.sz, lsum, g, B, a.rounds, "greedy" if greedy else "sample"), flush=True)
    print("    device=%s | torch=%s | threads=%d | %s" %
          (dev_name(), torch.__version__, torch.get_num_threads(), platform.processor()), flush=True)

    # roofline medido ANTES do bench (a maquina esquenta: medir no fim subestima o pico)
    rl = None
    if a.roofline:
        try:
            rl = measure_roofline(ParGen4(net, cf), cf, device)
        except Exception as e:
            print("  roofline falhou (%s)" % str(e)[:90], flush=True)

    if a.cmd == "equiv":
        r = verify4(a.sz, device, n=max(a.n, B))
        print(json.dumps(r, indent=2))
        return

    pg = ParGen(net, cf)
    fp = FastParGen(net, cf)
    p4 = ParGen4(net, cf)
    mk = (lambda f: (lambda: f(B=B, temp=1.0, greedy=greedy, seed=0)))
    fns = [("scale_par", mk(pg.gen)), ("fast_par", mk(fp.gen)), ("pargen4", mk(p4.gen))]

    net_g = None
    if use_gpu:
        src = net
        if a.bf16_weights:
            import copy
            net_g = copy.deepcopy(net).to(torch.bfloat16).eval()
            src = net_g
            p4 = ParGen4(src, cf)
            fns[2] = ("pargen4", mk(p4.gen))
        if a.compile:
            fpc = FastParGen(src, cf, compile_scale=True, compile_mode="reduce-overhead")
            fns.append(("fast_par+comp", lambda: fpc.gen(B=B, temp=1.0, greedy=greedy, seed=0)))
        g4 = GraphParGen4(src, cf, B=B, compile_=a.compile)
        fns.append(("graph4" + ("+inductor" if a.compile else ""),
                    lambda: g4.gen(B=B, temp=1.0, greedy=greedy, seed=0)))

    if a.ar_cache:
        dec = build_cached(net)
        fns.append(("ar_cache", lambda: sample_cached(dec, B=B, temp=1.0, greedy=greedy, seed=0)))
    if a.baseline:
        fns.append(("baseline_ar", lambda: sample_baseline(net, B=B, temp=1.0, greedy=greedy,
                                                           seed=0, device=device)))
    if a.compile and not use_gpu:
        print("  (aviso: --compile so' atua no GPU; no CPU o Inductor do Windows nao compila)", flush=True)

    # ---------------- geracao (intercalada) ---------------- #
    print("--- geracao de codigos (%s) ---" % ("amostragem" if a.sample else "greedy"), flush=True)
    times = interleaved(fns, a.rounds, device, warmup=2 if use_gpu else 1)
    res = {"sz": a.sz, "lsum": lsum, "batch": B, "device": dev_name(),
           "torch": torch.__version__, "threads": torch.get_num_threads(),
           "mode": "greedy" if greedy else "sample", "gen": {}}
    base_min = times["scale_par"][0] if "scale_par" in times else None
    for tag, tag_times in times.items():
        st = summarize(tag_times)
        res["gen"][tag] = {"min_ms": st["min"] * 1e3, "median_ms": st["median"] * 1e3,
                           "max_ms": st["max"] * 1e3,
                           "min_ms_per_img": st["min"] * 1e3 / B,
                           "codes_s_min": lsum * B / st["min"],
                           "codes_s_median": lsum * B / st["median"]}
        if tag == "scale_par":
            base_min = st["min"]
        if "scale_par" in times:
            # razao PAREADA por rodada (mesma condicao termica nos 2) -> mediana robusta
            rs = sorted(a / b for a, b in zip(times["scale_par"], tag_times))
            res["gen"][tag]["ratio_vs_scale_par_median"] = rs[len(rs) // 2]
            res["gen"][tag]["ratio_vs_scale_par_min"] = rs[0]
            res["gen"][tag]["ratio_vs_scale_par_max"] = rs[-1]
    for tag in times:
        r = res["gen"][tag]
        sp = (base_min / (r["min_ms"] / 1e3)) if base_min else float("nan")
        rmed = r.get("ratio_vs_scale_par_median", float("nan"))
        print("  %-16s min %9.2f ms (median %9.2f) | %8.2f ms/img | %9.0f codes/s | "
              "%.2fx (pareado %.2fx) vs scale_par"
              % (tag, r["min_ms"], r["median_ms"], r["min_ms_per_img"],
                 r["codes_s_min"], sp, rmed), flush=True)

    # ---------------- VQ decode ---------------- #
    codes_ref = pg.gen(B=B, temp=1.0, greedy=greedy, seed=0)
    res["vq"] = {}
    if not a.no_vq:
        print("--- decode VQ (codigos -> imagem %dpx) ---" % a.sz, flush=True)
        vq_fns = [("vq_fp32", lambda: decode_img(vq, codes_ref, g))]
        vqf = None
        if use_gpu:
            try:
                from fast3 import build_fused_vq, fused_decode
                vqf, nf = build_fused_vq(vq, cf, device, dtype=torch.float16,
                                         channels_last=True,
                                         compile_mode="max-autotune-no-cudagraphs")
                vq_fns.append(("vq_fused_fp16", lambda: fused_decode(vqf, codes_ref, g, True)))
            except Exception as e:
                print("  [vq fused indisponivel: %s]" % str(e)[:80], flush=True)
        vt = interleaved(vq_fns, max(2, a.rounds - 1), device, warmup=1)
        ref_img = decode_img(vq, codes_ref, g)
        for tag in vt:
            st = summarize(vt[tag])
            res["vq"][tag] = {"min_ms": st["min"] * 1e3, "median_ms": st["median"] * 1e3,
                              "ms_per_img": st["min"] * 1e3 / B}
            img = decode_img(vq, codes_ref, g) if tag == "vq_fp32" else fused_decode(vqf, codes_ref, g, True).float()
            res["vq"][tag]["psnr_vs_fp32"] = psnr(img, ref_img)
            print("  %-14s min %9.2f ms | %8.2f ms/img | psnr %.1f dB"
                  % (tag, st["min"] * 1e3, st["min"] * 1e3 / B, res["vq"][tag]["psnr_vs_fp32"]), flush=True)

    # ---------------- fim-a-fim ---------------- #
    best_vq_tag = min(res["vq"], key=lambda k: res["vq"][k]["min_ms"]) if res["vq"] else None
    if best_vq_tag:
        print("--- fim-a-fim (geracao + decode VQ) ---", flush=True)
        e2e = {}
        for tag in res["gen"]:
            e2e[tag] = res["gen"][tag]["min_ms"] + res["vq"][best_vq_tag]["min_ms"]
        res["e2e_ms"] = e2e
        for tag, ms in e2e.items():
            print("  %-16s %9.2f ms/img  | %6.3f img/s  | %.2fx vs scale_par"
                  % (tag, ms / B, B * 1e3 / ms, e2e.get("scale_par", ms) / ms), flush=True)
        res["e2e_speedup_vs_scale_par"] = (e2e.get("scale_par", min(e2e.values()))
                                           / min(e2e.values()))
        res["e2e_best_tag"] = min(e2e, key=e2e.get)
        print("  MELHOR: %-14s %.2fx vs scale_par (+VQ)  [VQ: %s]"
              % (res["e2e_best_tag"], res["e2e_speedup_vs_scale_par"], best_vq_tag), flush=True)

    # ---------------- paridade / qualidade ---------------- #
    print("--- paridade (mesma saida numerica) ---", flush=True)
    q = verify4(a.sz, device, n=max(a.n, 1))
    res["parity"] = q
    ref_codes = pg.gen(B=max(a.n, 1), temp=1.0, greedy=True, seed=0)
    p4_codes = ParGen4(net, cf).gen(B=max(a.n, 1), temp=1.0, greedy=True, seed=0)
    ref_img = decode_img(vq, ref_codes, g)
    p4_img = decode_img(vq, p4_codes, g)
    res["parity"]["img_psnr_pargen4_vs_pargen"] = psnr(p4_img, ref_img)
    res["parity"]["img_mae_pargen4_vs_pargen"] = (p4_img - ref_img).abs().mean().item()
    print("  PSNR imagem ParGen4 vs ParGen: %.1f dB (mae %.2e)"
          % (res["parity"]["img_psnr_pargen4_vs_pargen"],
             res["parity"]["img_mae_pargen4_vs_pargen"]), flush=True)
    if use_gpu:
        try:
            g4b = GraphParGen4(net_g or net, cf, B=max(a.n, 1))
            cg = g4b.gen(B=max(a.n, 1), temp=1.0, greedy=True, seed=0)
            res["parity"]["code_match_graph4"] = (ref_codes == cg).float().mean().item()
            res["parity"]["img_psnr_graph4_vs_pargen"] = psnr(decode_img(vq, cg, g), ref_img)
            print("  Graph4 greedy: code match=%.6f  PSNR=%.1f dB"
                  % (res["parity"]["code_match_graph4"], res["parity"]["img_psnr_graph4_vs_pargen"]),
                  flush=True)
        except Exception as e:
            print("  graph4 paridade falhou (%s)" % str(e)[:90], flush=True)

    # ---------------- perfil por escala (GPU) ---------------- #
    if rl:
        res["roofline"] = rl
        print("--- roofline ---", flush=True)
        print("  1 imagem = %.2f GFLOP (%.2f matmul + %.2f atencao) | "
              "pico SUSTENTADO de matmul = %.1f GFLOPS (melhor burst %.1f) em %s"
              % (rl["gen_gflop"], rl["gen_gflop_matmul"], rl["gen_gflop_attn"],
                 rl["matmul_peak_gflops"], rl["matmul_peak_gflops_best"], dev_name()), flush=True)
        for tag in ("scale_par", "fast_par", "pargen4"):
            if tag in res["gen"]:
                mf = rl["gen_gflop"] * B / (res["gen"][tag]["min_ms"] / 1e3)
                print("  %-10s: %6.1f GFLOPS efetivos = %.1f%% do pico sustentado"
                      % (tag, mf, 100 * mf / rl["matmul_peak_gflops"]), flush=True)
        print("  => piso teorico desta CPU: %.0f ms/geracao (100%% do pico sustentado)"
              % (rl["gen_gflop"] * B / rl["matmul_peak_gflops"] * 1e3), flush=True)

    if use_gpu:
        try:
            _, ts = g4.gen_timed(B=B, seed=0)
            res["per_scale_ms"] = ts
            print("--- per-escala (graph4): %s  soma %.2f ms"
                  % (" ".join("%.2f" % t for t in ts), sum(ts)), flush=True)
        except Exception:
            pass

    out = a.out or os.path.join(HERE, "bench_fast4_%d_b%d_%s.json" % (a.sz, B, device))
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("-> %s" % out, flush=True)
    print("BENCH_FAST4_DONE", flush=True)


if __name__ == "__main__":
    main()