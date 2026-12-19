"""Benchmark de INFERENCIA do NCM-imagem (>=3x) — reproduzivel, mesmo device/config.

Mede, no MESMO device e com os MESMOS pesos:
  * baseline AR     (`train/image_hires.py::sample()` = `infer_opt.sample_baseline`)
  * scale_par       (`_opt/scale_par.py::ParGen`, caminho rapido atual, fp32)
  * scale_par_fast  (`_opt/scale_par_fast.py::FastParGen`: SDPA + amp + CUDA graphs)
  * VQ decode fp32 vs fast (channels_last + amp + compile)
  * fim-a-fim: (geracao + decode VQ) baseline vs otimizado -> speedup e codes/s

Prova de qualidade (mesma qualidade de saida):
  * codigos greedy iguais -> reconstrucao IDENTICA (PSNR ~inf);
  * PSNR/MAE da imagem decodificada (fast vs fp32);
  * variancia (nitidez) e acuracia por escala teacher-forced.

Uso:
    python _opt/bench_infer.py --sz 1024 --batch 1 --runs 3 [--no-baseline] [--compile] \
        [--amp bf16] [--ceiling] [--local-dir /data/w] [--out bench_infer_1024.json]
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_opt import (cfg_for, VQ, TX, load_image_model, sample_baseline,  # noqa: E402
                       _timeit, _amp_ctx, resolve_weight, K_HIRES)
from scale_par import ParGen  # noqa: E402
from scale_par_fast import FastParGen, verify_codes  # noqa: E402


def dev_name():
    if torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda?"
    return "cpu"


def load_models(sz, device, local_dir=None):
    """hipotese AR (`net`) + trunk paralelo fine-tuned (`net_ft`) + VQ."""
    if local_dir:
        os.environ["NCM_LOCAL_DIR"] = local_dir
    cf, vq, net = load_image_model(sz, device)
    net_ft = None
    try:
        p = resolve_weight("hirespar_%d.pt" % sz, local_dir)
        sd = torch.load(p, map_location="cpu", weights_only=False)
        net_ft = TX(K_HIRES, cf["scales"], cf["lsum"]).to(device)
        net_ft.load_state_dict(sd["tx"])
        net_ft.eval()
        print("[bench] hirespar_%d.pt carregado (step %s)" % (sz, sd.get("step")), flush=True)
    except Exception as e:
        print("[bench] sem hirespar (%s) -> usa trunk AR p/ o paralelo" % str(e)[:70], flush=True)
    return cf, vq, net, net_ft


def build_fast_vq(vq, cf, device, amp, channels_last, compile_mode):
    vq2 = VQ(cf).to(device)
    vq2.load_state_dict(vq.state_dict())
    vq2.eval()
    if channels_last:
        vq2 = vq2.to(memory_format=torch.channels_last)
    if amp == "half":
        vq2 = vq2.half()
    if compile_mode:
        try:
            vq2.dec = torch.compile(vq2.dec, mode=compile_mode, dynamic=False)
        except Exception as e:
            print("[bench] vq compile falhou (%s)" % str(e)[:70], flush=True)
    return vq2


@torch.inference_mode()
def vq_decode(vq, codes, g, amp=None, device="cpu"):
    idx = codes[:, -g * g:].reshape(-1, g, g)
    cl = next(vq.dec.parameters()).is_contiguous(memory_format=torch.channels_last)
    with _amp_ctx(device, None if amp in (None, "none", "half") else amp):
        if cl:
            m = vq.to_map(vq.codebook(idx))
            if next(vq.dec.parameters()).dtype == torch.float16:
                m = m.half()
            m = m.contiguous(memory_format=torch.channels_last)
            return vq.dec(m).clamp(0, 1)
        return vq.decode(idx).clamp(0, 1)


def psnr(a, b):
    m = F.mse_loss(a.float(), b.float()).item()
    if m <= 1e-12:
        return float("inf")
    return 10 * math.log10(1.0 / m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--amp", default="bf16", choices=["none", "bf16", "fp16"])
    ap.add_argument("--compile", action="store_true", help="CUDA graphs (per-scale) + VQ compile")
    ap.add_argument("--ceiling", action="store_true", help="tambem mede force_causal_q (qualidade difere)")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-ft", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    ap.add_argument("--out", default=os.path.join(HERE, "bench_infer.json"))
    a = ap.parse_args()

    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = a.amp if device == "cuda" else "none"
    N = max(a.runs, 3)
    print("=== bench_infer sz=%d batch=%d runs=%d device=%s amp=%s compile=%s ===" %
          (a.sz, a.batch, a.runs, dev_name(), amp, a.compile), flush=True)

    cf, vq, net, net_ft = load_models(a.sz, device, a.local_dir)
    if a.no_ft:
        net_ft = None
    par_net = net_ft if net_ft is not None else net
    lsum, g = cf["lsum"], cf["g"]
    res = {"sz": a.sz, "lsum": lsum, "batch": a.batch, "device": dev_name(),
           "amp": amp, "compile": a.compile}

    # ---------------- 1) baseline AR (lento) -------------------------------- #
    if not a.no_baseline:
        t = _timeit(lambda: sample_baseline(net, B=a.batch, seed=a.seed, device=device), 1, device)
        res["baseline_ar_ms"] = t * 1e3
        res["baseline_ar_codes_s"] = lsum * a.batch / t
        print("  baseline AR        : %9.3f ms/%dimg  %8.0f codes/s" %
              (t * 1e3, a.batch, lsum * a.batch / t), flush=True)

    # ---------------- 2) scale_par (atual) ---------------------------------- #
    pg = ParGen(par_net, cf)
    t_par = _timeit(lambda: pg.gen(B=a.batch, seed=a.seed), N, device)
    res["scale_par_ms"] = t_par * 1e3
    res["scale_par_codes_s"] = lsum * a.batch / t_par
    print("  scale_par (fp32)   : %9.3f ms/%dimg  %8.0f codes/s" %
          (t_par * 1e3, a.batch, lsum * a.batch / t_par), flush=True)

    if a.profile:
        prof = [("eager", False)] + ([("graph", True)] if a.compile else [])
        for ptag, pcomp in prof:
            try:
                fgp = FastParGen(par_net, cf, compile_scale=pcomp, amp=amp)
                with _amp_ctx(device, amp):
                    fgp.gen(B=a.batch, seed=a.seed)          # warmup/compile
                    _, ts = fgp.gen_timed(B=a.batch, seed=a.seed)
                res["profile_%s_ms" % ptag] = ts
                print("  [profile %-6s] per-scale ms: %s (sum %.2f)" %
                      (ptag, " ".join("%.2f" % t for t in ts), sum(ts)), flush=True)
            except Exception as e:
                print("  [profile %s] FALHOU (%s)" % (ptag, str(e)[:90]), flush=True)

    # ---------------- 3) scale_par_fast variants ---------------------------- #
    # (tag, kind, amp, mode)  kind: eager | graph | half | causal
    variants = [("fast_eager_fp32", "eager", "none", None), ("fast_" + amp, "eager", amp, None)]
    if amp != "fp16" and device == "cuda":
        variants.append(("fast_fp16", "eager", "fp16", None))
    net_half = None
    if a.compile and device == "cuda":
        import copy
        net_half = copy.deepcopy(par_net).half()
        variants += [("fast_graph_bf16", "graph", "bf16", "reduce-overhead"),
                     ("fast_graph_bf16_def", "graph", "bf16", "default"),
                     ("fast_graph_fp16", "graph", "fp16", "reduce-overhead"),
                     ("fast_graph_fp16_def", "graph", "fp16", "default"),
                     ("fast_half_g", "half", "none", "reduce-overhead"),
                     ("fast_half_def", "half", "none", "default")]
    if a.ceiling:
        variants.append(("fast_causal_fp32", "causal", "none", None))
    gen_runs = {}
    variant_map = {}
    for tag, kind, am, mode in variants:
        variant_map[tag] = (kind, am, mode)
        try:
            src = net_half if kind == "half" else par_net
            fg = FastParGen(src, cf, compile_scale=kind in ("graph", "half"),
                            compile_mode=(mode or "reduce-overhead"),
                            force_causal_q=(kind == "causal"), amp=am)

            def run(_fg=fg, _am=am):
                with _amp_ctx(device, _am):
                    return _fg.gen(B=a.batch, seed=a.seed)
            t = _timeit(run, N, device)
            gen_runs[tag] = t
            res["%s_ms" % tag] = t * 1e3
            res["%s_codes_s" % tag] = lsum * a.batch / t
            res["%s_speedup_vs_par" % tag] = t_par / t
            print("  %-20s : %9.3f ms/%dimg  %8.0f codes/s  (%.2fx vs scale_par)" %
                  (tag, t * 1e3, a.batch, lsum * a.batch / t, t_par / t), flush=True)
        except Exception as e:
            print("  %-20s : FALHOU (%s)" % (tag, str(e)[:110]), flush=True)

    # ---------------- 4) VQ decode ------------------------------------------ #
    codes = pg.gen(B=a.batch, seed=a.seed)
    t_vq = _timeit(lambda: vq_decode(vq, codes, g, "none", device), N, device)
    res["vq_fp32_ms"] = t_vq * 1e3
    ref_img = vq_decode(vq, codes, g, "none", device).float()
    print("  VQ decode fp32     : %9.3f ms/%dimg" % (t_vq * 1e3, a.batch), flush=True)
    vq_combos = [("vq_cl_bf16", True, "bf16", None), ("vq_cl_fp16", True, "fp16", None),
                 ("vq_cl_half", True, "half", None)]
    if a.compile:
        vq_combos += [("vq_cl_half_auto2", True, "half", "max-autotune-no-cudagraphs"),
                      ("vq_cl_half_g", True, "half", "reduce-overhead")]
    else:
        vq_combos += [("vq_cl_half_g", True, "half", "reduce-overhead")]
    if device != "cuda":
        vq_combos = []
    for tag, cl, am2, cm in vq_combos:
        try:
            vqf = build_fast_vq(vq, cf, device, am2, cl, cm)
            def runv(_v=vqf, _a=am2):
                return vq_decode(_v, codes, g, _a, device)
            t2 = _timeit(runv, N, device)
            out2 = vq_decode(vqf, codes, g, am2, device).float()
            res[tag + "_ms"] = t2 * 1e3
            res[tag + "_mae"] = (out2 - ref_img).abs().mean().item()
            res[tag + "_psnr"] = psnr(out2, ref_img)
            res[tag + "_var"] = out2.reshape(out2.shape[0], -1).std(1).mean().item()
            print("  %-18s : %9.3f ms  (mae %.2e  psnr %.1f dB  var %.4f)" %
                  (tag, t2 * 1e3, res[tag + "_mae"], res[tag + "_psnr"], res[tag + "_var"]), flush=True)
            del vqf
        except Exception as e:
            print("  %-18s : FALHOU (%s)" % (tag, str(e)[:90]), flush=True)

    # ---------------- 5) QUALIDADE (mesma saida) ---------------------------- #
    print("--- qualidade ---", flush=True)
    q = {}
    nq = max(a.batch, 4)
    match, dlogit = verify_codes(a.sz, device, n=nq, seed=a.seed, amp=None)
    q["code_match_greedy"] = match
    q["max_abs_dlogit"] = dlogit
    cb = pg.gen(B=nq, temp=1.0, greedy=True, seed=a.seed)
    fg2 = FastParGen(par_net, cf, amp=None)
    cfast = fg2.gen(B=nq, temp=1.0, greedy=True, seed=a.seed)
    q["code_match_greedy_fast"] = (cb == cfast).float().mean().item()
    img_ref = vq_decode(vq, cb, g, "none", device).float()
    img_fast = vq_decode(vq, cfast, g, "none", device).float()
    q["img_psnr_fast_vs_ref"] = psnr(img_fast, img_ref)
    q["img_mae_fast_vs_ref"] = (img_fast - img_ref).abs().mean().item()
    q["img_var_ref"] = img_ref.reshape(img_ref.shape[0], -1).std(1).mean().item()
    q["img_var_fast"] = img_fast.reshape(img_fast.shape[0], -1).std(1).mean().item()
    print("  code match greedy  : %.6f  (fast: %.6f)  [max|dlogit|=%.1e]" %
          (q["code_match_greedy"], q["code_match_greedy_fast"], dlogit), flush=True)
    if amp != "none":
        try:
            fg3 = FastParGen(par_net, cf, amp=amp)
            with _amp_ctx(device, amp):
                camp = fg3.gen(B=nq, temp=1.0, greedy=True, seed=a.seed)
            q["code_match_greedy_%s" % amp] = (cb == camp).float().mean().item()
            img_amp = vq_decode(vq, camp, g, "none", device).float()
            q["img_psnr_%s_vs_ref" % amp] = psnr(img_amp, img_ref)
            q["img_var_%s" % amp] = img_amp.reshape(img_amp.shape[0], -1).std(1).mean().item()
            print("  code match %-4s    : %.6f  (psnr %.2f dB)" %
                  (amp, q["code_match_greedy_%s" % amp], q["img_psnr_%s_vs_ref" % amp]), flush=True)
        except Exception as e:
            print("  amp quality falhou (%s)" % str(e)[:70], flush=True)
    print("  PSNR img fast/ref  : %.2f dB  (var %.4f vs %.4f)" %
          (q["img_psnr_fast_vs_ref"], q["img_var_ref"], q["img_var_fast"]), flush=True)
    # grafos tambem reproduzem os codigos?
    for tag, (kind, gd, mode) in variant_map.items():
        if not (kind in ("graph", "half") and tag in gen_runs):
            continue
        try:
            src = net_half if kind == "half" else par_net
            fgg = FastParGen(src, cf, compile_scale=True, compile_mode=(mode or "reduce-overhead"),
                             amp=gd)
            with _amp_ctx(device, gd):
                cg = fgg.gen(B=nq, temp=1.0, greedy=True, seed=a.seed)
            m = (cb == cg).float().mean().item()
            q["code_match_%s" % tag] = m
            qi = vq_decode(vq, cg, g, "none", device).float()
            q["img_psnr_%s_vs_ref" % tag] = psnr(qi, img_ref)
            q["img_var_%s" % tag] = qi.reshape(qi.shape[0], -1).std(1).mean().item()
            print("  code match %-18s: %.6f  (psnr %.2f dB)" %
                  (tag, m, q["img_psnr_%s_vs_ref" % tag]), flush=True)
        except Exception as e:
            print("  %s quality falhou (%s)" % (tag, str(e)[:70]), flush=True)
    res["quality"] = q

    # ---------------- 6) fim-a-fim ------------------------------------------ #
    gen_items = [(k, v) for k, v in res.items() if k.startswith("fast_") and k.endswith("_ms")]
    vq_items = [("vq_fp32", res["vq_fp32_ms"])] + [ (k, v) for k, v in res.items()
                                                    if k.startswith("vq_") and k.endswith("_ms")]
    best_gen_tag, res["best_gen_ms"] = min(gen_items, key=lambda kv: kv[1])
    best_vq_tag, res["best_vq_ms"] = min(vq_items, key=lambda kv: kv[1])
    res["best_gen_tag"], res["best_vq_tag"] = best_gen_tag, best_vq_tag
    res["e2e_scale_par_ms"] = res["scale_par_ms"] + res["vq_fp32_ms"]
    res["e2e_fast_ms"] = res["best_gen_ms"] + res["best_vq_ms"]
    res["e2e_speedup_vs_par"] = res["e2e_scale_par_ms"] / res["e2e_fast_ms"]
    if "baseline_ar_ms" in res:
        res["e2e_baseline_ms"] = res["baseline_ar_ms"] + res["vq_fp32_ms"]
        res["e2e_speedup_vs_ar"] = res["e2e_baseline_ms"] / res["e2e_fast_ms"]
    print("--- fim-a-fim (ger + VQ) ---", flush=True)
    print("  escolhido: %s + %s" % (best_gen_tag, best_vq_tag), flush=True)
    print("  scale_par+fp32VQ   : %9.3f ms" % res["e2e_scale_par_ms"], flush=True)
    print("  fast+fastVQ        : %9.3f ms  (%.2fx vs scale_par)" %
          (res["e2e_fast_ms"], res["e2e_speedup_vs_par"]), flush=True)
    if "baseline_ar_ms" in res:
        print("  AR+fp32VQ          : %9.3f ms  (%.1fx vs fast)" %
              (res["e2e_baseline_ms"], res["e2e_speedup_vs_ar"]), flush=True)

    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print("-> %s" % a.out, flush=True)
    print("BENCH_INFER_DONE", flush=True)


if __name__ == "__main__":
    main()
