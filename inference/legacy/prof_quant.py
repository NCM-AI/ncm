"""PROF QUANT — as três medidas de apoio do `docs/OPT-TERNARY-v1.md`.

Nenhuma delas quantiza pesos de novo: usam `opt/wquant.py`.

  e2e     : split do e2e neste checkpoint (7 passes vs decoder VQ, 512px/down=8).
  batch   : geracao B=1/4/8 (bf16 vs ternary stream vs int3 stream) — mostra que
            escala linear com B (compute-bound) e que quantizar nao ajuda.
  dequant : custo de desempacotar+dequantizar TODOS os pesos (sem GEMM) — o piso
            que um kernel fundido (LUT) eliminaria.

Uso (GPU):
    python opt/prof_quant.py e2e
    python opt/prof_quant.py batch
    python opt/prof_quant.py dequant

Envs: NCM_CKPT (default /marimo/_opt/hirespar_512.pt), HIRES_DOWN=8, HF_TOKEN.
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, "_opt"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HIRES_DOWN", "8")

import wquant as W                                    # noqa: E402
from infer_opt import cfg_for, VQ                     # noqa: E402
from fast4 import ParGen4                             # noqa: E402

CKPT = os.environ.get("NCM_CKPT", "/marimo/_opt/hirespar_512.pt")


def bench(fn, n=8, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[0] * 1e3


def cmd_e2e():
    cf = cfg_for(512)
    g = cf["g"]
    dev = "cuda"
    pv = os.path.join(ROOT, "data", "ckpt", "hiresvq_512.pt")
    os.makedirs(os.path.dirname(pv), exist_ok=True)
    if not os.path.exists(pv):
        from huggingface_hub import hf_hub_download
        pv = hf_hub_download("jyrrj/ncm-checkpoints", "hiresvq_512.pt",
                             repo_type="dataset",
                             token=os.environ.get("HF_TOKEN") or None,
                             local_dir=os.path.join(ROOT, "data", "ckpt"))
    vq = VQ(cf)
    vq.load_state_dict(torch.load(pv, map_location="cpu", weights_only=False)["vq"])
    vq = vq.eval().to(dev)
    res = {}
    for tag, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        _, net, _sd = W.build_model(512, 8, 1024, 16, 16, CKPT, device=dev, dtype=dtype)
        pg = ParGen4(net, cf)
        with torch.no_grad():
            codes = pg.gen(1, greedy=True, seed=0)
            tg = bench(lambda: pg.gen(1, greedy=True, seed=0), n=10)
        idx = codes[:, -g * g:].reshape(1, g, g)
        del net
        torch.cuda.empty_cache()
        v = vq.to(dtype)
        with torch.no_grad():
            _img = v.decode(idx)
            td = bench(lambda: v.decode(idx), n=10)
        v = vq.to(torch.float32)
        res[tag] = (tg, td)
        print("  %-4s gen %6.1f ms | decoder %5.1f ms | e2e %6.1f ms | share TX %.0f%%"
              % (tag, tg, td, tg + td, 100 * tg / (tg + td)), flush=True)
    b = res["bf16"]
    print("  => no e2e bf16 o TRANSFORMER e' %.0f%% (o 'decoder e' 93%%' era p/ "
          "1024px/down=32)" % (100 * b[0] / (b[0] + b[1])), flush=True)


def cmd_batch():
    cf = cfg_for(512)
    entries = []
    for tag in ("bf16", "tern_pc", "q3_pg"):
        caches = (True,) if tag == "bf16" else (False, True)
        for cache in caches:
            spec = W.select_specs(tag)[tag]
            net, _ = W._build_variant(ARGS, spec, cache=cache, dtype=torch.bfloat16,
                                      device="cuda")
            net.eval()
            name = tag + ("" if cache else "/stream")
            entries.append((name, net, ParGen4(net, cf)))
            print("built", name, flush=True)
    print("\n  B=1/4/8: geracao greedy (7 passes), GPU bf16, min de 6")
    print("  %-20s %9s %9s %9s %11s" % ("variante", "B=1", "B=4", "B=8", "ms/img B=8"))
    for name, net, pg in entries:
        row = [bench(lambda B=B: pg.gen(B=B, greedy=True, seed=0), n=6) for B in (1, 4, 8)]
        print("  %-20s %8.1f %8.1f %8.1f %10.1f"
              % (name, row[0], row[1], row[2], row[2] / 8), flush=True)
        del net
        torch.cuda.empty_cache()


def cmd_dequant():
    for tag in ("tern_pc", "tern5_pc", "q3_pg"):
        spec = W.select_specs(tag)[tag]
        net, _ = W._build_variant(ARGS, spec, cache=False, dtype=torch.bfloat16,
                                  device="cuda")
        qs = [m for m in net.modules() if isinstance(m, W.QTensor)]
        npar = sum(q.n for q in qs)
        nbyte = sum(q.packed.numel() for q in qs)

        def dequant_all():
            with torch.no_grad():
                for q in qs:
                    q._dequant()

        t = bench(dequant_all, n=5, warm=2)
        print("  %-10s %6.1f M pesos -> %5.1f MB empacotado | dequant de TODOS = "
              "%6.1f ms (le %5.1f MB + escreve %6.1f MB bf16 = %.0f GB/s)"
              % (tag, npar / 1e6, nbyte / 1e6, t, nbyte / 1e6, 2 * npar / 1e6,
                 (nbyte + 2 * npar) / 1e9 / (t / 1e3)), flush=True)
        del net
        torch.cuda.empty_cache()


def cmd_scale0():
    """Diagnostico da escala 1 (CLS): mostra se o checkpoint COLAPSOU (todo mundo
    prevendo a mesma classe) — foi o que aconteceu no step 90k e por que o `top1`
    dessa escala e' 0 para toda variante em `quality`."""
    cf = cfg_for(512)
    seq = W.load_real_seqs(ARGS.seq, n=32, lsum=cf["lsum"]).cuda()
    out = {}
    for tag in ("bf16", "q3_pg", "tern_pc"):
        spec = W.select_specs(tag)[tag]
        net, _ = W._build_variant(ARGS, spec, cache=True, dtype=torch.bfloat16,
                                  device="cuda")
        with torch.no_grad():
            r = W.eval_ce(net, cf, seq)
        lg = r["logits"][0].float().reshape(-1, 256)
        k = lg.topk(2, -1).values
        out[tag] = lg
        print("  %-8s CE(escala 1) %.4f | argmax[0:8] %s | top2-gap mediana %.4f"
              % (tag, r["ce_per_scale"][0], lg.argmax(-1)[:8].tolist(),
                 float((k[:, 0] - k[:, 1]).median())), flush=True)
        del net
        torch.cuda.empty_cache()
    b = out["bf16"]
    for tag in ("q3_pg", "tern_pc"):
        x = out[tag]
        print("  %-8s top1 vs bf16 = %.4f | corr dos logits = %.4f"
              % (tag, float((x.argmax(-1) == b.argmax(-1)).float().mean()),
                 float(torch.corrcoef(torch.stack([x.flatten() - x.mean(),
                                                   b.flatten() - b.mean()]))[0, 1])),
              flush=True)


class Args:
    sz, down, dw, nl, nh = 512, 8, 1024, 16, 16
    ckpt = CKPT
    seq = os.environ.get("NCM_SEQ", "/marimo/seq_1m.npy")


ARGS = Args()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "e2e"
    {"e2e": cmd_e2e, "batch": cmd_batch, "dequant": cmd_dequant,
     "scale0": cmd_scale0}[cmd]()
    print("PROF_QUANT_DONE", flush=True)


if __name__ == "__main__":
    main()
