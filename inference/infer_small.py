"""Fast path de INFERENCIA 512 do NCM pequeno (`small512.pt`) — wrapper fino.

A implementacao medida vive em `opt/kg_cpu/run.py` (autocontida, a mesma que roda
no kernel CPU do Kaggle). Aqui so' re-exportamos a API e oferecemos um CLI:

    python opt/infer_small.py --prompt "a beach at sunset" --out beach.png
    python opt/infer_small.py --prompt "..." --threads 4 --no-cfg

Numeros (media de 5 geracoes, Kaggle CPU: Xeon 2,2 GHz, 4 vCPU, torch 2.11):
ver `docs/OPT-INFER-SMALL.md`. Resumo: o gargalo e' a escala 64x64 (83% da
geracao) e o decoder VQ (486 GFLOP); o CPU fica a ~50 % do pico fp32, entao
bf16/fp16 nao ajudam (ficam 3-6x mais lentos) e so' threads + cortar trabalho
redundante (+5 %) + desligar CFG (2x) mudam o total.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from kg_cpu.run import (FastDec, FastGen, decode_ref, fuse_ups, gen_cfg_baseline,  # noqa: E402
                        gen_plain, load_all, upconv_to_subpixel)

__all__ = ["FastGen", "FastDec", "gen_cfg_baseline", "gen_plain", "decode_ref",
           "load_all", "fuse_ups", "upconv_to_subpixel", "generate_image"]


def generate_image(prompt, threads=4, cfg=True, temp=0.7, topk=16, scale=1.0,
                   seed=1, subpixel=True, device="cpu", models=None, verbose=True):
    """1 prompt -> PIL.Image 512x512 (caminho rapido). Devolve (img, codigos)."""
    import torch
    from PIL import Image
    torch.set_num_threads(int(threads))
    net, tc, cb, dec, clip, cp, meta = models or load_all(device)
    t0 = time.perf_counter()
    tok = clip.text_model(**cp(text=[prompt], return_tensors="pt", padding="max_length",
                               truncation=True, max_length=16).to(device)).last_hidden_state
    t1 = time.perf_counter()
    codes = FastGen(net, tc, device=device).generate(tok, temp, topk, scale, seed=seed,
                                                     use_cfg=cfg)
    t2 = time.perf_counter()
    fd = FastDec(cb, dec, subpixel=subpixel, device=device, verbose=False)
    img = fd(codes)
    t3 = time.perf_counter()
    if verbose:
        print("text %.0f ms | gen %.2f s | decode %.2f s | total %.2f s"
              % ((t1 - t0) * 1e3, t2 - t1, t3 - t2, t3 - t0), flush=True)
    arr = (img.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    return Image.fromarray(arr), codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="a beach with palm trees and blue ocean at sunset")
    ap.add_argument("--out", default="infer_small.png")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-cfg", action="store_true")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    img, _ = generate_image(a.prompt, a.threads, not a.no_cfg, a.temp, a.topk,
                            a.scale, a.seed, device=a.device)
    img.save(a.out)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
