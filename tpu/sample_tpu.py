"""GERAÇÃO NCM no TPU — ParGen (7 passes, 1 forward por escala) em JAX + decode VQ.

O que roda **no TPU** (JAX): o transformer, 7 forwards -> códigos (N, lsum).
O que roda **fora do TPU** (PyTorch, CPU por default): o decoder VQ (`hiresvq_512.pt`)
-> PNG. Decoder é convolução pequena; CPU é ok (use `--decode-device cuda` se houver
GPU na mesma VM). `--decode none` só grava os códigos `.npy`.

Temperatura: 0.7–0.8 (KNOWLEDGE-2026-12-04 §4). Greedy também é válido. `--top-k`
opcional. NÃO use temp 1.0 (parece "quebrado" — é a escala 64 quente).

Uso:
    python tpu/sample_tpu.py --ckpt hirespar_512_landpure.pt --n 4 --temp 0.7
    python tpu/sample_tpu.py --pkl tpu_out/tpu_s512.pkl --greedy --n 1
    python tpu/sample_tpu.py --n 8 --temp 0.75 --top-k 64 --decode none

Licença do projeto: CC BY-NC 4.0 (uso não comercial).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
# decoder/paridade vivem em ../_opt (PyTorch); só usados no decode (fora do TPU)
for _p in (os.path.join(ROOT, "_opt"), os.path.join(ROOT, "opt")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import ncm_jax as M  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="", help=".pt do TX (hirespar_512*.pt)")
    p.add_argument("--pkl", default="", help=".pkl salvo pelo par_train_tpu.py")
    p.add_argument("--sz", type=int, default=512)
    p.add_argument("--down", type=int, default=8)
    p.add_argument("--lsum", type=int, default=0)
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--nl", type=int, default=16)
    p.add_argument("--nh", type=int, default=16)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attn", default="auto", choices=["auto", "xla", "pallas"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--out", default=os.environ.get("NCM_TPU_OUT", "tpu_out"))
    p.add_argument("--tag", default="")
    p.add_argument("--vq", default="", help="hiresvq_512.pt (decoder); '' = procura")
    p.add_argument("--decode", default="auto", choices=["auto", "cpu", "cuda", "none"])
    p.add_argument("--hf-repo", default="", help="repo HF p/ subir codigos/PNGs")
    return p.parse_args()


def build_cfg(a) -> M.NCfg:
    if a.lsum:
        scales, lsum = M.scales_from_lsum(a.lsum), int(a.lsum)
    else:
        g = int(a.sz) // int(a.down)
        scales = tuple(1 << i for i in range(0, int(round(np.log2(g))) + 1))
        lsum = sum(s * s for s in scales)
    return M.NCfg(scales=scales, lsum=lsum, d=a.d, nl=a.nl, nh=a.nh,
                  dtype=a.dtype, attn=a.attn, remat=False)


def load_params(a, cfg: M.NCfg):
    """Carrega params de um `.pkl` (JAX, params-only) ou de um `.pt` (TX/PyTorch)."""
    if a.pkl:
        import pickle
        tmpl = M.init_params(cfg, a.seed)
        with open(a.pkl, "rb") as f:
            payload = pickle.load(f)
        nleaf = len(jax.tree.leaves(tmpl))
        leaves = [jnp.asarray(x) for x in payload["leaves"][:nleaf]]
        bad = [(np.shape(x), np.shape(y)) for x, y in
               zip(leaves, jax.tree.leaves(tmpl)) if np.shape(x) != np.shape(y)]
        if bad:
            raise SystemExit("--pkl: shapes nao batem com a cfg (d/nl/nh/lsum): %s"
                             % bad[:3])
        params = jax.tree.unflatten(jax.tree.structure(tmpl), leaves)
        print("  ckpt JAX %s @%d" % (a.pkl, payload.get("step", 0)), flush=True)
        return params
    if a.ckpt:
        params, step, _ = M.torch_ckpt_to_params(a.ckpt, cfg)
        print("  ckpt TX  %s @%d" % (a.ckpt, step), flush=True)
        return params
    raise SystemExit("--ckpt ou --pkl obrigatorio")


def find_vq(a) -> str:
    if a.vq:
        return a.vq if os.path.exists(a.vq) else ""
    cands = [os.path.join(ROOT, "data", "ckpt", "hiresvq_%d.pt" % a.sz),
             os.path.join(ROOT, "_opt", "w", "hiresvq_%d.pt" % a.sz)]
    for c in cands:
        if os.path.exists(c):
            return c
    g = glob.glob(os.path.join(ROOT, "**", "hiresvq_%d*.pt" % a.sz), recursive=True)
    return g[0] if g else ""


def decode_vq(path_codes: np.ndarray, codes: np.ndarray, cfg: M.NCfg, a):
    """Decode VQ (PyTorch) -> (N,H,W,3) uint8. Fora do TPU, explicitamente."""
    import torch
    from infer_opt import VQ, K_HIRES

    g = int(round(np.sqrt(cfg.scales[-1] ** 2)))
    cf = {"sz": a.sz, "down": a.down, "g": g, "nd": int(round(np.log2(a.down))),
          "scales": list(cfg.scales), "lsum": cfg.lsum}
    if a.decode == "cuda" and torch.cuda.is_available():
        dev = "cuda"
    else:
        dev = "cpu"
    vq = VQ(cf)
    vq.load_state_dict(torch.load(path_codes, map_location="cpu",
                                  weights_only=False)["vq"])
    vq = vq.eval().to(dev)
    idx = torch.from_numpy(codes[:, -g * g:].reshape(-1, g, g).astype(np.int64)).to(dev)
    with torch.inference_mode():
        img = vq.decode(idx).clamp(0, 1).float().cpu().numpy()
    print("  [decode] VQ em %s: %s" % (dev, img.shape), flush=True)
    return (img.transpose(0, 2, 3, 1) * 255.0).astype(np.uint8)


def save_grid(imgs: np.ndarray, path: str, cols: int = 4) -> bool:
    try:
        from PIL import Image
    except Exception:                                             # noqa: BLE001
        return False
    n, h, w, _ = imgs.shape
    cols = max(1, min(cols, n))
    rows = (n + cols - 1) // cols
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = imgs[i]
    Image.fromarray(grid).save(path)
    return True


def main():
    a = parse()
    cfg = build_cfg(a)
    print("=== NCM/TPU geracao (ParGen: %d passes) ===" % cfg.nscales, flush=True)
    print("  jax %s | %s" % (jax.__version__, M.describe()), flush=True)
    print("  cfg scales=%s lsum=%d d=%d nl=%d nh=%d | compute=%s attn=%s"
          % (list(cfg.scales), cfg.lsum, cfg.d, cfg.nl, cfg.nh, cfg.dtype, cfg.attn),
          flush=True)

    params = load_params(a, cfg)
    n = int(a.n)
    gen = jax.jit(lambda p, key: M.gen_codes(p, cfg, key, B=n, temp=a.temp,
                                             greedy=a.greedy, top_k=a.top_k))
    key = jax.random.PRNGKey(a.seed)

    t0 = time.time()
    codes = gen(params, key)               # compila + executa
    jax.block_until_ready(codes)
    t_first = time.time() - t0
    # mede depois de compilado (3 repetições, mesmo key)
    t1 = time.time()
    reps = 3
    for _ in range(reps):
        codes = gen(params, key)
    jax.block_until_ready(codes)
    dt = (time.time() - t1) / reps
    codes_np = np.asarray(codes).astype(np.uint16)
    print("  geracao: %.2f s a 1a vez (compile) | %.3f s / %d imgs = %.1f img/s | "
          "%.0f tok/s (lsum=%d)"
          % (t_first, dt, n, n / dt, n / dt * cfg.lsum, cfg.lsum), flush=True)

    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or ("greedy" if a.greedy else "t%.2f" % a.temp)
    np.save(os.path.join(a.out, "codes_%s.npy" % tag), codes_np)
    print("  codigos -> %s (uint16, %s)" % (os.path.join(a.out, "codes_%s.npy" % tag),
                                            codes_np.shape), flush=True)

    vq = "" if a.decode == "none" else find_vq(a)
    if a.decode != "none" and vq:
        try:
            imgs = decode_vq(vq, codes_np, cfg, a)
            for i in range(n):
                try:
                    from PIL import Image
                    Image.fromarray(imgs[i]).save(
                        os.path.join(a.out, "gen_%s_%02d.png" % (tag, i)))
                except Exception:                                 # noqa: BLE001
                    break
            p = os.path.join(a.out, "grid_%s.png" % tag)
            if save_grid(imgs, p):
                print("  PNG -> %s" % p, flush=True)
            std = imgs.reshape(n, -1).std(1).mean() / 255.0
            print("  nitidez (std) = %.4f  mean = %.3f  [decoder: PyTorch/%s]"
                  % (std, imgs.mean() / 255.0, "cuda" if a.decode == "cuda" else "cpu"),
                  flush=True)
        except Exception as e:                                    # noqa: BLE001
            print("  [decode] falhou (%s) -> so os codigos" % str(e)[:140], flush=True)
    else:
        print("  [decode] NAO decodificado (--decode none ou sem hiresvq_*.pt). "
              "Os codigos estao no .npy; decodifique na GPU/CPU com "
              "`_opt/pipeline2x/sample_land.py` ou `vq.decode(codes[..., -4096:])`.",
              flush=True)

    if a.hf_repo:
        try:
            from huggingface_hub import HfApi
            from huggingface_hub import upload_folder
            upload_folder(repo_id=a.hf_repo, folder_path=a.out, path_in_repo="tpu",
                          repo_type="dataset",
                          token=os.environ.get("HF_TOKEN") or None)
            print("  [hf] -> %s/tpu" % a.hf_repo, flush=True)
        except Exception as e:                                    # noqa: BLE001
            print("  [hf] err %s" % str(e)[:140], flush=True)
    print("SAMPLE_TPU_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
