"""exp22 TRAIN (xattn alinhado) — versao RAPIDA (mesma arquitetura, mesma loss, mesmos dados).

Otimizacoes (todas de implementacao/sistema; NAO mudam TX/TextCond/objetivo/dados):
  * batch maior (--bs 32) e/ou --accum para throughput
  * AdamW fundido (fused=True)  -> 1 kernel por param
  * torch.compile no passo (mode default | reduce-overhead/cudagraphs | max-autotune)
  * set_float32_matmul_precision('high') + bf16 no compute (autocast)
  * env ROCm (PYTORCH_HIP_ALLOC_CONF=expandable_segments, MIOPEN_FIND_MODE=FAST, ...)
  * cache local dos shards (evita refazer download a cada restart)
  * step/s MEDIDO por janela (o contador antigo acumulava o step de resume)

Uso tipico (MI300X):
  HF_TOKEN=... python -u exp/exp22_train_xattn_aligned_fast.py \
      --steps 40000 --bs 32 --lr 5e-5 --compile reduce-overhead --fused \
      --resume-hf ckpt/hirespar_512_xattn_aligned_40k.pt \
      --out hirespar_512_xattn_aligned_40k.pt > xattn_amd40_fast.log 2>&1 &

CE deve ser igual ao exp22 original no mesmo batch/seed (mesma loss, mesmos pesos).
"""
import argparse
import json
import os
import sys
import time

# --- env ROCm ANTES de importar torch (nao altera a matematica) ---------------
os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")

import numpy as np
import requests
import torch
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp6_text_xattn as E6          # noqa: E402
from infer_opt import K_HIRES, TX     # noqa: E402

DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES


def log(*a):
    print(*a, flush=True)


def list_parts(tok):
    r = requests.get("https://huggingface.co/api/datasets/%s/tree/main/aligned" % TEXT,
                     headers={"Authorization": "Bearer " + tok}, timeout=60)
    names = [x["path"] for x in r.json()]
    return sorted(n for n in names if n.endswith("_codes.npy"))


def load_data(tok, cache_dir, limit=0):
    """Carrega (codes uint8 [N,5461], toks fp16 [N,16,512]) — identico ao exp22."""
    cpath, tpath = os.path.join(cache_dir, "codes.npy"), os.path.join(cache_dir, "toks.npy")
    if os.path.exists(cpath) and os.path.exists(tpath):
        t0 = time.time()
        codes, toks = np.load(cpath), np.load(tpath)
        log("cache", codes.shape, toks.shape, "%.1fs" % (time.time() - t0))
        return codes, toks
    parts = list_parts(tok)
    if limit:
        parts = parts[:limit]
    log("parts", len(parts))
    codes, toks = [], []
    for p in parts:
        codes.append(np.load(hf_hub_download(TEXT, p, repo_type="dataset", token=tok)))
        toks.append(np.load(hf_hub_download(TEXT, p.replace("_codes.npy", "_tokens.npy"),
                                            repo_type="dataset", token=tok)))
    codes = np.concatenate(codes, 0)
    toks = np.concatenate(toks, 0)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cpath, codes)
        np.save(tpath, toks)
    except Exception as e:
        log("cache-write", str(e)[:80])
    log("data", codes.shape, toks.shape)
    return codes, toks


def maybe_compile(fn, mode):
    if mode in ("off", "", None):
        return fn, "eager"
    try:
        cfn = torch.compile(fn, mode=mode, dynamic=False)
        return cfn, "compile:%s" % mode
    except Exception as e:
        log("COMPILE failed", str(e)[:200])
        return fn, "eager"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches por step (throughput)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    ap.add_argument("--resume-hf", default="", help="caminho no repo PURE (baixa e retoma)")
    ap.add_argument("--resume-local", default="", help="checkpoint local")
    ap.add_argument("--out", default="hirespar_512_xattn_aligned_40k.pt")
    ap.add_argument("--compile", default="off", choices=["off", "default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--fused", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--matmul-high", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hf", type=int, default=0)
    a = ap.parse_args()

    tok = os.environ["HF_TOKEN"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.matmul_high:
        torch.set_float32_matmul_precision("high")

    codes, toks = load_data(tok, a.cache_dir, a.limit)

    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    sd = torch.load(hf_hub_download(PURE, a.warm, repo_type="dataset", token=tok),
                    map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    tc = E6.TextCond()
    start = int(sd.get("step", 0))
    if "textcond" in sd:
        tc.load_state_dict(sd["textcond"])
        start = int(sd.get("step", 0))
    if a.resume_hf:
        p = hf_hub_download(PURE, a.resume_hf, repo_type="dataset", token=tok)
        sd = torch.load(p, map_location="cpu", weights_only=False)
        net.load_state_dict(sd["tx"])
        tc.load_state_dict(sd["textcond"])
        start = int(sd.get("step", 0))
    if a.resume_local:
        sd = torch.load(a.resume_local, map_location="cpu", weights_only=False)
        net.load_state_dict(sd["tx"])
        tc.load_state_dict(sd["textcond"])
        start = int(sd.get("step", 0))
    net.to(DEV).train()
    tc.to(DEV).train()
    log("resume step", start)

    ps = list(net.parameters()) + list(tc.parameters())
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                            fused=bool(a.fused))
    fn, how = maybe_compile(E6.loss_fn, a.compile)
    log("opt fused=%s compile=%s bs=%d accum=%d" % (bool(a.fused), how, a.bs, a.accum))

    # warmup/compile com shapes reais
    x0 = torch.from_numpy(codes[:a.bs]).long().to(DEV)
    t0_ = torch.from_numpy(toks[:a.bs]).bfloat16().to(DEV)
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = fn(net, tc, x0, t0_)
    loss.backward(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    log("warmup/compile %.1fs" % (time.time() - t0))
    del x0, t0_

    api = HfApi(token=tok)
    g = torch.Generator().manual_seed(a.seed + 1)
    tw = time.time()
    step_now = start
    for step in range(start + 1, a.steps + 1):
        if a.accum <= 1:
            idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
            x = torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True)
            tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(net, tc, x, tk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
        else:
            opt.zero_grad(set_to_none=True)
            for _ in range(a.accum):
                idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
                x = torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True)
                tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = fn(net, tc, x, tk) / a.accum
                loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        step_now = step
        if step % a.log_every == 0:
            torch.cuda.synchronize()
            now = time.time()
            sps = a.log_every / (now - tw)
            bs_tot = a.bs * a.accum
            log("step %d ce %.4f %.2f step/s %.1f samp/s" % (step, float(loss), sps, sps * bs_tot))
            tw = now
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "step": step, "xattn": True, "aligned": True}, "/marimo/" + a.out)
            if not a.no_hf:
                try:
                    api.upload_file(path_or_fileobj="/marimo/" + a.out,
                                    path_in_repo="ckpt/" + a.out, repo_id=PURE, repo_type="dataset")
                except Exception as e:
                    log("hf", str(e)[:80])
            log("SAVED", a.out, step)
    log("XATTN_ALIGNED_FAST_DONE")


if __name__ == "__main__":
    main()
