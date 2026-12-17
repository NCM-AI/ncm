"""exp22 TRAIN (xattn alinhado) — ESCALA (d/nl/nh/tc_nl configuraveis).

Mesma arquitetura, mesma loss, mesmos dados, mesma receita do
`exp22_train_xattn_aligned_fast.py`. A UNICA diferenca e o TAMANHO:
  TX(K, SCALES, LSUM, d, nl, nh) e TextCond(d=d, nh=nh, nl=tc_nl).

Config 400M (medida no pod, ver docs/AMD-USAGE.md):
  --d 1280 --nl 20 --nh 16 --tc_nl 20   (~401M TX + ~131M TextCond = ~532M total)

WARM START: landpure/207M tem d=1024/nl=16, entao `load_state_dict` NAO encaixa.
`--warm-mode slice` (default) copia os blocos que sobrepoem (embeddings/head por
coluna, in_proj por bloco q/k/v, lineares por bloco) e deixa o resto na init.
`--warm-mode skip` treina do zero. `--warm-mode exact` exige shapes iguais.

Uso tipico (MI300X, bs8/bs16):
  HF_TOKEN=... python -u exp/exp22_train_xattn_aligned_400m.py \
      --steps 20000 --bs 8 --lr 1e-4 --d 1280 --nl 20 --nh 16 --tc_nl 20 \
      --compile default --fused \
      --warm ckpt/hirespar_512_landpure.pt --warm-mode slice \
      --out hirespar_512_xattn_aligned_400m.pt > xattn_400m.log 2>&1 &
"""
import argparse
import os
import sys
import time

# --- env ROCm ANTES de importar torch (nao altera a matematica) ---------------
os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")

import numpy as np                      # noqa: E402
import requests                         # noqa: E402
import torch                            # noqa: E402
from huggingface_hub import HfApi, hf_hub_download   # noqa: E402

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


def list_parts(tok, prefixes=("aligned", "aligned2m")):
    """All `part_*_codes.npy` under the given repo prefixes (recursive)."""
    files = HfApi(token=tok).list_repo_files(TEXT, repo_type="dataset")
    return sorted(n for n in files if n.endswith("_codes.npy") and "/part_" in n
                  and any(n.startswith(p + "/") for p in prefixes))


def _dl(args):
    repo, path, tok = args
    return np.load(hf_hub_download(repo, path, repo_type="dataset", token=tok))


def load_data(tok, cache_dir, limit=0, prefixes=("aligned", "aligned2m"), tag="2m"):
    """Carrega (codes uint8 [N,5461], toks fp16 [N,16,512]) — identico ao exp22."""
    cpath = os.path.join(cache_dir, "codes_%s.npy" % tag)
    tpath = os.path.join(cache_dir, "toks_%s.npy" % tag)
    if os.path.exists(cpath) and os.path.exists(tpath):
        t0 = time.time()
        codes, toks = np.load(cpath), np.load(tpath)
        log("cache", codes.shape, toks.shape, "%.1fs" % (time.time() - t0))
        return codes, toks
    parts = list_parts(tok, prefixes)
    if limit:
        parts = parts[:limit]
    log("parts", len(parts))
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(TEXT, p, tok) for p in parts] + \
           [(TEXT, p.replace("_codes.npy", "_tokens.npy"), tok) for p in parts]
    with ThreadPoolExecutor(8) as ex:
        arrs = list(ex.map(_dl, jobs))
    codes = np.concatenate(arrs[:len(parts)], 0)
    toks = np.concatenate(arrs[len(parts):], 0)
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


def _copy_block(dst, src):
    """Copia o bloco que sobrepoe (todas as dimensoes) src -> dst, in-place."""
    if dst.shape == src.shape:
        dst.copy_(src)
        return tuple(dst.shape)
    n = min(dst.dim(), src.dim())
    sl = tuple(slice(0, min(dst.shape[i], src.shape[i])) for i in range(n))
    dst[sl].copy_(src[sl])
    return tuple(dst[sl].shape)


def partial_warm(net, tc, sd):
    """Warm start entre arquiteturas de tamanhos diferentes.

    * in_proj_weight [3d,d]: copia por bloco q/k/v (o layout chunk(3) do MHA).
    * o resto: bloco [min(D0), min(D1), ...] a partir da origem.
    Retorna (n_copiado, n_total, n_pulados).
    """
    pairs = [(net.state_dict(), sd["tx"], "tx")]
    if "textcond" in sd:
        pairs.append((tc.state_dict(), sd["textcond"], "tc"))
    copied = skipped = total = 0
    for dst_sd, src_sd, tag in pairs:
        for name, dst in dst_sd.items():
            total += 1
            src = src_sd.get(name)
            if src is None:            # camada/tensor que a origem nao tem
                skipped += 1
                continue
            try:
                src = src.to(dst.dtype)
                if "in_proj_weight" in name and dst.shape != src.shape:
                    ds, ss = dst.chunk(3, 0), src.chunk(3, 0)
                    for d_, s_ in zip(ds, ss):
                        _copy_block(d_, s_)
                else:
                    _copy_block(dst, src)
                copied += 1
            except Exception as e:
                log("warm-skip %s/%s %s" % (tag, name, str(e)[:60]))
                skipped += 1
    return copied, total, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches por step (throughput)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "fp32"],
                    help="bf16 (Ampere+ default), fp16+GradScaler (T4/V100/P100), fp32 (stable/slow)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    # ---- tamanho (unica mudanca de "receita") ----
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--nl", type=int, default=16)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=16)
    # ---------------------------------------------
    ap.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    ap.add_argument("--warm-mode", default="slice", choices=["slice", "exact", "skip"])
    ap.add_argument("--resume-hf", default="", help="caminho no repo PURE (baixa e retoma)")
    ap.add_argument("--resume-local", default="", help="checkpoint local")
    ap.add_argument("--out", default="hirespar_512_xattn_aligned_400m.pt")
    ap.add_argument("--scale-weight", default="token", choices=["token", "sqrt", "equal"],
                    help="peso por escala no CE; 'equal' dá gradiente ao layout (fix 04/12)")
    ap.add_argument("--text-drop", type=float, default=0.0,
                    help="fração de amostras com texto zerado (habilita CFG na geração)")
    ap.add_argument("--compile", default="off",
                    choices=["off", "default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--fused", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--matmul-high", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--cache-tag", default="2m")
    ap.add_argument("--data-prefixes", default="aligned,aligned2m")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hf", type=int, default=0)
    ap.add_argument("--save-dir", default="/marimo")
    ap.add_argument("--min-free-gb", type=float, default=170.0,
                    help="aborta se a GPU tiver menos VRAM livre que isso (evita dois "
                         "trainers brigando no mesmo pod)")
    a = ap.parse_args()

    if a.min_free_gb:
        free, total = torch.cuda.mem_get_info()
        free_gb, total_gb = free / 1e9, total / 1e9
        log("vram livre %.1f/%.1f GB" % (free_gb, total_gb))
        if free_gb < a.min_free_gb:
            raise SystemExit("ABORTA: so %.1f GB livres (< --min-free-gb %.0f). Ja tem "
                             "treino rodando neste pod? (pkill antes de lancar outro)"
                             % (free_gb, a.min_free_gb))

    tok = os.environ["HF_TOKEN"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.matmul_high:
        torch.set_float32_matmul_precision("high")

    codes, toks = load_data(tok, a.cache_dir, a.limit,
                            tuple(x.strip() for x in a.data_prefixes.split(",") if x.strip()),
                            a.cache_tag)

    size = dict(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl)
    net = TX(K, SCALES, LSUM, d=a.d, nl=a.nl, nh=a.nh)
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl)
    n_tx = sum(p.numel() for p in net.parameters())
    n_tc = sum(p.numel() for p in tc.parameters())
    log("SIZE %s | TX %.1fM + TextCond %.1fM = %.1fM params"
        % (size, n_tx / 1e6, n_tc / 1e6, (n_tx + n_tc) / 1e6))

    start = 0
    sd = None
    if a.warm and a.warm_mode != "skip":
        try:
            sd = torch.load(hf_hub_download(PURE, a.warm, repo_type="dataset", token=tok),
                            map_location="cpu", weights_only=False)
        except Exception as e:
            log("warm falhou (%s) -> do zero" % str(e)[:100])
            sd = None
    if sd is not None:
        same = (sd["tx"]["tok.weight"].shape == net.state_dict()["tok.weight"].shape)
        if a.warm_mode == "exact" and not same:
            raise SystemExit("--warm-mode exact mas shapes diferem (%s)" % a.warm)
        if same:
            net.load_state_dict(sd["tx"], strict=False)
            if "textcond" in sd:
                tc.load_state_dict(sd["textcond"], strict=False)
                start = int(sd.get("step", 0))
            log("warm (exact) %s" % a.warm)
        elif a.warm_mode == "slice":
            c, t, s = partial_warm(net, tc, sd)
            log("warm (slice) %s -> %d/%d tensores copiados, %d pulados"
                % (a.warm, c, t, s))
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
    from functools import partial
    fn, how = maybe_compile(partial(E6.loss_fn, scale_weight=a.scale_weight), a.compile)

    # --- precisao: bf16 (default) / fp16+GradScaler (T4/V100) / fp32 ----------
    from contextlib import nullcontext
    _amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[a.amp]
    _use_scaler = (a.amp == "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=_use_scaler)

    def amp_ctx():
        return torch.autocast("cuda", dtype=_amp_dtype) if _amp_dtype is not None else nullcontext()

    def _backward(loss):
        (scaler.scale(loss) if _use_scaler else loss).backward()

    def _step():
        if _use_scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        if _use_scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

    log("opt fused=%s compile=%s amp=%s bs=%d accum=%d lr=%g"
        % (bool(a.fused), how, a.amp, a.bs, a.accum, a.lr))

    # warmup/compile com shapes reais
    x0 = torch.from_numpy(codes[:a.bs]).long().to(DEV)
    t0_ = torch.from_numpy(toks[:a.bs]).bfloat16().to(DEV)
    t0 = time.time()
    with amp_ctx():
        loss = fn(net, tc, x0, t0_)
    _backward(loss)
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    log("warmup/compile %.1fs | vram alloc %.1fGB reserved %.1fGB"
        % (time.time() - t0, torch.cuda.memory_allocated() / 1e9,
           torch.cuda.memory_reserved() / 1e9))
    log("warmup ce %.4f" % float(loss))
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
            if a.text_drop > 0:
                _m = torch.rand(tk.shape[0], generator=g).to(tk.device) < a.text_drop
                if _m.any():
                    tk = tk.clone()
                    tk[_m] = 0
            with amp_ctx():
                loss = fn(net, tc, x, tk)
            opt.zero_grad(set_to_none=True)
            _backward(loss)
        else:
            opt.zero_grad(set_to_none=True)
            for _ in range(a.accum):
                idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
                x = torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True)
                tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True)
                if a.text_drop > 0:
                    _m = torch.rand(tk.shape[0], generator=g).to(tk.device) < a.text_drop
                    if _m.any():
                        tk = tk.clone()
                        tk[_m] = 0
                with amp_ctx():
                    loss = fn(net, tc, x, tk) / a.accum
                _backward(loss)
        _step()
        step_now = step
        if step % a.log_every == 0:
            torch.cuda.synchronize()
            now = time.time()
            sps = a.log_every / (now - tw)
            bs_tot = a.bs * a.accum
            log("step %d ce %.4f %.2f step/s %.1f samp/s vram %.1fGB"
                % (step, float(loss), sps, sps * bs_tot,
                   torch.cuda.max_memory_reserved() / 1e9))
            tw = now
        if step % a.save_every == 0 or step == a.steps:
            os.makedirs(a.save_dir, exist_ok=True)
            path = os.path.join(a.save_dir, a.out)
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "step": step, "xattn": True, "aligned": True, **size}, path)
            if not a.no_hf:
                try:
                    api.upload_file(path_or_fileobj=path,
                                    path_in_repo="ckpt/" + a.out,
                                    repo_id=PURE, repo_type="dataset")
                except Exception as e:
                    log("hf", str(e)[:80])
            log("SAVED", a.out, step)
    log("XATTN_ALIGNED_400M_DONE")


if __name__ == "__main__":
    main()
