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
import json
import os
import sys
import time

# --- env ROCm/CUDA ANTES de importar torch (nao altera a matematica) -----------
os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inductor_cache"))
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


def _live_meta_path(cache_dir, tag):
    return os.path.join(cache_dir, "meta_%s.live.json" % tag)


def _read_live_meta(cache_dir, tag):
    p = _live_meta_path(cache_dir, tag)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_data(tok, cache_dir, limit=0, prefixes=("aligned", "aligned2m"), tag="2m",
              repo=TEXT, short_frac=0.0, with_short=False, cache_mmap=None):
    """Carrega (codes uint8 [N,5461], toks fp16 [N,16,512]) ou (..., toks_s) se with_short.

    Cache = `codes_<tag>.npy`, `toks_<tag>.npy`, `toks_s_<tag>.npy` (feito por
    `cloud/quad_bootstrap_cache.py`). cache_mmap=None => auto: RAM se <= 26 GB, senao
    mmap (com --prefetch a leitura random lenta do JFS fica escondida atras da GPU).
    """
    need_s = short_frac > 0
    cpath = os.path.join(cache_dir, "codes_%s.npy" % tag)
    tpath = os.path.join(cache_dir, "toks_%s.npy" % tag)
    spath = os.path.join(cache_dir, "toks_s_%s.npy" % tag)
    if os.path.exists(cpath) and os.path.exists(tpath) and (not need_s or os.path.exists(spath)):
        t0 = time.time()
        if cache_mmap is None:
            cache_mmap = True  # mmap e' instantaneo; com --prefetch a leitura fica escondida
        mm = "r" if cache_mmap else None
        codes = np.load(cpath, mmap_mode=mm)
        toks = np.load(tpath, mmap_mode=mm)
        toks_s = np.load(spath, mmap_mode=mm) if need_s else None
        log("cache(%s)" % ("mmap" if cache_mmap else "ram"), codes.shape, toks.shape,
            "short" if toks_s is not None else "", "%.1fs" % (time.time() - t0))
        if with_short:
            return codes, toks, toks_s
        return codes, toks
    files = HfApi(token=tok).list_repo_files(repo, repo_type="dataset")
    parts = sorted(n for n in files if n.endswith("_codes.npy") and "/part_" in n
                   and any(n.startswith(p.rstrip("/") + "/") for p in prefixes))
    if limit:
        parts = parts[:limit]
    log("parts", len(parts), "repo", repo, "short", need_s)
    from concurrent.futures import ThreadPoolExecutor

    def _dl1(p):
        return hf_hub_download(repo, p, repo_type="dataset", token=tok)

    jobs = [p for p in parts]
    jobs += [p.replace("_codes.npy", "_tokens.npy") for p in parts]
    if need_s:
        jobs += [p.replace("_codes.npy", "_tokens_s.npy") for p in parts]
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(_dl1, jobs))
    n = len(parts)
    cp, tp = paths[:n], paths[n:2 * n]
    sp = paths[2 * n:] if need_s else []
    sizes = [np.load(p, mmap_mode="r").shape[0] for p in cp]
    total = int(sum(sizes))
    t0 = time.time()
    codes = np.empty((total, 5461), np.uint8)
    toks = np.empty((total, 16, 512), np.float16)
    toks_s = np.empty((total, 16, 512), np.float16) if need_s else None
    off = 0
    for i in range(n):
        m = sizes[i]
        codes[off:off + m] = np.load(cp[i], mmap_mode="r")
        toks[off:off + m] = np.load(tp[i], mmap_mode="r")
        if need_s:
            toks_s[off:off + m] = np.load(sp[i], mmap_mode="r")
        off += m
    log("data", codes.shape, toks.shape, "short" if need_s else "", "%.1fs" % (time.time() - t0))
    try:
        os.makedirs(cache_dir, exist_ok=True)
        from numpy.lib.format import open_memmap
        mC = open_memmap(cpath, mode="w+", dtype=np.uint8, shape=codes.shape)
        mC[:] = codes
        mC.flush()
        del mC
        mT = open_memmap(tpath, mode="w+", dtype=np.float16, shape=toks.shape)
        mT[:] = toks
        mT.flush()
        del mT
        if need_s:
            mS = open_memmap(spath, mode="w+", dtype=np.float16, shape=toks_s.shape)
            mS[:] = toks_s
            mS.flush()
            del mS
    except Exception as e:
        log("cache-write", str(e)[:80])
    if with_short:
        return codes, toks, toks_s
    return codes, toks


class AsyncUploader:
    """Sobe ckpts em background (thread) para nao travar o loop de treino."""

    def __init__(self, api, repo):
        import queue
        import threading
        self.q = queue.Queue()
        self.api = api
        self.repo = repo
        self.ok = 0
        self.err = 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            path, dest = item
            try:
                self.api.upload_file(path_or_fileobj=path, path_in_repo=dest,
                                     repo_id=self.repo, repo_type="dataset")
                self.ok += 1
                log("HF_UPLOADED", dest)
                try:
                    os.remove(path)
                except Exception:
                    pass
            except Exception as e:
                self.err += 1
                log("hf", str(e)[:100])

    def submit(self, path, dest):
        self.q.put((path, dest))

    def join(self):
        self.q.put(None)
        self.th.join()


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
    ap.add_argument("--warm-local", default="", help="arquivo local p/ warm start (evita HF)")
    ap.add_argument("--warm-mode", default="slice", choices=["slice", "exact", "skip"])
    ap.add_argument("--resume-hf", default="", help="caminho no repo PURE (baixa e retoma)")
    ap.add_argument("--resume-local", default="", help="checkpoint local")
    ap.add_argument("--out", default="hirespar_512_xattn_aligned_400m.pt")
    ap.add_argument("--scale-weight", default="token", choices=["token", "sqrt", "equal"],
                    help="peso por escala no CE; 'equal' dá gradiente ao layout (fix 04/12)")
    ap.add_argument("--text-drop", type=float, default=0.0,
                    help="fração de amostras com texto zerado (habilita CFG na geração)")
    ap.add_argument("--compile", default="off",
                    choices=["off", "default", "reduce-overhead", "max-autotune",
                             "max-autotune-no-cudagraphs"])
    ap.add_argument("--fastpath", type=int, default=0,
                    help="1=usa opt/ncm_fastpath.loss_fn_fast (mesma matematica, menos overhead)")
    ap.add_argument("--fast2", type=int, default=0,
                    help="1=usa opt/ncm_fastpath2.loss_fn_fast2 (prefixo 1x; exige --fastpath 1)")
    ap.add_argument("--fast3", type=int, default=0,
                    help="1=usa opt/ncm_fastpath3.loss_fn_fast3 (all-token packing)")
    ap.add_argument("--sdpa", default="auto", choices=["auto", "flash", "mem_eff", "math", "cudnn"],
                    help="forca backend SDPA (testar por shape na A100)")
    ap.add_argument("--bf16-res", type=int, default=0,
                    help="1=residual/kv em bf16 no fastpath (menos VRAM; A/B paridade)")
    ap.add_argument("--contig", type=int, default=0,
                    help="1=q/k/v contiguos antes do SDPA (fastpath)")
    ap.add_argument("--grad-ckpt", type=int, default=0,
                    help="1=gradient checkpointing por camada (fast/fast3): menos VRAM, +~25-33%% recompute")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adamw8bit"],
                    help="adamw8bit=bitsandbytes AdamW8bit (estados ~1/4; p/ GPU 24GB)")
    ap.add_argument("--fused", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--matmul-high", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--cache-tag", default="2m")
    ap.add_argument("--data-prefixes", default="aligned,aligned2m")
    ap.add_argument("--data-repo", default=TEXT)
    ap.add_argument("--short-frac", type=float, default=0.0,
                    help="fração de amostras com prompt curto (tokens_s, 4 palavras)")
    ap.add_argument("--data-blocks", type=int, default=2048,
                    help="0=linhas aleatorias (lento no JFS); N>0=blocos sequenciais de N linhas "
                         "shuffled na RAM (leitura JFS sequencial ~185MB/s, sem data wait)")
    ap.add_argument("--cache-mmap", type=int, default=-1,
                    help="-1=auto (mmap); 0=RAM; 1=mmap")
    ap.add_argument("--prefetch", type=int, default=1,
                    help="1=thread prefetch do proximo batch (esconde leitura do JFS)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hf", type=int, default=0)
    ap.add_argument("--save-dir", default="/marimo")
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="limite de tempo de treino (min); ao estourar salva ckpt e sai limpo")
    ap.add_argument("--epochs", type=float, default=0.0,
                    help="se >0: roda essa fração de época EXTRA a partir do step atual")
    ap.add_argument("--min-free-gb", type=float, default=0.0,
                    help="aborta se a GPU tiver menos VRAM livre que isso")
    a = ap.parse_args()
    T0 = time.time()
    if a.tc_nl < a.nl:
        raise SystemExit("tc_nl (%d) < nl (%d): cross-attn e' indexado por camada (tc.xa[i]); "
                         "use tc_nl >= nl" % (a.tc_nl, a.nl))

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

    _mm = None if a.cache_mmap < 0 else bool(a.cache_mmap)
    codes, toks, toks_s = load_data(tok, a.cache_dir, a.limit,
                                    tuple(x.strip() for x in a.data_prefixes.split(",") if x.strip()),
                                    a.cache_tag, repo=a.data_repo, short_frac=a.short_frac,
                                    with_short=True, cache_mmap=_mm)
    log("data loaded", codes.shape, "short_frac", a.short_frac,
        "toks_s", None if toks_s is None else toks_s.shape, "startup %.1fs" % (time.time() - T0))

    # --- lazy cache (quad_cache_fast.py): wait only for first slice, rest streams ---
    live = _read_live_meta(a.cache_dir, a.cache_tag)
    live_ready_state = None
    if live is not None and int(live.get("ready_rows", 0)) < len(codes):
        _total = len(codes)
        if live.get("status") == "error":
            raise SystemExit("cache live meta error: %s" % live.get("error"))
        _blk = min(a.data_blocks, 2048) if (a.data_blocks and a.data_blocks > 0) else a.bs
        _need = min(_total, max(a.bs, _blk))
        if not a.data_blocks or a.data_blocks <= 0:
            a.data_blocks = 2048
            _need = min(_total, max(a.bs, min(2048, _total)))
            log("LAZY_CACHE active with random mode -> forcing --data-blocks 2048")
        _t_wait = time.time()
        _r = int(live.get("ready_rows", 0))
        while True:
            _m = _read_live_meta(a.cache_dir, a.cache_tag)
            if _m is not None:
                if _m.get("status") == "error":
                    raise SystemExit("cache live meta error: %s" % _m.get("error"))
                _r = int(_m.get("ready_rows", 0))
                if _r >= _total or _m.get("status") == "done":
                    _r = _total
                    break
                if _r >= _need:
                    break
            if time.time() - _t_wait > 900:
                raise SystemExit("timeout waiting first cache slice (%d/%d rows)" % (_r, _total))
            time.sleep(0.25)
        log("LAZY_CACHE_READY rows %d/%d wait %.1fs (startup %.1fs)" % (
            _r, _total, time.time() - _t_wait, time.time() - T0))
        if _r < _total:
            live_ready_state = {"ready": _r, "total": _total, "full_logged": False,
                                "last_warn": 0.0}

    size = dict(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl)
    net = TX(K, SCALES, LSUM, d=a.d, nl=a.nl, nh=a.nh)
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl)
    n_tx = sum(p.numel() for p in net.parameters())
    n_tc = sum(p.numel() for p in tc.parameters())
    log("SIZE %s | TX %.1fM + TextCond %.1fM = %.1fM params"
        % (size, n_tx / 1e6, n_tc / 1e6, (n_tx + n_tc) / 1e6))

    start = 0
    sd = None
    if (a.warm or a.warm_local) and a.warm_mode != "skip":
        try:
            if a.warm_local:
                sd = torch.load(a.warm_local, map_location="cpu", weights_only=False)
            else:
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
            log("warm (exact) %s" % (a.warm_local or a.warm))
        elif a.warm_mode == "slice":
            c, t, s = partial_warm(net, tc, sd)
            log("warm (slice) %s -> %d/%d tensores copiados, %d pulados"
                % (a.warm_local or a.warm, c, t, s))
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
    if a.epochs and a.epochs > 0:
        _add = int(round(a.epochs * len(codes) / (a.bs * a.accum)))
        a.steps = start + _add
        log("epochs", a.epochs, "-> steps", start, "->", a.steps,
            "N", len(codes), "eff_bs", a.bs * a.accum)

    ps = list(net.parameters()) + list(tc.parameters())
    opt_kind = "adamw_fused" if a.fused else "adamw"
    if a.optim == "adamw8bit":
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
            opt_kind = "adamw8bit"
        except Exception as e:
            log("adamw8bit indisponivel (%s) -> AdamW" % str(e)[:110])
            opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                                    fused=bool(a.fused))
    else:
        opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                                fused=bool(a.fused))
    from functools import partial
    base_fn = partial(E6.loss_fn, scale_weight=a.scale_weight)
    if a.fastpath or a.fast2 or a.fast3:
        sys.path.insert(0, os.path.join(ROOT, "opt"))
        try:
            if a.fast3:
                import ncm_fastpath3 as NF3
                base_fn = partial(NF3.loss_fn_fast3, scale_weight=a.scale_weight,
                                  bf16_res=bool(a.bf16_res), contig=bool(a.contig),
                                  grad_ckpt=bool(a.grad_ckpt))
                log("loss_fn: fast3 (ncm_fastpath3) bf16_res=%d contig=%d grad_ckpt=%d"
                    % (a.bf16_res, a.contig, a.grad_ckpt))
            elif a.fast2:
                import ncm_fastpath2 as NF2
                base_fn = partial(NF2.loss_fn_fast2, scale_weight=a.scale_weight)
                log("loss_fn: fast2 (ncm_fastpath2); grad_ckpt/bf16_res ignorados no fast2")
            else:
                import ncm_fastpath as NF
                base_fn = partial(NF.loss_fn_fast, scale_weight=a.scale_weight,
                                  bf16_res=bool(a.bf16_res), contig=bool(a.contig),
                                  grad_ckpt=bool(a.grad_ckpt))
                log("loss_fn: fast (ncm_fastpath) bf16_res=%d contig=%d grad_ckpt=%d"
                    % (a.bf16_res, a.contig, a.grad_ckpt))
        except Exception as e:
            log("fastpath import falhou (%s) -> E6" % str(e)[:120])
    fn, how = maybe_compile(base_fn, a.compile)

    # --- precisao: bf16 (default) / fp16+GradScaler (T4/V100) / fp32 ----------
    from contextlib import nullcontext, contextmanager
    _amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[a.amp]
    _use_scaler = (a.amp == "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=_use_scaler)

    def amp_ctx():
        return torch.autocast("cuda", dtype=_amp_dtype) if _amp_dtype is not None else nullcontext()

    def sdpa_ctx():
        if a.sdpa in ("auto", ""):
            return nullcontext()
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            m = {"flash": SDPBackend.FLASH_ATTENTION,
                 "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
                 "math": SDPBackend.MATH}
            if hasattr(SDPBackend, "CUDNN_ATTENTION"):
                m["cudnn"] = SDPBackend.CUDNN_ATTENTION
            if a.sdpa in m:
                return sdpa_kernel([m[a.sdpa]])
        except Exception as e:
            log("sdpa_ctx falhou (%s) -> auto" % str(e)[:80])
        return nullcontext()

    @contextmanager
    def run_ctx():
        with sdpa_ctx():
            with amp_ctx():
                yield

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

    n_params = n_tx + n_tc
    try:
        sys.path.insert(0, os.path.join(ROOT, "opt"))
        import ncm_fastpath as _NFm
        _fl = _NFm.flops_per_sample(a.d, a.nl, a.tc_nl, a.nh)["train_tflop"]
    except Exception:
        _fl = 52.57 if n_params > 700e6 else 27.78
    log("opt %s compile=%s fastpath=%d fast2=%d fast3=%d sdpa=%s amp=%s bs=%d accum=%d lr=%g grad_ckpt=%d | %.2f TFLOPs/sample (MFU pico 312 TF)"
        % (opt_kind, how, a.fastpath, a.fast2, a.fast3, a.sdpa, a.amp, a.bs, a.accum, a.lr,
           a.grad_ckpt, _fl))

    # warmup/compile com shapes reais (fallback seguro p/ eager se compile falhar em runtime)
    x0 = torch.from_numpy(codes[:a.bs]).long().to(DEV)
    t0_ = torch.from_numpy(toks[:a.bs]).bfloat16().to(DEV)
    t0 = time.time()
    try:
        with run_ctx():
            loss = fn(net, tc, x0, t0_)
        _backward(loss)
    except Exception as e:
        log("compile/runtime warmup falhou -> eager:", str(e)[:160])
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        fn, how = base_fn, "eager"
        if a.sdpa not in ("auto", ""):
            log("retry warmup com sdpa auto (era %s)" % a.sdpa)
            a.sdpa = "auto"
        opt.zero_grad(set_to_none=True)
        with run_ctx():
            loss = fn(net, tc, x0, t0_)
        _backward(loss)
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    log("warmup/compile %.1fs | vram alloc %.1fGB reserved %.1fGB"
        % (time.time() - t0, torch.cuda.max_memory_allocated() / 1e9,
           torch.cuda.max_memory_reserved() / 1e9))
    log("warmup ce %.4f | startup_total %.1fs | compile=%s" % (float(loss), time.time() - T0, how))
    del x0, t0_
    torch.cuda.reset_peak_memory_stats()

    api = HfApi(token=tok)
    up = AsyncUploader(api, PURE) if not a.no_hf else None
    g = torch.Generator().manual_seed(a.seed + 1)
    tw = time.time()
    step_now = start

    step_ret = "step%s" % start

    def _save(step, why=""):
        os.makedirs(a.save_dir, exist_ok=True)
        path = os.path.join(a.save_dir, a.out)
        upath = path + ".step%d" % step
        os.makedirs(os.path.dirname(upath) or ".", exist_ok=True)
        torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                    "step": step, "xattn": True, "aligned": True, **size}, upath)
        is_final = (step == a.steps) or bool(why)
        if is_final:
            # mantem local no caminho fixo p/ resume instantaneo; upload final e' feito
            # no compute CPU (GRATIS) depois de parar a GPU
            try:
                os.replace(upath, path)
            except Exception:
                import shutil
                shutil.copyfile(upath, path)
                os.remove(upath)
            # limpa intermediarios antigos
            pfx = os.path.basename(path) + ".step"
            try:
                for fn in os.listdir(a.save_dir):
                    if fn.startswith(pfx):
                        try:
                            os.remove(os.path.join(a.save_dir, fn))
                        except Exception:
                            pass
            except Exception:
                pass
            log("SAVED_FINAL", a.out, step, why)
        else:
            if up is not None:
                up.submit(upath, "ckpt/" + a.out)
            else:
                # sem upload mid-run: mantem so o ultimo intermediario local (fallback crash)
                pfx = os.path.basename(path) + ".step"
                try:
                    for fn in os.listdir(a.save_dir):
                        if fn.startswith(pfx) and fn != os.path.basename(upath):
                            try:
                                os.remove(os.path.join(a.save_dir, fn))
                            except Exception:
                                pass
                except Exception:
                    pass
            log("SAVED", a.out, step, why)

    def _mk_batch_cpu_random():
        idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
        cc = np.array(codes[idx], dtype=np.uint8)
        tt = np.array(toks[idx], dtype=np.float16)
        if toks_s is not None and a.short_frac > 0:
            ms = torch.rand(len(idx), generator=g).numpy() < a.short_frac
            if ms.any():
                tt[ms] = toks_s[idx[ms]]
        if a.text_drop > 0:
            _m = torch.rand(idx.shape[0], generator=g).numpy() < a.text_drop
            if _m.any():
                tt[_m] = 0
        return cc, tt

    # --- leitura em BLOCOS sequenciais (JFS ~185MB/s) + shuffle dentro do bloco ---
    _BS = {"C": None, "T": None, "S": None, "len": 0, "ptr": 0, "perm": None, "bi": 0}

    def _load_next_block():
        nonlocal live_ready_state
        n = len(codes)
        sz = int(a.data_blocks)
        if live_ready_state is not None:
            _m = _read_live_meta(a.cache_dir, a.cache_tag)
            if _m is not None and _m.get("status") == "error":
                raise RuntimeError("cache live meta error: %s" % _m.get("error"))
            if _m is None:
                ready = min(n, int(live_ready_state.get("ready", 0)))
            elif _m.get("status") == "done":
                ready = n
            else:
                ready = min(n, int(_m.get("ready_rows", 0)))
            live_ready_state["ready"] = ready
            if ready < n:
                # only read blocks fully inside [0, ready); wait if none yet
                while ready < n and ready < sz:
                    if time.time() - live_ready_state.get("last_warn", 0) > 10:
                        log("LAZY_CACHE_WAIT ready %d/%d rows" % (ready, n))
                        live_ready_state["last_warn"] = time.time()
                    time.sleep(0.25)
                    _m = _read_live_meta(a.cache_dir, a.cache_tag) or {}
                    ready = n if _m.get("status") == "done" else min(n, int(_m.get("ready_rows", 0)))
                if ready < n:
                    nfull = ready // sz
                    bi = int(np.random.randint(0, max(1, nfull)))
                    s = bi * sz
                    e = min(ready, s + sz)
                    Cb = np.array(codes[s:e], dtype=np.uint8)
                    Tb = np.array(toks[s:e], dtype=np.float16)
                    Sb = None
                    if toks_s is not None and a.short_frac > 0:
                        Sb = np.array(toks_s[s:e], dtype=np.float16)
                    order = torch.randperm(e - s, generator=g).numpy()
                    _BS["C"] = Cb[order]
                    _BS["T"] = Tb[order]
                    _BS["S"] = Sb[order] if Sb is not None else None
                    _BS["len"] = int(e - s)
                    _BS["ptr"] = 0
                    return
            if not live_ready_state["full_logged"]:
                live_ready_state["full_logged"] = True
                log("LAZY_CACHE_FULL rows %d/%d -> full dataset available (t=%.1fs)" % (
                    ready, n, time.time() - tw))
            live_ready_state = None  # fall through to normal full-cache perm
        if _BS["perm"] is None:
            nb = (n + sz - 1) // sz
            _BS["perm"] = torch.randperm(nb, generator=g).numpy()
            _BS["bi"] = 0
        bi = int(_BS["perm"][_BS["bi"] % len(_BS["perm"])])
        _BS["bi"] += 1
        s = bi * sz
        e = min(n, s + sz)
        Cb = np.array(codes[s:e], dtype=np.uint8)
        Tb = np.array(toks[s:e], dtype=np.float16)
        Sb = None
        if toks_s is not None and a.short_frac > 0:
            Sb = np.array(toks_s[s:e], dtype=np.float16)
        order = torch.randperm(e - s, generator=g).numpy()
        _BS["C"] = Cb[order]
        _BS["T"] = Tb[order]
        _BS["S"] = Sb[order] if Sb is not None else None
        _BS["len"] = int(e - s)
        _BS["ptr"] = 0

    def _mk_batch_cpu_block():
        if _BS["C"] is None or _BS["ptr"] + a.bs > _BS["len"]:
            _load_next_block()
        p = _BS["ptr"]
        q = p + a.bs
        cc = _BS["C"][p:q]
        tt = _BS["T"][p:q]
        copied = False
        if _BS["S"] is not None and a.short_frac > 0:
            ms = torch.rand(a.bs, generator=g).numpy() < a.short_frac
            if ms.any():
                if not copied:
                    tt = np.array(tt, dtype=np.float16, copy=True)
                    copied = True
                tt[ms] = _BS["S"][p:q][ms]
        if a.text_drop > 0:
            _m = torch.rand(a.bs, generator=g).numpy() < a.text_drop
            if _m.any():
                if not copied:
                    tt = np.array(tt, dtype=np.float16, copy=True)
                    copied = True
                tt[_m] = 0
        _BS["ptr"] = q
        return cc, tt

    _mk_batch_cpu = _mk_batch_cpu_block if (a.data_blocks and a.data_blocks > 0) else _mk_batch_cpu_random

    def _to_dev(cc, tt):
        x = torch.from_numpy(cc).long().to(DEV, non_blocking=True)
        tk = torch.from_numpy(tt).bfloat16().to(DEV, non_blocking=True)
        return x, tk

    if a.prefetch > 0:
        import queue
        import threading
        _q = queue.Queue(maxsize=3)

        def _producer():
            try:
                while True:
                    _q.put(_mk_batch_cpu())
            except Exception as _e:
                _q.put(_e)

        _th = threading.Thread(target=_producer, daemon=True)
        _th.start()

        def _next_batch():
            it = _q.get()
            if isinstance(it, Exception):
                raise it
            return it
    else:
        _next_batch = _mk_batch_cpu

    t_loop = time.time()
    _stopped = False
    for step in range(start + 1, a.steps + 1):
        opt.zero_grad(set_to_none=True)   # antes do forward: nao segura grads antigos na RAM/VRAM
        if a.accum <= 1:
            x, tk = _to_dev(*_next_batch())
            with run_ctx():
                loss = fn(net, tc, x, tk)
            _backward(loss)
        else:
            for _ in range(a.accum):
                x, tk = _to_dev(*_next_batch())
                with run_ctx():
                    loss = fn(net, tc, x, tk) / a.accum
                _backward(loss)
        _step()
        step_now = step
        if step % a.log_every == 0:
            torch.cuda.synchronize()
            now = time.time()
            sps = a.log_every / (now - tw)
            bs_tot = a.bs * a.accum
            mfu = (_fl * 1e12 * sps * bs_tot) / 312e12 * 100.0
            log("step %d ce %.4f %.2f step/s %.1f samp/s mfu %.1f%% vram alloc %.1fGB reserved %.1fGB"
                % (step, float(loss), sps, sps * bs_tot, mfu,
                   torch.cuda.max_memory_allocated() / 1e9,
                   torch.cuda.max_memory_reserved() / 1e9))
            tw = now
        timed = (a.max_minutes > 0) and ((time.time() - t_loop) >= a.max_minutes * 60.0)
        if step % a.save_every == 0 or step == a.steps or timed:
            why = "TIME_LIMIT" if (timed and step % a.save_every != 0 and step != a.steps) else ""
            _save(step, why)
            if timed:
                log("TIME_LIMIT_SAVED", step)
                _stopped = True
                break
    # upload final e' feito no CPU (free) pelo orquestrador depois de parar a GPU;
    # nao bloqueia o fim do treino (up.loader e' daemon; ckpts finais ficam locais)
    log("TIME_LIMIT_DONE step %d" % step_now if _stopped else "XATTN_ALIGNED_400M_DONE step %d" % step_now)


if __name__ == "__main__":
    main()
