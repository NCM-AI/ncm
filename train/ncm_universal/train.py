"""Universal NCM 1B/533M parallel-prefix trainer (bf16, multi-GPU presets, DiLoCo optional).

Quick examples:
  python -m train.ncm_universal.train --help
  python -m train.ncm_universal.train bench --synthetic 1 --steps 50 --compile default
  HF_TOKEN=... python -m train.ncm_universal.train train --model 1b --data-dir cache --cache-tag general \
      --short-frac 0.5 --text-drop 0.1 --steps 384691 --resume-local ckpt.pt
  HF_TOKEN=... python -m train.ncm_universal.train train --model 1b --cache-grow 1538762 ...
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from functools import partial

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HIRES_DOWN", "8")

try:
    from .profiles import detect_gpu, auto_preset, MODEL_PRESETS
    from .metrics import mfu_pair, JsonlLogger
    from .data import load_cache, BatchGen, SyntheticGen, Prefetcher
    from .fastpath import loss_fn_fast, flops_fast, flops_legacy
    from .infer_opt import TX, K_HIRES
    from .model import TextCond
    from . import diloco as DS
    try:
        from .fused_clip_adamw import FusedClipAdamW
    except Exception:
        FusedClipAdamW = None
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from train.ncm_universal.profiles import detect_gpu, auto_preset, MODEL_PRESETS
    from train.ncm_universal.metrics import mfu_pair, JsonlLogger
    from train.ncm_universal.data import load_cache, BatchGen, SyntheticGen, Prefetcher
    from train.ncm_universal.fastpath import loss_fn_fast, flops_fast, flops_legacy
    from train.ncm_universal.infer_opt import TX, K_HIRES
    from train.ncm_universal.model import TextCond
    from train.ncm_universal import diloco as DS
    try:
        from train.ncm_universal.fused_clip_adamw import FusedClipAdamW
    except Exception:
        FusedClipAdamW = None

import numpy as np
import torch

DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
DEFAULT_SCALES = [1, 2, 4, 8, 16, 32, 64]


def log(*a):
    print(*a, flush=True)


def _sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def _copy_block(dst, src):
    if dst.shape == src.shape:
        dst.copy_(src)
        return tuple(dst.shape)
    n = min(dst.dim(), src.dim())
    sl = tuple(slice(0, min(dst.shape[i], src.shape[i])) for i in range(n))
    dst[sl].copy_(src[sl])
    return tuple(dst[sl].shape)


def partial_warm(net, tc, sd):
    c = t = s = 0
    for name, p in net.state_dict().items():
        if name in sd["tx"]:
            try:
                _copy_block(p, sd["tx"][name].to(p.dtype))
                c += 1
            except Exception:
                s += 1
        else:
            t += 1
    if "textcond" in sd:
        for name, p in tc.state_dict().items():
            if name in sd["textcond"]:
                try:
                    _copy_block(p, sd["textcond"][name].to(p.dtype))
                    c += 1
                except Exception:
                    s += 1
            else:
                t += 1
    return c, t + s, s


def maybe_compile(fn, mode):
    if mode in ("off", "", None, "none"):
        return fn, "eager"
    if mode == "triton-gemm":
        try:
            import torch._inductor.config as ic
            ic.max_autotune_gemm = True
            ic.max_autotune_gemm_backends = "TRITON"
            return torch.compile(fn, mode="default", dynamic=False), "compile:triton-gemm"
        except Exception as e:
            log("COMPILE triton-gemm failed -> eager:", str(e)[:160])
            return fn, "eager"
    try:
        return torch.compile(fn, mode=mode, dynamic=False), "compile:%s" % mode
    except Exception as e:
        log("COMPILE failed -> eager:", str(e)[:160])
        return fn, "eager"


def build_parser():
    ap = argparse.ArgumentParser(description="Universal NCM parallel-prefix trainer/bench")
    ap.add_argument("mode", nargs="?", default="train", choices=["train", "bench", "probe"])
    ap.add_argument("--model", default="1b", choices=list(MODEL_PRESETS))
    ap.add_argument("--d", type=int, default=None)
    ap.add_argument("--nl", type=int, default=None)
    ap.add_argument("--nh", type=int, default=None)
    ap.add_argument("--tc_nl", type=int, default=None)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--peak-tf", type=float, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--grad-ckpt", default=None, help="auto|0|1|K layers")
    ap.add_argument("--optim", default=None, choices=["adamw8bit", "adamw_fused", "adamw", "adamw_foreach"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--fused-clip", type=int, default=1)
    ap.add_argument("--compile", default=None,
                    choices=["off", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs", "triton-gemm"])
    ap.add_argument("--sdpa", default=None, choices=["auto", "flash", "cudnn", "mem_eff", "math"])
    ap.add_argument("--bf16-res", type=int, default=1)
    ap.add_argument("--contig", type=int, default=0)
    ap.add_argument("--xa-bf16-ln", type=int, default=1)
    ap.add_argument("--sdpa-dispatch", default="auto", choices=["auto", "default", "cudnn_large"])
    ap.add_argument("--xattn-impl", default="sdpa", choices=["sdpa", "manual", "eff"])
    ap.add_argument("--merge-head", type=int, default=1)
    ap.add_argument("--scale-weight", default="equal", choices=["token", "sqrt", "equal"])
    ap.add_argument("--ce-chunk", type=int, default=0)
    ap.add_argument("--text-drop", type=float, default=0.1)
    ap.add_argument("--short-frac", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--epochs", type=float, default=0.0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--synthetic-steps", type=int, default=0)
    ap.add_argument("--data-dir", "--cache-dir", dest="cache_dir", default="cache")
    ap.add_argument("--cache-tag", default="general")
    ap.add_argument("--data-blocks", type=int, default=2048)
    ap.add_argument("--prefetch", type=int, default=1)
    ap.add_argument("--resume-local", default="")
    ap.add_argument("--resume-hf", default="", help="repo:path or path (repo=PURE)")
    ap.add_argument("--warm-local", default="")
    ap.add_argument("--warm", default="")
    ap.add_argument("--warm-mode", default="skip", choices=["skip", "exact", "slice"])
    ap.add_argument("--save-dir", default="ckpt")
    ap.add_argument("--out", default="xattn_1b_general.pt")
    ap.add_argument("--no-hf", type=int, default=1)
    ap.add_argument("--hf-repo", default=PURE)
    ap.add_argument("--diloco-run", default="")
    ap.add_argument("--diloco-rank", type=int, default=0)
    ap.add_argument("--diloco-nranks", type=int, default=1)
    ap.add_argument("--diloco-local-steps", type=int, default=1000)
    ap.add_argument("--diloco-rounds", type=int, default=0)
    ap.add_argument("--diloco-repo", default=PURE)
    ap.add_argument("--diloco-timeout", type=int, default=3600)
    ap.add_argument("--diloco-sync-dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--json-log", default="")
    ap.add_argument("--min-free-gb", type=float, default=0.0)
    ap.add_argument("--cpu", action="store_true", help="CPU tiny-model parity/smoke (not for real training)")
    return ap


def resolve_config(a):
    global DEV
    if a.cpu:
        DEV = "cpu"
        info = dict(name="CPU", vram_gb=0.0, capability=[0, 0], sm=0, peak_tf=a.peak_tf or 1.0,
                    bf16_tensor=False, flash_sdpa=False, nvidia_smi="", torch=torch.__version__,
                    cuda="", device="cpu")
    else:
        info = detect_gpu(a.peak_tf)
    p = auto_preset(info, a.model) if not a.cpu else dict(
        d=32, nl=1, nh=2, tc_nl=1, bs=1, accum=1, grad_ckpt=0, optim="adamw_fused")
    for k in ("d", "nl", "nh", "tc_nl"):
        if getattr(a, k) is None:
            setattr(a, k, p[k])
    if a.bs is None:
        a.bs = int(p["bs"])
    if a.accum is None:
        a.accum = int(p["accum"])
    if a.grad_ckpt is None:
        a.grad_ckpt = p["grad_ckpt"]
    else:
        g = str(a.grad_ckpt).strip().lower()
        a.grad_ckpt = 0 if g in ("0", "false", "off", "none") else (1 if g in ("1", "true", "on", "all") else int(g))
    if a.optim is None:
        a.optim = p.get("optim", "adamw_fused")
    if a.compile is None:
        if not a.cpu and ("RTX 6000 Ada" in info["name"] or "RTX 6000" in info["name"] and "Ada" in info["name"]):
            a.compile = "triton-gemm"
        elif "A100" in info["name"] and not a.cpu:
            a.compile = "max-autotune-no-cudagraphs"
        else:
            a.compile = "default"
    if a.sdpa is None:
        a.sdpa = "flash" if info["flash_sdpa"] else "mem_eff"
    if a.sdpa_dispatch == "auto":
        a.sdpa_dispatch = "cudnn_large" if ("H100" in info["name"] or "Hopper" in info["name"]) else "default"
    if a.tc_nl < a.nl:
        raise SystemExit("tc_nl must be >= nl (cross-attn indexed per layer)")
    if a.d % a.nh:
        raise SystemExit("d must be divisible by nh")
    if a.d // a.nh > 128:
        raise SystemExit("head_dim > 128 not supported")
    if not a.cpu and not info["bf16_tensor"]:
        raise SystemExit("GPU %s has no bf16 tensor core (sm %s); this trainer requires bf16 on sm80+" %
                         (info["name"], info["capability"]))
    a._gpu_info = info
    a._peak_tf = float(info["peak_tf"])
    log("GPU", info["name"], "vram_gb=%.1f" % info["vram_gb"], "cap=%s" % info["capability"],
        "torch=%s cuda=%s peak_tf=%.1f" % (info["torch"], info["cuda"], a._peak_tf))
    log("CONFIG model=%s d=%d nl=%d nh=%d tc_nl=%d bs=%d accum=%d eff_bs=%d grad_ckpt=%s optim=%s compile=%s sdpa=%s bf16_res=%d contig=%d xa_ln=%d" % (
        a.model, a.d, a.nl, a.nh, a.tc_nl, a.bs, a.accum, a.bs * a.accum, a.grad_ckpt,
        a.optim, a.compile, a.sdpa, a.bf16_res, a.contig, a.xa_bf16_ln))
    return a, info


def make_model(a):
    net = TX(K_HIRES, DEFAULT_SCALES, 5461, d=a.d, nl=a.nl, nh=a.nh)
    tc = TextCond(d=a.d, nh=a.nh, nl=a.tc_nl)
    ps = list(net.parameters()) + list(tc.parameters())
    if a.optim == "adamw8bit":
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
            kind = "adamw8bit"
        except Exception as e:
            log("adamw8bit unavailable (%s) -> adamw_fused" % str(e)[:100])
            opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
            kind = "adamw_fused"
    elif a.optim == "adamw_foreach":
        opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=True)
        kind = "adamw_foreach"
    elif a.optim == "adamw":
        opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
        kind = "adamw"
    else:
        if getattr(a, "fused_clip", 1) and getattr(a, "clip", 1.0) and FusedClipAdamW is not None:
            try:
                opt = FusedClipAdamW(ps, lr=a.lr, betas=(0.9, 0.95), eps=1e-8,
                                     weight_decay=0.01, max_norm=a.clip)
                opt._clip_inside = True
                kind = "adamw_fused+clip_triton"
            except Exception as e:
                log("FusedClipAdamW unavailable (%s) -> adamw_fused" % str(e)[:100])
                opt = None
        else:
            opt = None
        if opt is None:
            try:
                opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
                kind = "adamw_fused"
            except Exception:
                opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
                kind = "adamw"
    return net, tc, ps, opt, kind


def sdpa_ctx(a):
    if a.sdpa in ("auto", "", None, "default"):
        return nullcontext()
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        m = {"flash": SDPBackend.FLASH_ATTENTION, "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
             "math": SDPBackend.MATH}
        if hasattr(SDPBackend, "CUDNN_ATTENTION"):
            m["cudnn"] = SDPBackend.CUDNN_ATTENTION
        if a.sdpa in m:
            return sdpa_kernel([m[a.sdpa]])
    except Exception as e:
        log("sdpa_ctx fallback auto:", str(e)[:100])
    return nullcontext()


def load_sd(path, a, info):
    if path:
        return torch.load(path, map_location="cpu", weights_only=False)
    if a.warm:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(a.hf_repo, a.warm, repo_type="dataset", token=os.environ.get("HF_TOKEN", ""))
        return torch.load(p, map_location="cpu", weights_only=False)
    return None


def apply_ckpt(net, tc, sd, a):
    same = (sd["tx"]["tok.weight"].shape == net.state_dict()["tok.weight"].shape)
    if same:
        net.load_state_dict(sd["tx"], strict=False)
        if "textcond" in sd:
            tc.load_state_dict(sd["textcond"], strict=False)
        log("loaded exact weights step=%s" % sd.get("step"))
        return int(sd.get("step", 0) or 0)
    if a.warm_mode == "slice":
        c, t, s = partial_warm(net, tc, sd)
        log("partial warm copy=%d skip=%d" % (c, s))
        return 0
    raise RuntimeError("checkpoint shape mismatch (use --warm-mode slice)")


def save_ckpt(net, tc, a, step, why=""):
    os.makedirs(a.save_dir, exist_ok=True)
    path = os.path.join(a.save_dir, a.out)
    tmp = path + ".tmp"
    torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(), "step": int(step),
                "xattn": True, "aligned": True, "d": a.d, "nl": a.nl, "nh": a.nh, "tc_nl": a.tc_nl},
               tmp)
    os.replace(tmp, path)
    if not a.no_hf:
        try:
            from huggingface_hub import HfApi
            HfApi(token=os.environ.get("HF_TOKEN", "")).upload_file(
                path_or_fileobj=path, path_in_repo="ckpt/" + a.out,
                repo_id=a.hf_repo, repo_type="dataset")
            log("HF_UPLOADED ckpt/" + a.out)
        except Exception as e:
            log("HF_UPLOAD_ERR", str(e)[:160])
    log("SAVED", a.out, step, why)


def to_dev(cc, tt, dtype):
    x = torch.from_numpy(cc).to(DEV, non_blocking=True).long()
    tk = torch.from_numpy(tt).to(DEV, non_blocking=True).to(dtype)
    return x, tk


def run_bench(a, info):
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    net, tc, ps, opt, kind = make_model(a)
    net.to(DEV).train(); tc.to(DEV).train()
    fn = partial(loss_fn_fast, scale_weight=a.scale_weight, ce_chunk=a.ce_chunk,
                 bf16_res=bool(a.bf16_res), contig=bool(a.contig), grad_ckpt=a.grad_ckpt,
                 xa_bf16_ln=bool(a.xa_bf16_ln), sdpa_dispatch=a.sdpa_dispatch,
                 xattn_impl=a.xattn_impl, merge_head=bool(a.merge_head))
    fn, how = maybe_compile(fn, a.compile)
    dtype = torch.bfloat16
    gen = torch.Generator(device=DEV).manual_seed(123)
    xs = [torch.randint(0, 256, (a.bs, 5461), device=DEV, dtype=torch.long, generator=gen)
          for _ in range(max(1, a.steps))]
    tks = [(torch.randn(a.bs, 16, 512, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.1).contiguous()
           for _ in range(max(1, a.steps))]

    def step(i):
        opt.zero_grad(set_to_none=True)
        last = None
        for j in range(a.accum):
            x = xs[(i + j) % len(xs)]; tk = tks[(i + j) % len(tks)]
            with sdpa_ctx(a):
                with torch.autocast("cuda", dtype=dtype):
                    loss = fn(net, tc, x, tk) / a.accum
            loss.backward()
            last = loss
        if a.clip > 0 and not getattr(opt, "_clip_inside", False):
            torch.nn.utils.clip_grad_norm_(ps, a.clip)
        opt.step()
        return last

    t0 = time.time()
    try:
        l = step(0)
        _sync()
    except Exception as e:
        import traceback
        traceback.print_exc()
        log("WARMUP_FAIL", type(e).__name__, str(e)[:300]); return 1
    tw = time.time() - t0
    loss0 = float(l.detach()) * a.accum
    alloc0 = (torch.cuda.max_memory_allocated() if DEV == "cuda" else 0) / 1e9
    res0 = (torch.cuda.max_memory_reserved() if DEV == "cuda" else 0) / 1e9
    log("WARMUP %.2fs loss %.4f alloc %.1fGB reserved %.1fGB" % (tw, loss0, alloc0, res0))
    (torch.cuda.reset_peak_memory_stats() if DEV == "cuda" else None)
    if a.profile:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for i in range(1, 3):
                step(i)
            _sync()
        log(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25))
    t0 = time.time()
    for i in range(1, a.steps + 1):
        step(i)
    _sync()
    dt = time.time() - t0
    sps = a.steps / dt
    samp_s = sps * a.bs * a.accum
    mp = mfu_pair(a.d, a.nl, a.nh, a.tc_nl, samp_s, a._peak_tf)
    alloc = (torch.cuda.max_memory_allocated() if DEV == "cuda" else 0) / 1e9
    resv = (torch.cuda.max_memory_reserved() if DEV == "cuda" else 0) / 1e9
    out = dict(gpu=info["name"], vram_gb=info["vram_gb"], peak_tf=a._peak_tf, torch=info["torch"],
               bs=a.bs, accum=a.accum, grad_ckpt=a.grad_ckpt, optim=kind, compile=how,
               sdpa=a.sdpa, sdpa_dispatch=a.sdpa_dispatch, xattn_impl=a.xattn_impl, merge_head=a.merge_head, contig=a.contig, bf16_res=a.bf16_res,
               steps=a.steps, sec_per_step=dt / a.steps, step_per_s=sps, samp_per_s=samp_s,
               alloc_gb=alloc, reserved_gb=resv, warmup_s=tw, loss0=loss0, **mp)
    log("RESULT " + json.dumps(out))
    if a.json_log:
        JsonlLogger(a.json_log).write(out)
    return 0


def main():
    ap = build_parser()
    a = ap.parse_args()
    a, info = resolve_config(a)
    if a.mode == "probe":
        log("GPU_INFO " + json.dumps(info))
        if not a.cpu:
            log("torch", info["torch"], "cuda", info["cuda"], "bf16_tensor", info["bf16_tensor"])
        return 0
    if a.mode == "bench":
        return run_bench(a, info)
    return run_train(a, info)


def run_train(a, info):
    T0 = time.time()
    torch.manual_seed(a.seed + 7 * a.diloco_rank)
    np.random.seed(a.seed + 7 * a.diloco_rank)
    torch.set_float32_matmul_precision("high")
    if a.min_free_gb and not a.cpu:
        free, total = torch.cuda.mem_get_info()
        if free / 1e9 < a.min_free_gb:
            raise SystemExit("only %.1f GB VRAM free (< --min-free-gb %.0f)" % (free / 1e9, a.min_free_gb))
    if a.synthetic or a.cpu:
        log("data synthetic")
        gen = SyntheticGen(a.bs, seed=a.seed)
        data = None
    else:
        data = load_cache(a.cache_dir, a.cache_tag, short_frac=a.short_frac, limit=a.limit)
        log("data cache(mmap) rows=%s codes=%s" % (len(data["codes"]), data["codes"].shape))
        gen = BatchGen(data, a.bs, short_frac=a.short_frac, text_drop=a.text_drop,
                       data_blocks=a.data_blocks, seed=a.seed, rank=a.diloco_rank,
                       nranks=a.diloco_nranks, log=log)
    next_batch = Prefetcher(gen, depth=3).next_batch if a.prefetch and not a.cpu else gen.next_batch

    net, tc, ps, opt, opt_kind = make_model(a)
    size = dict(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl)
    start = 0
    sd = None
    if a.resume_local:
        sd = torch.load(a.resume_local, map_location="cpu", weights_only=False)
    elif a.resume_hf:
        from huggingface_hub import hf_hub_download
        rp = a.resume_hf
        repo, path = (rp.split(":", 1) if ":" in rp else (a.hf_repo, rp))
        sd = torch.load(hf_hub_download(repo, path, repo_type="dataset",
                                       token=os.environ.get("HF_TOKEN", "")),
                        map_location="cpu", weights_only=False)
    elif a.warm_local or a.warm:
        sdp = a.warm_local or a.warm
        if a.warm_local:
            sd = torch.load(sdp, map_location="cpu", weights_only=False)
        else:
            from huggingface_hub import hf_hub_download
            sd = torch.load(hf_hub_download(a.hf_repo, sdp, repo_type="dataset",
                                            token=os.environ.get("HF_TOKEN", "")),
                            map_location="cpu", weights_only=False)
    if sd is not None:
        start = apply_ckpt(net, tc, sd, a)
    net.to(DEV).train(); tc.to(DEV).train()
    log("resume step", start)
    if a.epochs and a.epochs > 0:
        rows = len(data["codes"]) if data is not None else 1538762
        add = int(round(a.epochs * rows / (a.bs * a.accum * max(1, a.diloco_nranks))))
        a.steps = start + add
        log("epochs", a.epochs, "-> steps", start, "->", a.steps)

    loss_kw = dict(scale_weight=a.scale_weight, ce_chunk=a.ce_chunk,
                   bf16_res=bool(a.bf16_res), contig=bool(a.contig),
                   grad_ckpt=a.grad_ckpt, xa_bf16_ln=bool(a.xa_bf16_ln), sdpa_dispatch=a.sdpa_dispatch,
                   xattn_impl=a.xattn_impl, merge_head=bool(a.merge_head))
    fn, how = maybe_compile(partial(loss_fn_fast, **loss_kw), a.compile)
    dtype = torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    @contextmanager
    def run_ctx():
        with sdpa_ctx(a):
            with torch.autocast("cuda" if DEV == "cuda" else "cpu", dtype=dtype):
                yield

    def do_step():
        opt.zero_grad(set_to_none=True)
        last = None
        for _ in range(a.accum):
            cc, tt = next_batch()
            x, tk = to_dev(cc, tt, dtype)
            with run_ctx():
                loss = fn(net, tc, x, tk) / a.accum
            loss.backward()
            last = loss
        if a.clip > 0 and not getattr(opt, "_clip_inside", False):
            torch.nn.utils.clip_grad_norm_(ps, a.clip)
        opt.step()
        return last.detach()

    # protected warmup/compile
    try:
        cc, tt = next_batch()
        x0 = torch.from_numpy(cc).to(DEV).long()
        t0_ = torch.from_numpy(tt).to(DEV).to(dtype)
        t_w = time.time()
        with run_ctx():
            l0 = fn(net, tc, x0, t0_)
        l0.backward()
        opt.zero_grad(set_to_none=True)
        _sync()
        log("warmup %.1fs ce %.4f compile=%s startup %.1fs" % (
            time.time() - t_w, float(l0.detach()), how, time.time() - T0))
        del x0, t0_
    except Exception as e:
        log("warmup/compile failed -> eager:", str(e)[:200])
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        if a.sdpa not in ("auto", ""):
            a.sdpa = "auto"
        fn = partial(loss_fn_fast, **loss_kw)
        how = "eager"
        opt.zero_grad(set_to_none=True)
        cc, tt = next_batch()
        x0, t0_ = to_dev(cc, tt, dtype)
        with run_ctx():
            l0 = fn(net, tc, x0, t0_)
        l0.backward(); opt.zero_grad(set_to_none=True); _sync()
    (torch.cuda.reset_peak_memory_stats() if DEV == "cuda" else None)

    api = None
    if a.diloco_nranks > 1:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN", ""))

    def do_save(step, why=""):
        if a.diloco_nranks > 1 and a.diloco_rank != 0:
            return
        save_ckpt(net, tc, a, step, why)

    # DiLoCo sync helper
    def diloco_sync(rnd, global_step, sync_dir, pre):
        t_sync = time.time()
        rn = "r%03d" % rnd
        own = os.path.join(sync_dir, "%s_k%d.pt" % (rn, a.diloco_rank))
        log("DILOCO_ROUND %d SYNC_START step=%d rank=%d/%d" % (rnd, global_step, a.diloco_rank, a.diloco_nranks))
        DS.save_state_fp16(own, net, tc, rnd, a.diloco_rank, a.diloco_sync_dtype)
        DS.upload(api, a.diloco_repo, own, "%s/%s_k%d.pt" % (pre, rn, a.diloco_rank), log)
        if a.diloco_rank == 0:
            want = {"%s_k%d.pt" % (rn, i) for i in range(a.diloco_nranks)}
            t_wait = time.time()
            while True:
                have = DS.list_files(a.diloco_repo, pre, os.environ.get("HF_TOKEN", ""))
                miss = want - have
                if not miss:
                    break
                if time.time() - t_wait > a.diloco_timeout:
                    raise SystemExit("DILOCO_TIMEOUT round %d missing %s" % (rnd, sorted(miss)))
                time.sleep(3)
            from concurrent.futures import ThreadPoolExecutor
            peer_ids = [i for i in range(a.diloco_nranks) if i != a.diloco_rank]

            def dl(i):
                tp = os.path.join(sync_dir, "%s_peer%d.pt" % (rn, i))
                DS.download(a.diloco_repo, "%s/%s_k%d.pt" % (pre, rn, i), tp,
                            os.environ.get("HF_TOKEN", ""), conns=8, log=log)
                return tp
            with ThreadPoolExecutor(max_workers=max(1, min(4, len(peer_ids)))) as ex:
                peer_paths = list(ex.map(dl, peer_ids))
            avg = os.path.join(sync_dir, "%s_avg.pt" % rn)
            DS.average_files(own, peer_paths, avg, a.diloco_nranks, a.diloco_sync_dtype)
            DS.upload(api, a.diloco_repo, avg, "%s/%s_avg.pt" % (pre, rn), log)
            DS.load_state(net, tc, avg)
            for p in peer_paths + [own]:
                try:
                    os.remove(p)
                except Exception:
                    pass
            log("DILOCO_ROUND %d AVG_READY sync=%.0fs" % (rnd, time.time() - t_sync))
            if not a.no_hf:
                save_ckpt(net, tc, a, global_step)
        else:
            avg_name = "%s_avg.pt" % rn
            t_wait = time.time()
            while avg_name not in DS.list_files(a.diloco_repo, pre, os.environ.get("HF_TOKEN", "")):
                if time.time() - t_wait > a.diloco_timeout:
                    raise SystemExit("DILOCO_TIMEOUT waiting avg round %d" % rnd)
                time.sleep(3)
            avg = os.path.join(sync_dir, avg_name)
            DS.download(a.diloco_repo, "%s/%s" % (pre, avg_name), avg,
                        os.environ.get("HF_TOKEN", ""), conns=8, log=log)
            DS.load_state(net, tc, avg)
            for p in (own, avg):
                try:
                    os.remove(p)
                except Exception:
                    pass
            log("DILOCO_ROUND %d LOADED sync=%.0fs" % (rnd, time.time() - t_sync))
        (torch.cuda.empty_cache() if DEV == "cuda" else None)

    t_loop = time.time()
    tw = time.time()
    step_now = start
    _stopped = False
    mp_last = None
    if a.diloco_nranks > 1:
        if not a.diloco_run or a.diloco_rounds <= 0:
            raise SystemExit("--diloco-run and --diloco-rounds required with --diloco-nranks>1")
        pre = "diloco/" + a.diloco_run
        sync_dir = os.path.join(os.path.dirname(os.path.abspath(a.save_dir)),
                                "sync_" + a.diloco_run.replace("/", "_"))
        os.makedirs(sync_dir, exist_ok=True)
        H = int(a.diloco_local_steps)
        local_done = 0
        for rnd in range(1, a.diloco_rounds + 1):
            for k in range(1, H + 1):
                local_idx = local_done + k
                ce_t = do_step()
                step_now = start + local_idx * a.diloco_nranks
                if local_idx % a.log_every == 0:
                    _sync()
                    now = time.time()
                    sps = a.log_every / max(1e-6, now - tw)
                    samp_s = sps * a.bs * a.accum
                    mp = mfu_pair(a.d, a.nl, a.nh, a.tc_nl, samp_s, a._peak_tf)
                    mp_last = mp
                    log("step %d ce %.4f %.2f step/s %.1f samp/s mfu %.1f%% mfu_fast %.1f%% vram %.1f/%.1fGB" % (
                        step_now, float(ce_t) * a.accum, sps, samp_s, mp["mfu_legacy"], mp["mfu_fast"],
                        (torch.cuda.max_memory_allocated() if DEV == "cuda" else 0) / 1e9, (torch.cuda.max_memory_reserved() if DEV == "cuda" else 0) / 1e9))
                    tw = now
            local_done += H
            gstep = start + local_done * a.diloco_nranks
            diloco_sync(rnd, gstep, sync_dir, pre)
            if a.max_minutes > 0 and (time.time() - t_loop) >= a.max_minutes * 60.0:
                log("TIME_LIMIT_DONE", gstep); _stopped = True; break
        if _stopped:
            log("TIME_LIMIT_DONE step %d" % step_now)
        else:
            log("DILOCO_DONE step %d" % step_now)
    else:
        for step in range(start + 1, a.steps + 1):
            ce_t = do_step()
            step_now = step
            if step % a.log_every == 0:
                _sync()
                now = time.time()
                sps = a.log_every / max(1e-6, now - tw)
                samp_s = sps * a.bs * a.accum
                mp = mfu_pair(a.d, a.nl, a.nh, a.tc_nl, samp_s, a._peak_tf)
                mp_last = mp
                log("step %d ce %.4f %.2f step/s %.1f samp/s mfu %.1f%% mfu_fast %.1f%% vram %.1f/%.1fGB" % (
                    step, float(ce_t) * a.accum, sps, samp_s, mp["mfu_legacy"], mp["mfu_fast"],
                    (torch.cuda.max_memory_allocated() if DEV == "cuda" else 0) / 1e9, (torch.cuda.max_memory_reserved() if DEV == "cuda" else 0) / 1e9))
                tw = now
                if a.json_log:
                    JsonlLogger(a.json_log).write(dict(step=step, ce=float(ce_t) * a.accum,
                                                       step_s=sps, samp_s=samp_s, **mp))
            timed = (a.max_minutes > 0) and ((time.time() - t_loop) >= a.max_minutes * 60.0)
            if step % a.save_every == 0 or step == a.steps or timed:
                why = "TIME_LIMIT" if (timed and step % a.save_every != 0 and step != a.steps) else ""
                do_save(step, why)
                if timed:
                    log("TIME_LIMIT_SAVED", step); _stopped = True; break
        log("TIME_LIMIT_DONE step %d" % step_now if _stopped else "DONE step %d" % step_now)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
