"""Shared training-optimization utilities: AMP, fused optimizers, torch.compile,
causal-mask cache, channels_last, thread/backend setup and a device-aware timer.

Everything here is CPU *and* GPU safe and degrades gracefully:
  * ``torch.compile`` needs a C++ toolchain.  On Linux+MIG/CUDA it "just works";
    on Windows it needs MSVC ``cl.exe`` on ``PATH`` (see ``_opt/RELATORIO-TRAIN-OPT.md``).
    If compilation is unavailable we log the reason once and fall back to eager.
  * ``fused AdamW`` exists on CPU since torch 2.3 and on CUDA (apex/foreach) before
    that; if it is unavailable we fall back to ``foreach`` AdamW.
  * ``GradScaler`` is only ever created for fp16 on CUDA -- bf16 has an 8-bit
    exponent (same range as fp32) so it needs no loss scaling, and CPU fp16 scaling
    buys nothing.

See ``_opt/RELATORIO-TRAIN-OPT.md`` for the *why* behind every switch.
"""
from __future__ import annotations

import contextlib
import os
import time

import torch
import torch.nn as nn

# --------------------------------------------------------------------------------------
# backend / threads
# --------------------------------------------------------------------------------------


def setup_backend(device: str = "cuda", threads: int | None = None, allow_tf32: bool = True,
                  cudnn_benchmark: bool = True) -> str:
    """Set the global knobs that the original scripts never set.

    ``threads``      -- torch defaults to #physical-cores, which is already the right
                        number on a pod; on a shared/laptop box it can be wrong, so we
                        make it explicit.  CPU-only win.
    ``allow_tf32``   -- lets cuBLAS use TF32 tensor cores for fp32 matmuls (~8x on A100/
                        MI300 for the fp32 fallback).  No-op on CPU.
    ``benchmark``    -- cuDNN autotunes conv algos for the fixed input shape; the VQ loop
                        has one shape, so this is a clear win on GPU.
    ``mkldnn``       -- oneDNN path for CPU conv/linear (on by default, kept explicit).
    """
    if threads:
        torch.set_num_threads(int(threads))
        torch.set_num_interop_threads(max(1, min(4, int(threads))))
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    torch.backends.mkldnn.enabled = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    return device


def is_cuda(device: str) -> bool:
    return str(device).startswith("cuda")


# --------------------------------------------------------------------------------------
# autocast / mixed precision
# --------------------------------------------------------------------------------------


class AMP:
    """One object that owns the autocast dtype *and* the matching loss scaler.

    Usage::

        amp = AMP("bf16", device)
        with amp.ctx():
            loss = ...
        amp.step(opt, params, loss, clip=1.0)   # does zero_grad/backward/clip/step right
    """

    def __init__(self, mode: str = "bf16", device: str = "cuda"):
        mode = (mode or "none").lower()
        self.mode = mode
        self.device = "cuda" if is_cuda(device) else "cpu"
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mode)
        self.enabled = self.dtype is not None
        self.scaler = None
        if self.enabled and mode == "fp16" and self.device == "cuda":
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except TypeError:  # torch < 2.4
                self.scaler = torch.cuda.amp.GradScaler()

    def ctx(self):
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast(self.device, dtype=self.dtype)

    # -- one correct AMP optimizer step (optionally gradient-accumulated) -----------
    def optimize(self, opt: torch.optim.Optimizer, params, loss_fns, clip: float | None = 1.0):
        """zero_grad -> (scaled) backward x len(loss_fns) -> unscale -> clip -> step.

        ``loss_fns`` is a list of thunks (micro-batches); the order matters and is the
        classic AMP footgun: ``unscale_`` must run *before* ``clip_grad_norm_`` and the
        optimizer step must be gated by the scaler so an inf/nan step is skipped.
        """
        if not isinstance(loss_fns, (list, tuple)):
            loss_fns = [loss_fns]
        opt.zero_grad(set_to_none=True)
        for fn in loss_fns:
            with self.ctx():
                loss = fn() / len(loss_fns)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
        if clip is not None:
            if self.scaler is not None:
                self.scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, clip)
        else:
            gn = None
        if self.scaler is not None:
            self.scaler.step(opt)
            self.scaler.update()
        else:
            opt.step()
        return gn

    def step(self, opt: torch.optim.Optimizer, params, loss, clip: float | None = 1.0):
        self.optimize(opt, params, [lambda: loss], clip=clip)


def make_adamw(params, lr: float = 3e-4, weight_decay: float = 0.01, fused: bool = True):
    """AdamW with a fused (single-kernel) update when the platform supports it.

    Fused AdamW does the whole update in one kernel: it removes ~2*#params extra
    elementwise passes (the ``foreach`` path materialises the update as several temp
    tensors).  On GPU it is the standard 2x-optimizer speedup; on CPU torch >= 2.3 has a
    fused implementation too.  Falls back transparently.
    """
    if fused:
        try:
            return torch.optim.AdamW(list(params), lr=lr, weight_decay=weight_decay, fused=True)
        except Exception as e:  # noqa: BLE001
            print("[opt] fused AdamW unavailable (%s) -> foreach" % str(e)[:70], flush=True)
    return torch.optim.AdamW(list(params), lr=lr, weight_decay=weight_decay)


# --------------------------------------------------------------------------------------
# torch.compile
# --------------------------------------------------------------------------------------


def maybe_compile(module: nn.Module, enabled: bool = False, sample_args=None,
                  sample_kwargs=None, mode: str | None = None, fullgraph: bool = False):
    """torch.compile with a *real* availability check.

    ``torch.compile`` returns a wrapper immediately and only triggers Inductor on the
    first call -- so we run one step here to surface a missing toolchain now (Windows
    without MSVC) instead of crashing 500 steps into a run.
    """
    if not enabled:
        return module
    # Keep the inductor cache inside the repo/tmp so repeated runs are cheap.
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(
        os.environ.get("TMPDIR", os.environ.get("TEMP", "/tmp")), "torch_inductor_cache"))
    try:
        cm = torch.compile(module, mode=mode, fullgraph=fullgraph) if mode else torch.compile(module)
        if sample_args is not None:
            cm(*sample_args, **(sample_kwargs or {}))
        return cm
    except Exception as e:  # noqa: BLE001
        print("[opt] torch.compile failed (%s) -> eager. On Windows install MSVC Build "
              "Tools and add cl.exe to PATH; on Linux this normally works." % str(e)[:160],
              flush=True)
        return module


# --------------------------------------------------------------------------------------
# causal mask cache  (SDPA ``is_causal=True`` removes the need for a mask entirely)
# --------------------------------------------------------------------------------------


class CausalMaskCache:
    """Memoise the ``triu(-inf)`` additive mask by (T, device, dtype).

    The original loops rebuild ``torch.triu(torch.full((T,T), -inf))`` *every step*; at
    T=342 that is 117k floats and at T=1025 (MDLM codes) ~1M floats of alloc + fill +
    H2D-free host->device copy per step.  Caching turns it into a dict lookup.

    Better still, when the attention path is under our control we use
    ``F.scaled_dot_product_attention(..., is_causal=True)`` and pass *no* mask at all.
    """

    def __init__(self):
        self._m: dict = {}

    def get(self, T: int, device, dtype=torch.float32):
        key = (int(T), str(device), dtype)
        m = self._m.get(key)
        if m is None:
            m = torch.triu(torch.full((T, T), float("-inf"), device=device, dtype=dtype),
                           diagonal=1)
            self._m[key] = m
        return m


# --------------------------------------------------------------------------------------
# channels_last helpers
# --------------------------------------------------------------------------------------


def to_channels_last(m: nn.Module) -> nn.Module:
    """NHWC conv layout -- oneDNN (CPU) and cuDNN (GPU) both prefer it for conv-heavy
    nets.  The VQ encoder/decoder is 100% conv, so this is a free 10-30% there."""
    return m.to(memory_format=torch.channels_last)


def cl(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous(memory_format=torch.channels_last) if x.dim() == 4 else x


# --------------------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------------------


def sync(device: str):
    if is_cuda(device):
        torch.cuda.synchronize()


def timed(fn, iters: int = 20, warmup: int = 5, device: str = "cpu"):
    """Median wall-time per call (seconds).  Median, not mean: CPU/JIT noise is spiky."""
    for _ in range(warmup):
        fn()
    sync(device)
    ts = []
    for _ in range(iters):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    n = len(ts)
    return ts[n // 2] if n % 2 else 0.5 * (ts[n // 2 - 1] + ts[n // 2])


def human(n: float) -> str:
    for u in ("", "K", "M", "G"):
        if abs(n) < 1000:
            return "%.2f%s" % (n, u)
        n /= 1000.0
    return "%.2fT" % n
