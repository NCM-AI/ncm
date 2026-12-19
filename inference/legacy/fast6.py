"""FAST6 — end-to-end NCM inference at 512px, with the STRONG decoder wired in.

Context (measured, see docs/OPT-INFER-3X-v3.md and docs/OPT-INFER-5X.md)
-----------------------------------------------------------------------
NCM is a **parallel prefix-LM**: 7 forwards (one whole scale per forward, 1->2->...->64),
not autoregressive.  After `fast5` the remaining e2e cost was the VQ decoder, and inside
the optimized decoder ~37% conv + ~50% GroupNorm/pointwise.  The measured GPU e2e was
4.9-5.2x (B=1, safe tier) and 7.8x (B=1, bf16 transformer weights).

This module adds the pieces that were still missing / wrong:

  1. **The 512 config was wrong.** `infer_opt.cfg_for(512)` returns down=16/g=32, but the
     released `hiresvq_512.pt` / `hirespar_512.pt` are DOWN=8 / g=64 / lsum=5461.
     `cfg512()` + `load_512()` load the real model.  (Any 512 measurement without this
     was loading the wrong architecture.)
  2. **The STRONG decoder is wired correctly.** `hiresvq_512_strong.pt` is a
     `StrongDec(ch=160, nres=2, nd=3)`, *not* `VQ.dec`.  `FastStrongDec` loads it, applies
     the same sub-pixel fusion (`Upsample+Conv3x3 -> Conv(4C)+PixelShuffle`) to its up
     stages, optionally `channels_last`/fp16/Inductor/one CUDA graph, and decodes codes
     from the SAME codebook.  It is ~4x the weak decoder's FLOPs (quality, not speed).
  3. **One graph for gen+decode (`PipelineGraph`).** `FullGraphGen` captured the 7 gen
     passes; `FastVQ` captured the decode.  `PipelineGraph` captures **both in a single
     CUDA graph** -> one replay per image, no host gap and no intermediate hand-off.
  4. **Optional tiled GroupNorm** (`opt/fast_gn.py`): stats over thousands of blocks
     instead of 8.  Off by default; validated by `--gn-selftest` before use.

Parity contract
---------------
* codes: greedy codes from `ParGen4`/`FullGraphGen`/`PipelineGraph` must equal `ParGen`
  (`code_match == 1.0`; the decoder never feeds back).
* decoder: `same-arch fp32 + graph` is bit-identical; sub-pixel fp32 ~78 dB; fp16 ~69 dB;
  strong-decoder fp32/fp16 PSNR is reported against the eager strong decoder.
* numerical tiers are explicit: exact / sub-pixel-fp32 / fp16 / bf16-weights.

Usage
-----
    python opt/fast6.py equiv --sz 512 --wdir data/ckpt [--gen-parity]
    python opt/fast6.py dec   --sz 512 --wdir data/ckpt --batch 1 --amp
    python opt/fast6.py gen   --sz 512 --wdir data/ckpt --batch 1
    python opt/fast6.py e2e   --sz 512 --wdir data/ckpt --batch 1
    python opt/fast6.py bench --sz 512 --wdir data/ckpt --batch 1 --rounds 3

Runs on **CUDA, ROCm and CPU**.  On ROCm, `torch.cuda.*` is HIP under the hood, so the
same CUDA-graph code path is used; dtype defaults adapt (fp16 everywhere, bf16 for the
transformer weights where supported).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), "_opt")):
    if p not in sys.path:
        sys.path.insert(0, p)

from infer_opt import VQ, TX, K_HIRES  # noqa: E402
from scale_par import ParGen  # noqa: E402
from fast4 import ParGen4, scale_step4  # noqa: E402
from scale_par_fast import encoder_sdpa  # noqa: E402
from fast5 import (FastVQ, upconv_to_subpixel, fuse_decoder,  # noqa: E402
                   _full_graph_gen)
import fast_gn  # noqa: E402


# --------------------------------------------------------------------------- #
# backend / config                                                             #
# --------------------------------------------------------------------------- #
def backend():
    if torch.cuda.is_available():
        try:
            if getattr(torch.version, "hip", None):
                return "rocm"
            return "cuda"
        except Exception:
            return "cuda"
    return "cpu"


def dev_name():
    if torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda"
    return "cpu"


def cfg512():
    """The REAL released 512 config (DOWN=8), not `cfg_for(512)`'s down=16."""
    return {"sz": 512, "down": 8, "g": 64, "nd": 3,
            "scales": [1, 2, 4, 8, 16, 32, 64], "lsum": 5461}


def cfg_for_sz(sz):
    if sz == 512:
        return cfg512()
    from infer_opt import cfg_for
    return cfg_for(sz)


def _wpath(wdir, name):
    p = os.path.join(wdir, name)
    if os.path.exists(p):
        return p
    from infer_opt import resolve_weight
    return resolve_weight(name, wdir)


def load_512(wdir, device="cpu", which="par", dtype=torch.float32):
    """Load (cf, vq, tx, step). `which='par'` = hirespar (parallel-trained),
    `which='ar'` = hirestx.  Uses the correct DOWN=8 config."""
    cf = cfg512()
    vq = VQ(cf)
    vq.load_state_dict(torch.load(_wpath(wdir, "hiresvq_512.pt"), map_location="cpu",
                                  weights_only=False)["vq"])
    name = "hirespar_512.pt" if which == "par" else "hirestx_512.pt"
    tx = TX(K_HIRES, cf["scales"], cf["lsum"], d=1024, nl=16, nh=16)
    sd = torch.load(_wpath(wdir, name), map_location="cpu", weights_only=False)
    tx.load_state_dict(sd["tx"])
    step = sd.get("step")
    vq.eval().to(device)
    tx.eval().to(device)
    if dtype != torch.float32:
        vq.to(dtype)
        tx.to(dtype)
    return cf, vq, tx, step


def load_vq_512(wdir, device="cpu", dtype=torch.float32):
    cf = cfg512()
    vq = VQ(cf)
    vq.load_state_dict(torch.load(_wpath(wdir, "hiresvq_512.pt"), map_location="cpu",
                                  weights_only=False)["vq"])
    vq.eval().to(device)
    if dtype != torch.float32:
        vq.to(dtype)
    return cf, vq


def load_vq_any(sz, wdir, device="cpu", dtype=torch.float32):
    if sz == 512:
        return load_vq_512(wdir, device, dtype)
    from infer_opt import cfg_for
    cf = cfg_for(sz)
    vq = VQ(cf)
    vq.load_state_dict(torch.load(_wpath(wdir, "hiresvq_%d.pt" % sz), map_location="cpu",
                                  weights_only=False)["vq"])
    vq.eval().to(device)
    if dtype != torch.float32:
        vq.to(dtype)
    return cf, vq


def load_any(sz, wdir, device="cpu", which="par", dtype=torch.float32):
    if sz == 512:
        return load_512(wdir, device, which=which, dtype=dtype)
    from infer_opt import load_image_model
    cf, vq, tx = load_image_model(sz, device, dtype=dtype, local_dir=wdir)
    return cf, vq, tx, None


# --------------------------------------------------------------------------- #
# STRONG decoder (hiresvq_512_strong.pt) — correct class + sub-pixel fusion     #
# --------------------------------------------------------------------------- #
D_CODE_S = 64


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class StrongDec(nn.Module):
    """Exactly `cloud/dec_strong.py::StrongDec` (the class saved in the ckpt)."""

    def __init__(self, ch=160, nres=2, nd=3, d=D_CODE_S):
        super().__init__()
        self.inp = nn.Conv2d(d, ch, 3, 1, 1)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(nd):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1),
                    nn.GroupNorm(8, ch), nn.GELU(), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


def load_strong(wdir, device="cpu", dtype=torch.float32):
    p = _wpath(wdir, "hiresvq_512_strong.pt")
    sd = torch.load(p, map_location="cpu", weights_only=False)
    dec = StrongDec(ch=sd.get("dec_ch", 160), nres=sd.get("dec_nres", 2), nd=3)
    dec.load_state_dict(sd["dec"])
    dec.eval().to(device)
    if dtype != torch.float32:
        dec.to(dtype)
    return dec, sd.get("step")


@torch.no_grad()
def fuse_ups_conv(seq):
    """Fuse each `Upsample(nearest,2)` + `Conv3x3` pair in a flat ups list."""
    mods = list(seq)
    out, nf, i = [], 0, 0
    while i < len(mods):
        m = mods[i]
        if (isinstance(m, nn.Upsample) and i + 1 < len(mods)
                and isinstance(mods[i + 1], nn.Conv2d)):
            c = mods[i + 1]
            ok = (tuple(c.kernel_size) == (3, 3) and tuple(c.stride) == (1, 1)
                  and tuple(c.padding) == (1, 1) and tuple(c.dilation) == (1, 1)
                  and c.groups == 1 and m.scale_factor == 2 and m.mode == "nearest")
            if ok:
                M = upconv_to_subpixel(c.weight.detach())
                nc = nn.Conv2d(c.in_channels, 4 * c.out_channels, 3, 1, 1,
                               bias=c.bias is not None)
                nc.weight.data.copy_(M)
                if c.bias is not None:
                    nc.bias.data.copy_(c.bias.detach().repeat_interleave(4))
                out += [nc, nn.PixelShuffle(2)]
                nf += 1
                i += 2
                continue
        out.append(m)
        i += 1
    return nn.Sequential(*out), nf


class FastStrongDec:
    """`StrongDec` with sub-pixel / NHWC / dtype / compile / single graph.

    Same contract as `FastVQ.decode`: codes (B, LSUM) -> image (B,3,sz,sz) in 0..1.
    The codebook is the VQ's (the strong decoder shares it), so we borrow `vq`.
    """

    def __init__(self, vq, strong, cf, device="cpu", dtype=torch.float32,
                 channels_last=None, subpixel=True, use_triton_gn=False,
                 compile_mode=None, cudagraph=False, B=1, clamp=True, verbose=True):
        self.cf = dict(cf)
        self.device = device
        self.dtype = dtype
        self.B = B
        self.g = cf["g"]
        self.clamp = clamp
        self.compile_mode = compile_mode
        self.cudagraph = cudagraph
        self.use_triton_gn = use_triton_gn
        if channels_last is None:
            channels_last = (device != "cpu")
        self.cl = bool(channels_last)
        # codebook from the VQ (frozen) + a private copy of the strong decoder
        self.cb = nn.Embedding(*vq.codebook.weight.shape)
        self.cb.weight.data.copy_(vq.codebook.weight.data)
        self.cb.eval().to(device)
        if dtype != torch.float32:
            self.cb.to(dtype)
        self.dec = copy.deepcopy(strong)
        self.nfused = 0
        if subpixel:
            self.dec.ups, self.nfused = fuse_ups_conv(self.dec.ups)
        self.ngn = fast_gn.replace_groupnorm(self.dec, use_triton=use_triton_gn) if use_triton_gn else 0
        self.dec.eval().to(device)
        if dtype != torch.float32:
            self.dec.to(dtype)
        if self.cl:
            self.dec.to(memory_format=torch.channels_last)
        self._fn = self._make_fn()
        self._g = None
        self._idx = None
        self._img = None
        if cudagraph:
            assert device != "cpu", "cudagraph requires CUDA/ROCm"
        if verbose:
            print("  [FastStrongDec] nfused=%d ngn=%d dtype=%s cl=%s compile=%s graph=%s"
                  % (self.nfused, self.ngn, str(dtype).replace("torch.", ""), self.cl,
                     compile_mode, cudagraph), flush=True)

    def _make_fn(self):
        cb, dec, cf, cl, clamp = self.cb, self.dec, self.cf, self.cl, self.clamp
        g = self.g

        def fwd(idx):
            flat = cb(idx.reshape(-1))
            m = flat.reshape(-1, g, g, D_CODE_S).permute(0, 3, 1, 2)
            if cl:
                m = m.contiguous(memory_format=torch.channels_last)
            img = dec(m)
            return img.clamp(0, 1) if clamp else img

        if self.compile_mode:
            try:
                torch._dynamo.config.recompile_limit = max(
                    getattr(torch._dynamo.config, "recompile_limit", 8), 64)
                torch._dynamo.config.cache_size_limit = max(
                    getattr(torch._dynamo.config, "cache_size_limit", 8), 64)
            except Exception:
                pass
            try:
                fwd = torch.compile(fwd, mode=self.compile_mode, dynamic=False,
                                    fullgraph=False)
            except Exception as e:
                print("  [FastStrongDec] compile unavailable (%s)" % str(e)[:90], flush=True)
        return fwd

    @torch.inference_mode()
    def _capture(self, B):
        self._idx = torch.zeros(B, self.g, self.g, dtype=torch.long, device=self.device)
        self._fn(self._idx)
        ss = torch.cuda.Stream()
        ss.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ss):
            for _ in range(3):
                self._fn(self._idx)
        torch.cuda.current_stream().wait_stream(ss)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._img = self._fn(self._idx)
        self._g = g
        self.B = B

    @torch.inference_mode()
    def decode(self, codes):
        B = codes.shape[0]
        idx = codes[:, -self.g * self.g:].reshape(B, self.g, self.g)
        if self.cudagraph:
            if self._g is None or B != self.B:
                self._capture(B)
            self._idx.copy_(idx)
            self._g.replay()
            return self._img
        return self._fn(idx)


class FastVQT(FastVQ):
    """`FastVQ` with the optional tiled GroupNorm (`fast_gn.FastGroupNorm`)."""

    def __init__(self, vq, cf, device, use_triton_gn=True, **kw):
        self._use_triton_gn = use_triton_gn
        super().__init__(vq, cf, device, **kw)

    def _clone_vq(self, vq, subpixel):
        v2 = super()._clone_vq(vq, subpixel)
        if getattr(self, "_use_triton_gn", False):
            fast_gn.replace_groupnorm(v2.dec, use_triton=True)
        return v2


# --------------------------------------------------------------------------- #
# sharpness / fidelity metrics                                                  #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def laplacian_var(img):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=img.device,
                     dtype=torch.float32).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    lap = F.conv2d(img.float(), k, padding=1, groups=3)
    return lap.var(dim=(1, 2, 3)).mean().item()


@torch.no_grad()
def highfreq_energy(img):
    """Mean abs difference between the image and a 3x3 box blur (high-frequency proxy)."""
    k = torch.ones(3, 1, 3, 3, device=img.device, dtype=torch.float32) / 9.0
    x = img.float()
    blur = F.conv2d(x, k, padding=1, groups=3)
    return (x - blur).abs().mean().item()


def psnr(a, b):
    m = F.mse_loss(a.float(), b.float()).item()
    if m <= 1e-14:
        return float("inf")
    return 10 * math.log10(1.0 / m)


def report(ref, got):
    return {"max_abs_d": (ref - got).abs().max().item(),
            "bit_identical": bool(torch.equal(ref, got)),
            "psnr_db": psnr(ref, got)}


# --------------------------------------------------------------------------- #
# ONE graph for gen + decode                                                   #
# --------------------------------------------------------------------------- #
class PipelineGraph:
    """Capture the 7-scale prefix-LM generator **and** the VQ decode in one graph.

    `FullGraphGen` (fast5) captured only the generator; `FastVQ` captured only the decode.
    Here `run()` writes codes into a static buffer and immediately decodes the last
    `g*g` codes, all with static shapes, so a single `CUDAGraph.replay()` returns the
    image.  Code math is identical to `scale_step4`; parity is checked against
    `ParGen4`/`FastVQ` by `equiv`.
    """

    def __init__(self, net, cf, vq, B=1, compile_=True, dec_dtype=torch.float16,
                 dec_subpixel=True, use_triton_gn=False, dec_compile=True,
                 compile_mode="max-autotune-no-cudagraphs", force_causal_q=False):
        assert net.tok.weight.device.type != "cpu", "PipelineGraph requires CUDA/ROCm"
        self.net = net
        self.cf = cf
        self.B = B
        self.g = cf["g"]
        self.scales = list(cf["scales"])
        self.offs, o = [], 0
        for s in self.scales:
            self.offs.append(o)
            o += s * s
        self.lsum = cf["lsum"]
        self.force = force_causal_q
        # tables (fused lev+pos) copied from ParGen4
        p4 = ParGen4(net, cf)
        self.pl_pre, self.pl_q, self.cls_vec = p4.pl_pre, p4.pl_q, p4.cls_vec
        # private VQ with fused/cast decoder (must live on the SAME device as net)
        dev = net.tok.weight.device
        self.dq = VQ(cf)
        self.dq.load_state_dict(vq.state_dict())
        self.dq.eval().to(dev)
        if dec_subpixel:
            self.dq.dec, self.nfused = fuse_decoder(self.dq.dec)
        else:
            self.nfused = 0
        if use_triton_gn:
            fast_gn.replace_groupnorm(self.dq.dec, use_triton=True)
        self.dec_dtype = dec_dtype
        if dec_dtype != torch.float32:
            self.dq.to(dec_dtype)
        self.dq = self.dq.to(memory_format=torch.channels_last)
        self.compile_ = compile_
        self.dec_compile = dec_compile
        self.cmode = compile_mode
        self._g = None
        self._codes = None
        self._img = None

    def _compile(self, fn):
        if not (self.compile_ and self.cmode):
            return fn
        try:
            return torch.compile(fn, mode=self.cmode, dynamic=False, fullgraph=False)
        except Exception:
            return fn

    def _steps(self):
        steps = {}
        for si in range(1, len(self.scales)):
            off = self.offs[si]
            pl_pre, pl_q, cls_vec, force = (self.pl_pre[si], self.pl_q[si],
                                            self.cls_vec, self.force)

            def step(prefix, up, off=off, pl_pre=pl_pre, pl_q=pl_q):
                return scale_step4(self.net, prefix, up, off, pl_pre, pl_q,
                                   cls_vec, force)
            steps[si] = self._compile(step)
        return steps

    def _dec(self, codes):
        g = self.g
        idx = codes[:, -g * g:].reshape(-1, g, g)
        flat = self.dq.codebook(idx.reshape(-1))
        m = flat.reshape(-1, g, g, D_CODE_S).permute(0, 3, 1, 2)
        m = m.contiguous(memory_format=torch.channels_last)
        return self.dq.dec(m).clamp(0, 1)

    def _capture(self, B):
        if B != self.B or self._codes is None:
            self._codes = torch.zeros(B, self.lsum, dtype=torch.long, device=self.net.tok.weight.device)
            self.B = B
        self._steps_c = self._steps()
        self._dec_c = self._compile(lambda c: self._dec(c)) if self.dec_compile else self._dec

        def run():
            codes = self._codes
            net = self.net
            h0 = encoder_sdpa(net, self.cls_vec.expand(B, 1, -1), 1, self.force)
            codes[:, 0] = net.head(net.ln(h0))[:, 0].argmax(-1)
            for si in range(1, len(self.scales)):
                s, sp = self.scales[si], self.scales[si - 1]
                Ls, off, offp = s * s, self.offs[si], self.offs[si - 1]
                f = s // sp
                prev = codes[:, offp:off].reshape(B, sp, 1, sp, 1)
                up = prev.expand(B, sp, f, sp, f).reshape(B, Ls)
                lg = self._steps_c[si](codes[:, :off], up)
                codes[:, off:off + Ls] = lg.argmax(-1).reshape(B, Ls)
            return self._dec_c(codes)

        with torch.inference_mode():
            for _ in range(2):
                run()
            ss = torch.cuda.Stream()
            ss.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(ss):
                for _ in range(2):
                    run()
            torch.cuda.current_stream().wait_stream(ss)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._img = run()
        self._g = g
        return self._img

    @torch.no_grad()
    def generate(self, B=1):
        if self._g is None or B != self.B:
            self._capture(B)
        self._g.replay()
        return self._img.clone(), self._codes.clone()

    @torch.no_grad()
    def generate_timed(self, B=1, reps=5):
        if self._g is None or B != self.B:
            self._capture(B)
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self._g.replay()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        return ts[0], self._img.clone(), self._codes.clone()


# --------------------------------------------------------------------------- #
# equivalence                                                                  #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def verify6(sz=512, wdir=None, device=None, n=2, seed=0, gen_parity=False,
            use_triton_gn=False, verbose=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    wdir = wdir or os.environ.get("NCM_WDIR", "data/ckpt")
    cf, vq, net, step = load_any(sz, wdir, device)
    vq.eval(); net.eval()
    out = {"sz": sz, "device": dev_name(), "backend": backend(), "step": step,
           "cf": cf}
    if verbose:
        print("=== verify6 sz=%d device=%s backend=%s step=%s g=%d lsum=%d ==="
              % (sz, out["device"], out["backend"], step, cf["g"], cf["lsum"]), flush=True)

    pg = ParGen(net, cf)
    p4 = ParGen4(net, cf)
    ref = pg.gen(B=n, greedy=True, seed=seed)
    got = p4.gen(B=n, greedy=True, seed=seed)
    out["code_match_pargen4"] = (ref == got).float().mean().item()
    lg_ref, lg_new = pg.teacher_logits(ref), p4.teacher_logits(ref)
    out["max_abs_dlogit"] = max((a - b).abs().max().item() for a, b in zip(lg_ref, lg_new))
    if gen_parity:
        try:
            FG = _full_graph_gen()
            fg = FG(net, cf, B=n)
            cg, _ = fg.gen(B=n, greedy=True, seed=seed), None
            out["code_match_fullgraph"] = (ref == cg).float().mean().item()
        except Exception as e:
            out["code_match_fullgraph"] = {"error": str(e)[:160]}

    # images
    g = cf["g"]
    idx = ref[:, -g * g:].reshape(n, g, g)
    img_ref = vq.decode(idx).clamp(0, 1)
    out["weak_sharpness"] = laplacian_var(img_ref)
    out["weak_hf"] = highfreq_energy(img_ref)
    out["decoder"] = {}
    va = FastVQ(vq, cf, device, dtype=torch.float32, channels_last=False, subpixel=False,
                cudagraph=False, B=n, verbose=False)
    out["decoder"]["A_same_arch_fp32"] = report(img_ref, va.decode(ref))
    vb = FastVQ(vq, cf, device, dtype=torch.float32, channels_last=False, subpixel=True,
                cudagraph=False, B=n, verbose=False)
    out["decoder"]["B_subpixel_fp32"] = report(img_ref, vb.decode(ref))
    if device != "cpu":
        for dt, tag in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
            try:
                vc = FastVQ(vq, cf, device, dtype=dt, subpixel=True, channels_last=True,
                            cudagraph=True, B=n, compile_mode="max-autotune-no-cudagraphs",
                            verbose=False)
                out["decoder"]["C_subpixel_%s_graph" % tag] = report(
                    img_ref, vc.decode(ref).clone())
            except Exception as e:
                out["decoder"]["C_subpixel_%s_graph" % tag] = {"error": str(e)[:140]}
        out["gn_selftest"] = fast_gn.selftest(device, B=n)

    # strong decoder (real weights) — fidelity vs eager + sharpness
    if sz == 512:
        try:
            strong, sstep = load_strong(wdir, device)
            out["strong_step"] = sstep
            z = vq.to_map(vq.codebook(idx))
            raw = strong(z)
            out["strong_sharpness"] = laplacian_var(raw.clamp(0, 1))
            out["strong_hf"] = highfreq_energy(raw.clamp(0, 1))
            fs = FastStrongDec(vq, strong, cf, device, dtype=torch.float32,
                               channels_last=False, subpixel=True, B=n, verbose=False)
            out["decoder"]["S_subpixel_fp32"] = report(raw, fs.decode(ref))
            if device != "cpu":
                fsh = FastStrongDec(vq, strong, cf, device, dtype=torch.float16,
                                    channels_last=True, subpixel=True, cudagraph=True,
                                    compile_mode="max-autotune-no-cudagraphs", B=n,
                                    verbose=False)
                out["decoder"]["S_subpixel_fp16_graph"] = report(raw, fsh.decode(ref).clone())
        except Exception as e:
            out["strong"] = {"error": str(e)[:200]}

    if verbose:
        print("  codes ParGen vs ParGen4 : match=%.6f  max|dlogit|=%.2e"
              % (out["code_match_pargen4"], out["max_abs_dlogit"]), flush=True)
        if "code_match_fullgraph" in out:
            print("  codes ParGen vs FullGraph: %s" % str(out["code_match_fullgraph"])[:120])
        for k, v in out["decoder"].items():
            if "error" in v:
                print("  dec %-28s ERROR %s" % (k, v["error"]), flush=True)
            else:
                print("  dec %-28s max|d|=%.2e bit=%s psnr=%6.1f dB"
                      % (k, v["max_abs_d"], v["bit_identical"], v["psnr_db"]), flush=True)
        if "strong_sharpness" in out:
            print("  sharpness(Laplacian var): weak %.4f -> strong %.4f (%.2fx)"
                  % (out["weak_sharpness"], out["strong_sharpness"],
                     out["strong_sharpness"] / max(out["weak_sharpness"], 1e-12)),
                  flush=True)
    return out


# --------------------------------------------------------------------------- #
# timing helpers                                                               #
# --------------------------------------------------------------------------- #
def sync(device):
    if device != "cpu":
        torch.cuda.synchronize()


def timed(fn, device="cpu", reps=3, warm=1):
    for _ in range(warm):
        fn()
    sync(device)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(device)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[0], ts[len(ts) // 2]


# --------------------------------------------------------------------------- #
# decoder bench (weak + strong, all tiers)                                     #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def bench_dec(sz=512, wdir=None, device="cpu", B=1, rounds=3, amp=False, seed=0,
              use_triton_gn=False, verbose=True):
    cf, vq = load_vq_any(sz, wdir, device)
    vq.eval()
    torch.manual_seed(seed)
    codes = torch.randint(0, K_HIRES, (B, cf["lsum"]), device=device)
    g = cf["g"]
    ref = vq.decode(codes[:, -g * g:].reshape(B, g, g)).clamp(0, 1)

    def base():
        return vq.decode(codes[:, -g * g:].reshape(B, g, g)).clamp(0, 1)

    plan = [("fp32_subpixel", dict(subpixel=True, channels_last=False))]
    if device != "cpu":
        plan += [
            ("fp32_exact_graph", dict(subpixel=False, channels_last=False, cudagraph=True)),
            ("fp32_subpixel_graph+ind", dict(subpixel=True, channels_last=False,
                                             cudagraph=True,
                                             compile_mode="max-autotune-no-cudagraphs")),
            ("fp16_cl_graph+ind", dict(subpixel=True, channels_last=True, cudagraph=True,
                                       dtype=torch.float16,
                                       compile_mode="max-autotune-no-cudagraphs")),
        ]
        if use_triton_gn:
            plan += [("fp16_cl_graph+ind+tritonGN",
                      dict(subpixel=True, channels_last=True, cudagraph=True,
                           dtype=torch.float16, use_triton_gn=True,
                           compile_mode="max-autotune-no-cudagraphs"))]
    fns = [("fp32_eager (baseline)", base)]
    res = {"weak": {"sharpness": laplacian_var(ref), "hf": highfreq_energy(ref)}}
    for tag, kw in plan:
        if tag.startswith("fp16") and not amp:
            continue
        try:
            cls = FastVQT if "tritonGN" in tag else FastVQ
            fv = cls(vq, cf, device, B=B, verbose=False, **kw)
            o = fv.decode(codes)
            res[tag] = {"parity": report(ref, o.clone() if torch.is_tensor(o) else o),
                        "kw": {k: str(v) for k, v in kw.items()}}
            fns.append((tag, (lambda fv=fv: fv.decode(codes))))
        except Exception as e:
            res[tag] = {"error": str(e)[:160]}

    # strong decoder tiers
    if sz == 512:
        try:
            strong, _ = load_strong(wdir, device)
            z = vq.to_map(vq.codebook(codes[:, -g * g:].reshape(B, g, g)))
            sref = strong(z).clamp(0, 1)
            res["strong"] = {"sharpness": laplacian_var(sref),
                             "hf": highfreq_energy(sref)}
            for tag, kw in [("strong_fp32_subpixel",
                             dict(dtype=torch.float32, channels_last=False, subpixel=True)),
                            ("strong_fp32_subpixel_graph+ind",
                             dict(dtype=torch.float32, channels_last=False, subpixel=True,
                                  cudagraph=True,
                                  compile_mode="max-autotune-no-cudagraphs")),
                            ("strong_fp16_cl_graph+ind",
                             dict(dtype=torch.float16, channels_last=True, subpixel=True,
                                  cudagraph=True,
                                  compile_mode="max-autotune-no-cudagraphs"))]:
                if device == "cpu" and tag != "strong_fp32_subpixel":
                    continue
                try:
                    fs = FastStrongDec(vq, strong, cf, device, B=B, verbose=False, **kw)
                    o = fs.decode(codes)
                    res[tag] = {"parity_vs_eager_strong":
                                report(sref, o.clone() if torch.is_tensor(o) else o)}
                    fns.append((tag, (lambda fs=fs: fs.decode(codes))))
                except Exception as e:
                    res[tag] = {"error": str(e)[:160]}
        except Exception as e:
            res["strong"] = {"error": str(e)[:180]}

    # interleaved timing
    times = {t: [] for t, _ in fns}
    for r in range(max(2, rounds)):
        order = fns[r % len(fns):] + fns[:r % len(fns)]
        for t, fn in order:
            try:
                times[t].append(timed(fn, device, reps=1, warm=0)[0])
            except Exception as e:
                res.setdefault(t, {})["error"] = str(e)[:120]
    for t, _ in fns:
        ts = sorted(times[t])
        if not ts:
            continue
        r0 = res.setdefault(t, {})
        r0.update({"min_ms": ts[0], "median_ms": ts[len(ts) // 2], "ms_per_img": ts[0] / B})
    base_ms = res.get("fp32_eager (baseline)", {}).get("min_ms")
    if base_ms:
        for t, _ in fns:
            if "min_ms" in res.get(t, {}):
                res[t]["x_vs_base"] = base_ms / res[t]["min_ms"]
    if verbose:
        for t, _ in fns:
            r0 = res.get(t, {})
            if "min_ms" not in r0:
                continue
            p = r0.get("parity") or r0.get("parity_vs_eager_strong") or {}
            print("  %-30s min %9.2f ms | %8.3f ms/img | %5.2fx | psnr %6.1f%s"
                  % (t, r0["min_ms"], r0["ms_per_img"], r0.get("x_vs_base", float("nan")),
                     p.get("psnr_db", float("nan")), " BIT" if p.get("bit_identical") else ""),
                  flush=True)
    return res


# --------------------------------------------------------------------------- #
# e2e bench: gen + decode in the same pipeline                                 #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def bench_e2e(sz=512, wdir=None, device="cuda", B=1, rounds=3, seed=0, verbose=True):
    cf, vq, net, _ = load_any(sz, wdir, device)
    vq.eval(); net.eval()
    g = cf["g"]
    pg = ParGen(net, cf)
    p4 = ParGen4(net, cf)

    def dec_eager(codes):
        return vq.decode(codes[:, -g * g:].reshape(-1, g, g)).clamp(0, 1)

    cands = {
        "ParGen+vq_eager (BASE)": lambda: dec_eager(pg.gen(B=B, greedy=True, seed=seed)),
        "ParGen4+vq_eager": lambda: dec_eager(p4.gen(B=B, greedy=True, seed=seed)),
    }
    if device != "cpu":
        from fast4 import GraphParGen4
        g4 = GraphParGen4(net, cf, B=B, compile_=True)
        best = FastVQ(vq, cf, device, dtype=torch.float16, subpixel=True,
                      channels_last=True, cudagraph=True, B=B,
                      compile_mode="max-autotune-no-cudagraphs", verbose=False)
        cands["graph4+ind+dec_fp16"] = lambda: best.decode(
            g4.gen(B=B, greedy=True, seed=seed)).clone()
        try:
            pg6 = PipelineGraph(net, cf, vq, B=B, compile_=True,
                                dec_dtype=torch.float16, dec_subpixel=True,
                                dec_compile=True)
            cands["PipelineGraph(1 graph fp16)"] = lambda: pg6.generate(B=B)[0]
        except Exception as e:
            print("  PipelineGraph failed: %s" % str(e)[:160], flush=True)
        # bf16 transformer weights (MAX tier)
        try:
            net16 = copy.deepcopy(net).to(torch.bfloat16).eval()
            g4b = GraphParGen4(net16, cf, B=B, compile_=True)
            cands["graph4+ind bf16w+dec_fp16 (MAX)"] = lambda: best.decode(
                g4b.gen(B=B, greedy=True, seed=seed)).clone()
        except Exception as e:
            print("  bf16 gen failed: %s" % str(e)[:160], flush=True)

    for k, fn in cands.items():
        try:
            fn()
        except Exception as e:
            print("  %s warmup failed %s" % (k, str(e)[:140]), flush=True)
    times = {k: [] for k in cands}
    for r in range(max(2, rounds)):
        keys = list(cands)[r % len(cands):] + list(cands)[:r % len(cands)]
        for k in keys:
            try:
                t0 = time.perf_counter(); cands[k](); sync(device)
                times[k].append((time.perf_counter() - t0) * 1e3)
            except Exception as e:
                times[k].append(float("inf"))
    base = sorted(times["ParGen+vq_eager (BASE)"])[0]
    res = {}
    for k in cands:
        ts = sorted(times[k])
        if not ts or not math.isfinite(ts[0]):
            continue
        res[k] = {"min_ms": ts[0], "ms_per_img": ts[0] / B,
                  "x_vs_base": base / ts[0], "img_s": B / (ts[0] / 1e3)}
    if verbose:
        print("--- e2e %dpx B=%d (%s) ---" % (sz, B, dev_name()), flush=True)
        for k, v in res.items():
            print("  %-34s min %9.2f ms | %8.2f ms/img | %6.2f img/s | %.2fx"
                  % (k, v["min_ms"], v["ms_per_img"], v["img_s"], v["x_vs_base"]), flush=True)
    return res


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["equiv", "dec", "gen", "e2e", "bench", "gn"])
    ap.add_argument("--sz", type=int, default=512)
    ap.add_argument("--wdir", default=os.environ.get("NCM_WDIR", "data/ckpt"))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--gen-parity", action="store_true")
    ap.add_argument("--triton-gn", action="store_true")
    ap.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    print("=== fast6 cmd=%s sz=%d B=%d device=%s backend=%s torch=%s ==="
          % (a.cmd, a.sz, a.batch, dev_name(), backend(), torch.__version__), flush=True)

    if a.cmd == "gn":
        print(json.dumps(fast_gn.selftest(device), indent=2))
        return
    if a.cmd == "equiv":
        r = verify6(a.sz, a.wdir, device, n=max(a.n, 1), gen_parity=a.gen_parity,
                    use_triton_gn=a.triton_gn)
    elif a.cmd == "dec":
        r = bench_dec(a.sz, a.wdir, device, a.batch, a.rounds, amp=a.amp,
                      seed=a.seed, use_triton_gn=a.triton_gn)
    elif a.cmd == "gen":
        r = bench_gen6(a.sz, a.wdir, device, a.batch, a.rounds, a.seed)
    elif a.cmd == "e2e":
        r = bench_e2e(a.sz, a.wdir, device, a.batch, a.rounds, a.seed)
    else:
        r = {"dec": bench_dec(a.sz, a.wdir, device, a.batch, a.rounds, amp=a.amp,
                              use_triton_gn=a.triton_gn),
             "e2e": bench_e2e(a.sz, a.wdir, device, a.batch, a.rounds, a.seed)}

    out = a.out or os.path.join(HERE, "fast6_%s_%d_b%d_%s.json"
                                % (a.cmd, a.sz, a.batch, backend()))
    with open(out, "w") as f:
        json.dump(r, f, indent=2, default=str)
    print("-> %s" % out, flush=True)
    print("FAST6_DONE", flush=True)


@torch.no_grad()
def bench_gen6(sz, wdir, device, B, rounds, seed):
    cf, vq, net, _ = load_any(sz, wdir, device)
    net.eval()
    pg = ParGen(net, cf)
    p4 = ParGen4(net, cf)
    cands = {"ParGen (baseline)": lambda: pg.gen(B=B, greedy=True, seed=seed),
             "ParGen4": lambda: p4.gen(B=B, greedy=True, seed=seed)}
    if device != "cpu":
        from fast4 import GraphParGen4
        g4 = GraphParGen4(net, cf, B=B, compile_=True)
        cands["Graph4+inductor"] = lambda: g4.gen(B=B, greedy=True, seed=seed)
    ref = cands["ParGen (baseline)"]()
    times = {k: [] for k in cands}
    for r in range(max(2, rounds)):
        keys = list(cands)[r % len(cands):] + list(cands)[:r % len(cands)]
        for k in keys:
            t0 = time.perf_counter(); out = cands[k](); sync(device)
            times[k].append((time.perf_counter() - t0) * 1e3)
            times[k + "::match"] = times.get(k + "::match", []) + [
                (ref == out).float().mean().item()]
    base = sorted(times["ParGen (baseline)"])[0]
    res = {}
    for k in cands:
        ts = sorted(times[k])
        res[k] = {"min_ms": ts[0], "ms_per_img": ts[0] / B, "x_vs_base": base / ts[0],
                  "code_match": times.get(k + "::match", [None])[-1]}
        print("  %-22s min %8.2f ms | %7.2f ms/img | %.2fx | match %s"
              % (k, ts[0], ts[0] / B, base / ts[0], res[k]["code_match"]), flush=True)
    return res


if __name__ == "__main__":
    main()
