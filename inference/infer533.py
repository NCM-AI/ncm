"""INFER-533 — max inference optimization for the 533M text-conditioned NCM.

Scope: SAME architecture/weights/tokens/scales as production
(`TX` d=1280/nl=20/nh=16 + `TextCond` tc_nl=20, K=256, scales 1..64,
LSUM=5461, 16 CLIP tokens). Only kernels / precision / graphs / batching.

Built on the corrected `opt/fast_xattn.py` (SDPA cross-attn with CLIP K/V
computed ONCE and reused across the 7 passes, fused lev+pos tables,
query-only final LN+head — `head(ln(h))` exactly as training).

Adds over fast_xattn:
  1. **Static-KV CUDA graphs** (`Graph533`): per-scale graphs capture STATIC
     K/V buffers; a new prompt is a `copy_` + replay — NO recapture per prompt
     (existing `GraphXAttn` recaptures whenever the prompt changes).
  2. **Batched CFG** (`gen_cfg`): cond+null run as ONE 2B batch per scale
     (vs 2 sequential generations); logits combined before sampling.
  3. **Per-scale temperature / top-k** (coarse!=fine, as in `exp/sample_t2.py`)
     without CPU sync; optional dedicated `torch.Generator`.
  4. **SDPA backend selection** (`flash` / `mem_efficient` / `math`) via
     `torch.nn.attention.sdpa_kernel` — measurable per GPU generation.
  5. **Chunked multi-prompt batching** (`gen_prompts`): N prompts in parallel
     passes, bounded memory.
  6. **Fast perceptual decoder** (`Dec533`, the 512 `Dec` of `exp6_sample`):
     fp16/bf16 + channels_last + Upsample+Conv3x3 -> Conv4C+PixelShuffle
     fusion (exact rearrangement, from `opt/fast5.py`) + optional Inductor +
     optional CUDA graph + batched decode. Parity reported as PSNR vs fp32.
  7. `torch.inference_mode` everywhere; no `.item()` in the hot path.

PARITY CONTRACT (vs fp32 eager production math `FX.gen_ref`):
  fp32 tiers: greedy code_match == 1.0, max|dlogit| ~1e-5.
  half tiers: code_match reported (expect >=0.99), decoder PSNR reported.

Usage:
    python opt/infer533.py verify
    python opt/infer533.py gen --ckpt hirespar_512_xattn_aligned_400m.pt \
        --tokens clip_tokens.npy --temp 0.7 --cfg 2.0 --out codes.npy \
        [--dec-ckpt hiresvq_512_perc.pt --cb-ckpt hiresvq_512.pt --png out.png]
"""
from __future__ import annotations

import argparse
import copy
import functools
import os
import sys
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(HERE, "legacy", "opt_fast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fast_xattn as FX  # noqa: E402

SCALES, LSUM, K, NT, OFFS = FX.SCALES, FX.LSUM, FX.K, FX.NT, FX.OFFS


def default_dtype(device):
    return FX.default_dtype(device)


@contextmanager
def sdpa_backend(name):
    """Restrict SDPA to one backend: 'flash' | 'mem_efficient' | 'math' | None."""
    if not name or name == "auto":
        yield
        return
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        m = {"flash": SDPBackend.FLASH_ATTENTION,
             "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
             "math": SDPBackend.MATH}
        with sdpa_kernel(m[name]):
            yield
    except Exception:
        yield


def _pick_gen(logits, temp, greedy, topk, gen):
    """Sample codes from logits (...,K). No CPU sync. temp already applied by caller? No:
    this divides by temp (single division)."""
    if greedy:
        return logits.argmax(-1)
    lg = (logits / max(temp, 1e-5)).float()
    if topk and 0 < topk < lg.shape[-1]:
        v, idx = torch.topk(lg, topk, dim=-1)
        s = torch.multinomial(torch.softmax(v, -1), 1, generator=gen)
        return idx.gather(-1, s)
    return torch.multinomial(torch.softmax(lg, -1), 1, generator=gen).squeeze(-1)


class Sampler533(FX.FastXAttn):
    """FastXAttn + batched CFG + per-scale temps/topk + SDPA backend + chunking."""

    @torch.inference_mode()
    def gen(self, tok, temp=1.0, greedy=False, seed=None, temps=None, topk=0,
            sdpa=None, cfg_scale=None):
        if cfg_scale is not None:
            return self.gen_cfg(tok, temp=temp, greedy=greedy, seed=seed,
                                temps=temps, topk=topk, sdpa=sdpa, cfg_scale=cfg_scale)
        net = self.net
        g = None
        if seed is not None:
            g = torch.Generator(device=tok.device).manual_seed(seed)
        with sdpa_backend(sdpa):
            kvK, kvV = self._kv_lists(tok)
            B = tok.shape[0]
            h = FX.encode_xattn_fast(net, self.cls_vec.expand(B, 1, -1), 1, kvK, kvV,
                                     self.xparams, self.nh)
            lg = FX._head(net, h)[:, 0]
            t0 = temps[0] if temps else temp
            codes = [_pick_gen(lg, t0, greedy, topk, g).reshape(B, 1)]
            for si in range(1, len(self.scales)):
                s, sp = self.scales[si], self.scales[si - 1]
                Ls = s * s
                up = self._upsample(codes[si - 1], sp, s, s // sp)
                lg = self.scale_step(si, torch.cat(codes[:si], 1), up, kvK, kvV)
                t = temps[si] if temps else temp
                codes.append(_pick_gen(lg.reshape(-1, lg.shape[-1]), t, greedy,
                                       topk, g).reshape(B, Ls))
        return torch.cat(codes, 1)

    @torch.inference_mode()
    def gen_cfg(self, tok, temp=1.0, greedy=False, seed=None, temps=None, topk=0,
                sdpa=None, cfg_scale=2.0):
        """CFG with cond+null as ONE 2B batch (half the kernel launches of 2 gens)."""
        net = self.net
        B = tok.shape[0]
        g = None
        if seed is not None:
            g = torch.Generator(device=tok.device).manual_seed(seed)
        tok2 = torch.cat([tok, torch.zeros_like(tok)], 0)
        with sdpa_backend(sdpa):
            kvK, kvV = self._kv_lists(tok2)
            h = FX.encode_xattn_fast(net, self.cls_vec.expand(2 * B, 1, -1), 1,
                                     kvK, kvV, self.xparams, self.nh)
            lg = FX._head(net, h)[:, 0]
            t0 = temps[0] if temps else temp
            comb = lg[B:] + cfg_scale * (lg[:B] - lg[B:])
            codes = [_pick_gen(comb, t0, greedy, topk, g).reshape(B, 1)]
            for si in range(1, len(self.scales)):
                s, sp = self.scales[si], self.scales[si - 1]
                Ls = s * s
                up = self._upsample(codes[si - 1], sp, s, s // sp)
                up2 = up.repeat(2, 1)
                pre = torch.cat(codes[:si], 1).repeat(2, 1)
                lg = self.scale_step(si, pre, up2, kvK, kvV)
                n = B * Ls
                comb = lg.reshape(2 * n, -1)
                comb = comb[n:] + cfg_scale * (comb[:n] - comb[n:])
                t = temps[si] if temps else temp
                codes.append(_pick_gen(comb, t, greedy, topk, g).reshape(B, Ls))
        return torch.cat(codes, 1)

    @torch.inference_mode()
    def gen_prompts(self, toks, chunk=4, **kw):
        """N prompts (N,16,512) generated in parallel chunks of `chunk`."""
        outs = []
        for i in range(0, toks.shape[0], chunk):
            outs.append(self.gen(toks[i:i + chunk], **kw))
        return torch.cat(outs, 0) if len(outs) > 1 else outs[0]


# --------------------------------------------------------------------------- #
# Static-KV per-scale graphs: new prompt = copy_ + replay (no recapture)      #
# --------------------------------------------------------------------------- #
class Graph533(Sampler533):
    def __init__(self, net, tc, device="cuda", dtype=None, B=1, compile_=False,
                 compile_mode="max-autotune-no-cudagraphs", sdpa=None, verbose=True):
        if dtype is None:
            dtype = default_dtype(device)
        super().__init__(net, tc, device=device, dtype=dtype, verbose=verbose)
        assert torch.device(device).type == "cuda", "Graph533 requires CUDA/ROCm"
        self.B, self.compile_, self.compile_mode = B, compile_, sdpa
        self.sdpa = sdpa
        self._sK = self._sV = None       # static KV buffers (graph inputs)
        self._gs, self._lg0g = {}, None
        if compile_:
            FX._bump_dynamo()

    def _step_fn(self, si):
        def step(pc, uc):
            with sdpa_backend(self.sdpa):
                return self.scale_step(si, pc, uc, self._sK, self._sV)
        if self.compile_:
            step = torch.compile(step, mode=self.compile_mode, dynamic=False,
                                 fullgraph=False)
        return step

    @torch.inference_mode()
    def prepare(self, tok):
        kvK, kvV = self._kv_lists(tok)
        self._sK = [k.detach().clone() for k in kvK]
        self._sV = [v.detach().clone() for v in kvV]
        # scale-0 graph (L=1 -> logits buffer)
        B = self.B
        h = FX.encode_xattn_fast(self.net, self.cls_vec.expand(B, 1, -1), 1,
                                 self._sK, self._sV, self.xparams, self.nh)
        self._lg0 = FX._head(self.net, h)[:, 0].detach().clone()
        self._gs = {}
        for si in range(1, len(self.scales)):
            self._capture(si)
        return self

    @torch.inference_mode()
    def set_prompt(self, tok):
        """Copy new CLIP K/V into the static buffers. NO graph recapture."""
        kvK, kvV = self._kv_lists(tok)
        for i in range(len(kvK)):
            self._sK[i].copy_(kvK[i])
            self._sV[i].copy_(kvV[i])
        # refresh scale-0 logits eagerly (cheap L=1; or capture it too)
        h = FX.encode_xattn_fast(self.net, self.cls_vec.expand(self.B, 1, -1), 1,
                                 self._sK, self._sV, self.xparams, self.nh)
        self._lg0.copy_(FX._head(self.net, h)[:, 0])
        return self

    @torch.inference_mode()
    def _capture(self, si):
        off, Ls, B = self.offs[si], self.scales[si] ** 2, self.B
        pc = torch.zeros(B, off, dtype=torch.long, device=self.device)
        uc = torch.zeros(B, Ls, dtype=torch.long, device=self.device)
        step = self._step_fn(si)
        ss = torch.cuda.Stream()
        ss.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ss):
            for _ in range(3):
                out = step(pc, uc)
        torch.cuda.current_stream().wait_stream(ss)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = step(pc, uc)
        self._gs[si] = (g, pc, uc, out.reshape(B, Ls, -1))
        return self._gs[si]

    @torch.inference_mode()
    def gen(self, temp=1.0, greedy=False, seed=None, temps=None, topk=0, tok=None):
        if tok is not None:
            self.set_prompt(tok)
        assert self._sK is not None, "call prepare(tok) first"
        g = None
        if seed is not None:
            g = torch.Generator(device=self.device).manual_seed(seed)
        B = self.B
        t0 = temps[0] if temps else temp
        codes = [_pick_gen(self._lg0, t0, greedy, topk, g).reshape(B, 1)]
        for si in range(1, len(self.scales)):
            s, sp = self.scales[si], self.scales[si - 1]
            Ls = s * s
            gr, pc, uc, out = self._gs[si]
            pc.copy_(torch.cat(codes[:si], 1))
            uc.copy_(self._upsample(codes[si - 1], sp, s, s // sp))
            gr.replay()
            t = temps[si] if temps else temp
            codes.append(_pick_gen(out.reshape(-1, out.shape[-1]), t, greedy,
                                   topk, g).reshape(B, Ls))
        return torch.cat(codes, 1)


# --------------------------------------------------------------------------- #
# Fast perceptual decoder (Dec ch160/nres2, 64x64 -> 512x512)                  #
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class Dec(nn.Module):
    """Verbatim `exp/exp6_sample.Dec` (production 512 perceptual decoder)."""

    def __init__(self, ch=160, nres=2):
        super().__init__()
        self.inp = nn.Conv2d(64, ch, 3, 1, 1)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(3):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1),
                    nn.GroupNorm(8, ch), nn.GELU(), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


class Dec533:
    """Batched fast decode: codes(4096) -> image, or z(64,64,64) -> image."""

    def __init__(self, ch=160, nres=2, device="cpu", dtype=torch.float32,
                 channels_last=False, subpixel=False, compile_mode=None,
                 cudagraph=False, B=1, verbose=True):
        self.device, self.dtype, self.cl = device, dtype, bool(channels_last)
        self.B, self.cudagraph = B, cudagraph
        self.ch, self.nres, self.subpixel = ch, nres, bool(subpixel)
        self.compile_mode = compile_mode
        self.dec = Dec(ch, nres).eval()
        self.nfused = 0
        self._place()
        self._g = self._zb = self._imgb = None
        if verbose:
            print("  [Dec533] ch=%d nres=%d dtype=%s cl=%s subpixel=%s nfused=%d "
                  "compile=%s graph=%s" % (ch, nres, str(dtype).replace("torch.", ""),
                  self.cl, subpixel, self.nfused, compile_mode, cudagraph), flush=True)

    def _place(self):
        self.dec = self.dec.to(self.device)
        if self.dtype != torch.float32:
            self.dec = self.dec.to(self.dtype)
        if self.cl:
            self.dec = self.dec.to(memory_format=torch.channels_last)
        self._fn = self.dec.forward
        if self.compile_mode:
            try:
                FX._bump_dynamo()
                self._fn = torch.compile(self.dec.forward, mode=self.compile_mode,
                                         dynamic=False, fullgraph=False)
            except Exception as e:
                print("  [Dec533] compile indisponivel (%s)" % str(e)[:90], flush=True)

    def load(self, sd_dec):
        """Load PLAIN Dec weights, then fuse (Upsample+Conv) if requested."""
        plain = Dec(self.ch, self.nres)
        plain.load_state_dict(sd_dec)
        if self.subpixel:
            from fast5 import fuse_decoder
            plain.ups, self.nfused = fuse_decoder(plain.ups)
        self.dec = plain.eval()
        self._place()
        return self

    @torch.inference_mode()
    def decode_z(self, z):
        z = z.to(device=self.device, dtype=self.dtype)
        if self.cl:
            z = z.contiguous(memory_format=torch.channels_last)
        return self._fn(z).float().clamp(0, 1)

    @torch.inference_mode()
    def decode_codes(self, codes, cb_weight):
        """codes (B,4096) long + codebook (256,64) -> (B,3,512,512) in 0..1."""
        z = F.embedding(codes.long(), cb_weight.to(self.device)).reshape(
            codes.shape[0], 64, 64, 64).permute(0, 3, 1, 2)
        return self.decode_z(z)

    def prepare_graph(self, B=None):
        assert torch.device(self.device).type == "cuda", "graph requires CUDA"
        B = B or self.B
        self._zb = torch.zeros(B, 64, 64, 64, device=self.device, dtype=self.dtype)
        if self.cl:
            self._zb = self._zb.contiguous(memory_format=torch.channels_last)
        ss = torch.cuda.Stream()
        ss.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ss):
            for _ in range(3):
                out = self._fn(self._zb)
        torch.cuda.current_stream().wait_stream(ss)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._imgb = self._fn(self._zb)
        self._g = g
        return self

    @torch.inference_mode()
    def decode_z_graph(self, z):
        assert self._g is not None
        self._zb.copy_(z.to(device=self.device, dtype=self.dtype))
        self._g.replay()
        return self._imgb.float().clamp(0, 1)


def load_prod(ckpt, device="cpu"):
    """Build (net,tc) sized from the checkpoint itself (d/nl/nh/tc_nl), like exp6."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    d, nl, nh, tcnl = int(sd.get("d", 1024)), int(sd.get("nl", 16)), \
        int(sd.get("nh", 16)), int(sd.get("tc_nl", 16))
    net = FX.TX(FX.K_HIRES, SCALES, LSUM, d=d, nl=nl, nh=nh)
    tc = FX.TextCond(d=d, nh=nh, nl=tcnl)
    net.load_state_dict(sd["tx"], strict=False)
    if "textcond" in sd:
        tc.load_state_dict(sd["textcond"])
    net.eval(); tc.eval()
    return net.to(device), tc.to(device), sd


# --------------------------------------------------------------------------- #
# verification (CPU): parity vs corrected reference + CFG + decoder fusion    #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _ref_cfg_greedy(net, tc, tok, scale):
    """CFG reference (verbatim `sample_cfg2` math): cond+null batches combined
    per scale, combined codes fed back to both branches."""
    return _ref_cfg_greedy_exact(net, tc, tok, scale)


@torch.no_grad()
def _ref_cfg_greedy_exact(net, tc, tok, scale):
    B = tok.shape[0]
    kv = tc.kv(torch.cat([tok, torch.zeros_like(tok)], 0))
    cls = FX._cls(net, 2 * B)
    h = FX.encode_prefix_xattn_ref(net, cls, 1, kv, tc.xa)
    lg = FX._head(net, h)[:, 0]
    codes = [(lg[B:] + scale * (lg[:B] - lg[B:])).argmax(-1).reshape(B, 1)]
    prefix = cls
    for si in range(1, len(SCALES)):
        off, Ls = OFFS[si], SCALES[si] ** 2
        prev_off, prev = OFFS[si - 1], SCALES[si - 1]
        ce = (net.tok(codes[si - 1]) + net.lev(net.lev_table[prev_off:off])[None]
              + net.pos(net.pos_ids[prev_off + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce.repeat(2, 1, 1)], 1)
        up = FX._up(codes[si - 1], B, prev, SCALES[si])
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None]).repeat(2, 1, 1)
        P = prefix.shape[1]
        hh = FX.encode_prefix_xattn_ref(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        lg = FX._head(net, hh)[:, P:].reshape(2 * B * Ls, FX.K)
        comb = lg[B * Ls:] + scale * (lg[:B * Ls] - lg[B * Ls:])
        codes.append(comb.argmax(-1).reshape(B, Ls))
    return torch.cat(codes, 1)


def verify(device="cpu", verbose=True):
    res = {}
    # 1) core parity on small config (production math incl. final LN)
    r = FX.verify(d=64, nl=2, nh=2, tcnl=2, device=device, n=1, verbose=verbose)
    res["small_core"] = r
    # 2) Sampler533 greedy + CFG vs corrected references (small)
    net, tc = FX.build_random_net(64, 2, 2, 2, seed=0, device=device)
    torch.manual_seed(3)
    tok = torch.randn(2, NT, 512, device=device)
    ref = FX.gen_ref(net, tc, tok, temp=1.0, greedy=True)
    ref = ref.clone()
    net2, tc2 = copy.deepcopy(net), copy.deepcopy(tc)
    smp = Sampler533(net2, tc2, device, dtype=torch.float32, verbose=False)
    got = smp.gen(tok, greedy=True)
    res["sampler_greedy_match"] = float((ref == got).float().mean())
    refcfg = _ref_cfg_greedy(net, tc, tok, 2.0)
    net3, tc3 = copy.deepcopy(net), copy.deepcopy(tc)
    smp3 = Sampler533(net3, tc3, device, dtype=torch.float32, verbose=False)
    gotcfg = smp3.gen_cfg(tok, greedy=True, cfg_scale=2.0)
    res["cfg_greedy_match"] = float((refcfg == gotcfg).float().mean())
    # 3) decoder subpixel fusion parity (tiny Dec, fp32)
    torch.manual_seed(0)
    dref = Dec(32, 1).eval()
    dfast = Dec533(32, 1, device=device, dtype=torch.float32, subpixel=True,
                   verbose=False)
    dfast.load(dref.state_dict())
    z = torch.randn(2, 64, 8, 8, device=device)
    with torch.no_grad():
        a = dref(z).float()
        b = dfast.dec(z.to(device)).float()
    md = (a - b).abs().max().item()
    mse = float(F.mse_loss(a, b))
    import math
    res["dec_subpixel"] = {"nfused": dfast.nfused, "max_abs_d": md,
                           "psnr_db": (float("inf") if mse <= 1e-14
                                       else 10 * math.log10(1.0 / mse))}
    if verbose:
        print("  [infer533 verify] sampler_match=%.6f cfg_match=%.6f "
              "dec_subpixel nfused=%d max|d|=%.3e psnr=%.2f dB"
              % (res["sampler_greedy_match"], res["cfg_greedy_match"],
                 dfast.nfused, md, res["dec_subpixel"]["psnr_db"]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="verify", choices=["verify", "gen"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tokens", default=None, help=".npy/.pt CLIP tokens (16,512) or (B,16,512)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sdpa", default=None)
    ap.add_argument("--out", default="codes.npy")
    ap.add_argument("--dec-ckpt", default=None)
    ap.add_argument("--cb-ckpt", default=None)
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    if a.cmd == "verify":
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print("verify device=%s" % dev, flush=True)
        r = verify(dev)
        print("VERIFY_DONE", r, flush=True)
        return
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"auto": default_dtype(dev), "fp32": torch.float32,
          "fp16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
    net, tc, sd = load_prod(a.ckpt, dev)
    print("ckpt step=%s d/nl/nh/tc=%s dtype=%s sdpa=%s" % (
        sd.get("step"), (sd.get("d"), sd.get("nl"), sd.get("nh"), sd.get("tc_nl")),
        dt, a.sdpa), flush=True)
    if a.tokens.endswith(".npy"):
        import numpy as np
        tok = torch.from_numpy(np.load(a.tokens)).float()
    else:
        tok = torch.load(a.tokens, map_location="cpu", weights_only=False)
        if isinstance(tok, dict):
            tok = tok.get("tok", tok.get("tokens"))
        tok = tok.float()
    if tok.dim() == 2:
        tok = tok[None].repeat(a.batch, 1, 1)
    tok = tok.to(dev)
    smp = Sampler533(net, tc, dev, dtype=dt, verbose=True)
    codes = smp.gen(tok, temp=a.temp, seed=a.seed, topk=a.topk, sdpa=a.sdpa,
                    cfg_scale=(a.cfg if a.cfg > 0 else None))
    import numpy as np
    np.save(a.out, codes.cpu().numpy())
    print("saved codes", tuple(codes.shape), "->", a.out, flush=True)
    if a.dec_ckpt and a.cb_ckpt:
        sdd = torch.load(a.dec_ckpt, map_location="cpu", weights_only=False)
        decf = Dec533(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2), device=dev,
                      dtype=dt, channels_last=(dev == "cuda"), subpixel=True,
                      verbose=True)
        decf.load(sdd["dec"])
        cbd = torch.load(a.cb_ckpt, map_location="cpu", weights_only=False)
        cbw = cbd["vq"]["codebook.weight"] if "vq" in cbd else cbd["codebook.weight"]
        img = decf.decode_codes(codes[:, -4096:], cbw)
        if a.png:
            from PIL import Image
            arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            Image.fromarray(arr).save(a.png)
            print("saved png", a.png, flush=True)


if __name__ == "__main__":
    main()
