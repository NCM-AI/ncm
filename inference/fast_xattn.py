"""FAST-XATTN — optimized inference for the **text-conditioned NCM parallel 7-pass**
image model (VQ hierarchy 1->2->4->8->16->32->64, 16 CLIP tokens cross-attention,
d=1024 / 16 layers / 207M, g=64 / LSUM=5461).

WHY THIS FILE EXISTS
--------------------
The *production* sampler for this model (`space/app.py::_generate_scene_gpu`,
`exp/exp6_sample.py::gen`) is **fp32 eager, no CUDA graph, no compile**, and the
cross-attention runs through `nn.MultiheadAttention` (which re-projects K/V on every
layer and every one of the 7 passes).  The prior 3x/5x work (`_opt/fast3/4/5.py`,
`opt/fast6.py`) was done on the *small public 1024* model (d384/L6, g=32) and never
touched this text-conditioned 512 model.  This module closes that gap.

WHAT IT DOES (each lever is independent and additive)
-----------------------------------------------------
1. **Fused position tables**: `tok(x)+lev(lev_table)+pos(pos_ids)` -> `tok(x)+PL[scale]`
   where `PL[scale] = lev + pos` is precomputed once per scale (same trick as
   `_opt/fast4.py::ParGen4`).
2. **Cross-attention via SDPA**: the per-layer K/V projection of the 16 CLIP tokens is
   computed **once** (`kvK[i]`, `kvV[i]`) and reused across all 7 passes; the query
   projection + out projection per layer are explicit `F.linear`.  This replaces
   `nn.MultiheadAttention` (norm + in_proj + native MHA + out_proj) with a lean
   SDPA call and removes the K/V re-projection from every layer of every pass.
3. **LN + head only on the query block**: identical math (per-token ops), less work.
4. **dtype tier** (`fp16`/`bf16`): weights + activations in half precision -> tensor
   cores for the ~80% of FLOPs that are GEMMs.  `bf16` on Ampere+ (`sm80`), `fp16` on
   Turing/T4 (`sm75`, no bf16 tensor cores, no flash attention).
5. **`torch.compile` per-scale step** (`mode="max-autotune-no-cudagraphs"`): Inductor
   fuses LN/GELU/residual into GEMM epilogues and picks better tiles.
6. **CUDA/HIP graphs**: `GraphXAttn` (1 graph per scale, logits out -> supports
   temperature sampling) and `FullGraphXAttn` (ONE graph for all 7 passes, greedy).
   Neither existed for this model.

MATHEMATICS / PARITY
--------------------
The forward is numerically equivalent to `exp6_sample.gen` (same weights, same
prefix-LM mask: prefix causal, queries see the whole prefix and all queries).  Greedy
codes are identical in fp32 (`code_match == 1.0`); half-precision tiers are reported
with their PSNR/`max|dlogit|`.  `gen_ref` below is a verbatim copy of the reference
math so the parity test is real, not self-referential.

USAGE
-----
    # CPU parity (fp32) on a tiny config, then the real config
    python opt/fast_xattn.py verify --small
    python opt/fast_xattn.py verify

    # benchmark every lever (baseline -> +tables -> +dtype -> +compile -> +graph)
    python opt/fast_xattn.py bench --device cuda --batch 1 --rounds 5
    python opt/fast_xattn.py bench --device cpu  --batch 1 --rounds 3

    # use real weights (tx + textcond) if you have the checkpoint
    python opt/fast_xattn.py bench --weights /path/ckpt.pt --device cuda

    from fast_xattn import FastXAttn, GraphXAttn, FullGraphXAttn
    fx = FastXAttn(net, tc, "cuda", dtype=torch.float16)          # + SDPA xattn
    codes = fx.gen(tok, temp=0.7)                                  # (B, 5461)
    gx = GraphXAttn(net, tc, "cuda", dtype=torch.float16, B=1); gx.prepare(tok)
    codes = gx.gen(temp=0.7)                                       # 1 replay/scale
    fg = FullGraphXAttn(net, tc, "cuda", dtype=torch.float16, B=1); fg.prepare(tok)
    codes = fg.gen(greedy=True)                                    # 1 replay total
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(HERE, "legacy", "opt_fast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from infer_opt import K_HIRES, TX  # noqa: E402

# --------------------------------------------------------------------------- #
# constants (identical to exp6_sample.py / space/app.py)                       #
# --------------------------------------------------------------------------- #
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = sum(s * s for s in SCALES)          # 5461
K = K_HIRES                                 # 256
NT = 16                                     # CLIP tokens
OFFS: list[int] = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s


# --------------------------------------------------------------------------- #
# math helpers (verbatim from _opt/par_train_fast.py)                          #
# --------------------------------------------------------------------------- #
def _ln(norm, x, bf16):
    if not bf16 or x.dtype not in (torch.bfloat16, torch.float16):
        return norm(x)
    w = norm.weight
    b = norm.bias
    w = w.to(x.dtype) if w is not None else None
    b = b.to(x.dtype) if b is not None else None
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x, norm.normalized_shape, w, b, norm.eps)


def _sdpa(q, k, v, P):
    """Prefix-LM attention WITHOUT materializing the (P+Q)^2 mask.

    prefix (0..P-1) causal; queries (P..L-1) attend to the whole sequence (no mask).
    Exactly the block-causal mask of `ParGen`.
    """
    L = q.shape[2]
    if P <= 0:
        return F.scaled_dot_product_attention(q, k, v)
    if P >= L:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y_pre = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P],
                                           is_causal=True)
    y_q = F.scaled_dot_product_attention(q[:, :, P:], k, v)
    return torch.cat([y_pre, y_q], dim=2)


# --------------------------------------------------------------------------- #
# the model blocks (identical classes to exp6_sample / space)                  #
# --------------------------------------------------------------------------- #
class XAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.0)

    def forward(self, x, kv):
        return x + self.ca(self.norm(x), kv, kv, need_weights=False)[0]


class TextCond(nn.Module):
    def __init__(self, d=1024, nh=16, nl=16, nt=NT):
        super().__init__()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Parameter(torch.zeros(nt, d))
        self.xa = nn.ModuleList([XAttn(d, nh) for _ in range(nl)])

    def kv(self, tok):
        return self.proj(tok.float()) + self.pos[None]


def _cls(net, B):
    return (net.tok.weight[net.K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)


def _head(net, h):
    """Final head EXACTLY as training/production: `head(ln(h))`.

    BUG FIX (2026-12-10): the original fast path omitted `net.ln` (claiming the
    xattn path had no final LN) — but `exp/exp6_text_xattn.py::logits` (the
    training loss), `exp/exp6_sample.py::gen`, `sample_t2.py` and
    `sample_cfg2.py` ALL use `head(ln(h))`. Omitting it made parity
    self-consistent but WRONG vs production. LN is per-token, so applying it
    only to the query slice is exact.
    """
    bf16 = h.dtype in (torch.bfloat16, torch.float16)
    return net.head(_ln(net.ln, h, bf16))


def _up(codes, B, sp, s):
    return F.interpolate(codes.reshape(B, sp, sp).float()[:, None],
                         size=(s, s), mode="nearest")[:, 0].reshape(B, -1).long()


# --------------------------------------------------------------------------- #
# REFERENCE (verbatim exp6_sample.gen): fp32 eager, MHA cross-attn            #
# --------------------------------------------------------------------------- #
def encode_prefix_xattn_ref(net, x, P, kv, xa):
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    for i, layer in enumerate(layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = xa[i](x, kv)
        h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
        x = x + h
    return x


@torch.no_grad()
def gen_ref(net, tc, tok, temp=1.0, greedy=False, seed=None):
    """Verbatim copy of `exp6_sample.gen` (reference math). Returns (B, 5461)."""
    if seed is not None:
        torch.manual_seed(seed)
    kv = tc.kv(tok)
    B = tok.shape[0]
    cls = _cls(net, B)
    h = encode_prefix_xattn_ref(net, cls, 1, kv, tc.xa)
    lg = _head(net, h)[:, 0]
    codes = [None] * len(SCALES)
    codes[0] = _sample(lg, temp, greedy).reshape(B, 1)
    prefix = cls
    for si in range(1, len(SCALES)):
        off = OFFS[si]
        Ls = SCALES[si] ** 2
        prev_off = OFFS[si - 1]
        prev = SCALES[si - 1]
        ce = (net.tok(codes[si - 1]) + net.lev(net.lev_table[prev_off:off])[None]
              + net.pos(net.pos_ids[prev_off + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce], 1)
        up = _up(codes[si - 1], B, prev, SCALES[si])
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
        P = prefix.shape[1]
        h = encode_prefix_xattn_ref(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        lg = _head(net, h)[:, P:]
        codes[si] = _sample(lg.reshape(-1, K), temp, greedy).reshape(B, Ls)
    return torch.cat(codes, 1)


def _sample(logits, temp, greedy):
    if greedy:
        return logits.argmax(-1)
    return torch.multinomial(torch.softmax(logits.float() / max(temp, 1e-5), -1),
                             1).squeeze(-1)


# --------------------------------------------------------------------------- #
# FAST core                                                                     #
# --------------------------------------------------------------------------- #
def cross_params(tc, dtype):
    """Extract per-layer cross-attention weights + norms from `TextCond`.

    Devolve lista de dicts com Wq,bq,Wk,bk,Wv,bv,Wo,bo,norm (no dtype).
    """
    out = []
    for xa in tc.xa:
        ca = xa.ca
        d = ca.embed_dim
        W = ca.in_proj_weight.detach().to(dtype)
        b = (ca.in_proj_bias.detach() if ca.in_proj_bias is not None else None)
        b = b.to(dtype) if b is not None else None
        Wq, Wk, Wv = W.chunk(3, 0)
        if b is not None:
            bq, bk, bv = b.chunk(3, 0)
        else:
            bq = bk = bv = None
        out.append({
            "Wq": Wq, "bq": bq, "Wk": Wk, "bk": bk, "Wv": Wv, "bv": bv,
            "Wo": ca.out_proj.weight.detach().to(dtype),
            "bo": (ca.out_proj.bias.detach().to(dtype)
                   if ca.out_proj.bias is not None else None),
            "norm": xa.norm,
            "d": d,
        })
    return out


def text_kv(tc, tok, dtype):
    """kv tensor (B, NT, d) from the CLIP tokens, no autocast surprise."""
    return F.linear(tok.to(dtype), tc.proj.weight, tc.proj.bias) + tc.pos[None]


def precompute_cross_kv(xparams, kv, nh):
    """From kv (B,NT,d) produce per-layer (kvK[i], kvV[i]) -> (B,nh,NT,hd)."""
    B, nt, d = kv.shape
    hd = d // nh
    ks, vs = [], []
    for p in xparams:
        k = F.linear(kv, p["Wk"], p["bk"]).view(B, nt, nh, hd).transpose(1, 2)
        v = F.linear(kv, p["Wv"], p["bv"]).view(B, nt, nh, hd).transpose(1, 2)
        ks.append(k)
        vs.append(v)
    return ks, vs


def encode_xattn_fast(net, x, P, kvK, kvV, xparams, nh):
    """Same math as `encode_prefix_xattn` but cross-attn = SDPA with precomputed K/V."""
    B, L, d = x.shape
    hd = d // nh
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    for i, layer in enumerate(net.blocks.layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        # ---- cross-attention (SDPA, precomputed K/V) ----
        p = xparams[i]
        nq = _ln(p["norm"], x, bf16)
        q2 = F.linear(nq, p["Wq"], p["bq"]).view(B, L, nh, hd).transpose(1, 2)
        y2 = F.scaled_dot_product_attention(q2, kvK[i], kvV[i])
        x = x + F.linear(y2.transpose(1, 2).reshape(B, L, d), p["Wo"], p["bo"])
        h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
        x = x + h
    return x


class FastXAttn:
    """Eager-fast sampler: fused tables + SDPA cross-attn + query-only head + dtype."""

    def __init__(self, net, tc, device="cpu", dtype=torch.float32,
                 force_causal_q=False, verbose=True):
        self.net = net
        self.tc = tc
        self.device = device
        self.dtype = dtype
        self.force = force_causal_q
        self.scales = list(SCALES)
        self.offs = list(OFFS)
        self.lsum = LSUM
        self.K = K
        nh = net.blocks.layers[0].self_attn.num_heads
        self.nh = nh
        self.d = net.tok.embedding_dim
        net.eval().to(device)
        tc.eval().to(device)
        if dtype != torch.float32:
            net.to(dtype)
            tc.to(dtype)
        self.xparams = cross_params(tc, dtype)
        self._build_tables()
        if verbose:
            npar = sum(p.numel() for p in net.parameters()) + \
                sum(p.numel() for p in tc.parameters())
            print("  [FastXAttn] d=%d nh=%d nl=%d dtype=%s params=%.1fM force_causal_q=%s"
                  % (self.d, nh, len(self.xparams), str(dtype).replace("torch.", ""),
                     npar / 1e6, force_causal_q), flush=True)

    @torch.no_grad()
    def _build_tables(self):
        net = self.net
        self.pl_pre = [None] * len(self.scales)
        self.pl_q = [None] * len(self.scales)
        for si in range(1, len(self.scales)):
            off = self.offs[si]
            Ls = self.scales[si] ** 2
            self.pl_pre[si] = (net.lev(net.lev_table[:off])
                               + net.pos(net.pos_ids[1:off + 1])).detach()
            self.pl_q[si] = (net.lev(net.lev_table[off:off + Ls])
                             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])).detach()
        self.cls_vec = (net.tok.weight[net.K] + net.pos.weight[0]).detach().view(1, 1, -1)

    def _sample(self, logits, temp, greedy):
        return _sample(logits, temp, greedy)

    # ---- text kv (precompute per call) ---- #
    def _kv_lists(self, tok):
        kv = text_kv(self.tc, tok, self.dtype)
        return precompute_cross_kv(self.xparams, kv, self.nh)

    # ---- one scale forward ---- #
    def scale_step(self, si, prefix_codes, up_codes, kvK, kvV):
        net = self.net
        B = prefix_codes.shape[0]
        off = self.offs[si]
        cl = self.cls_vec.expand(B, 1, -1)
        if off > 0:
            pre = torch.cat([cl, net.tok(prefix_codes) + self.pl_pre[si]], 1)
        else:
            pre = cl
        q = net.tok(up_codes) + self.pl_q[si]
        x = torch.cat([pre, q], 1)
        P = off + 1
        h = encode_xattn_fast(net, x, P, kvK, kvV, self.xparams, self.nh)
        # Final LN+head on the QUERY block only (per-token op => exact).
        # Matches training `exp6_text_xattn.logits` / `exp6_sample.gen`: head(ln(h)).
        return _head(net, h[:, P:])

    @torch.no_grad()
    def gen(self, tok, temp=1.0, greedy=False, seed=None):
        net = self.net
        if seed is not None:
            torch.manual_seed(seed)
        kvK, kvV = self._kv_lists(tok)
        B = tok.shape[0]
        h = encode_xattn_fast(net, self.cls_vec.expand(B, 1, -1), 1, kvK, kvV,
                              self.xparams, self.nh)
        lg = _head(net, h)[:, 0]
        codes = [self._sample(lg, temp, greedy).reshape(B, 1)]
        for si in range(1, len(self.scales)):
            s, sp = self.scales[si], self.scales[si - 1]
            Ls = s * s
            up = self._upsample(codes[si - 1], sp, s, s // sp)
            lg = self.scale_step(si, torch.cat(codes[:si], 1), up, kvK, kvV)
            codes.append(self._sample(lg.reshape(-1, lg.shape[-1]), temp, greedy)
                         .reshape(B, Ls))
        return torch.cat(codes, 1)

    @staticmethod
    def _upsample(codes_prev, sp, s, f):
        B = codes_prev.shape[0]
        return (codes_prev.reshape(B, sp, 1, sp, 1).expand(B, sp, f, sp, f)
                .reshape(B, s * s))

    # ---- teacher-forced logits (strict parity, no sampling) ---- #
    @torch.no_grad()
    def teacher_logits(self, tok, seq):
        net = self.net
        kvK, kvV = self._kv_lists(tok)
        B = seq.shape[0]
        outs = [_head(net, encode_xattn_fast(
            net, self.cls_vec.expand(B, 1, -1), 1, kvK, kvV, self.xparams,
            self.nh))[:, 0:1]]
        for si in range(1, len(self.scales)):
            s, sp = self.scales[si], self.scales[si - 1]
            off = self.offs[si]
            up = self._upsample(seq[:, self.offs[si - 1]:off], sp, s, s // sp)
            outs.append(self.scale_step(si, seq[:, :off], up, kvK, kvV))
        return outs


# --------------------------------------------------------------------------- #
# GPU: per-scale torch.compile (Inductor), no graphs                            #
# --------------------------------------------------------------------------- #
class CompiledXAttn(FastXAttn):
    """Eager graph-free path with each scale step compiled by Inductor."""

    def __init__(self, net, tc, device="cuda", dtype=torch.float32,
                 compile_mode="default", force_causal_q=False, verbose=True):
        super().__init__(net, tc, device=device, dtype=dtype,
                         force_causal_q=force_causal_q, verbose=verbose)
        self.compile_mode = compile_mode
        self._csteps = None
        self._kvK = self._kvV = None
        _bump_dynamo()

    def _compiled_step(self, si, pc, uc):
        return self.scale_step(si, pc, uc, self._kvK, self._kvV)

    def prepare(self, tok):
        self._kvK, self._kvV = self._kv_lists(tok)
        self._csteps = {}
        for si in range(1, len(self.scales)):
            f = functools.partial(self._compiled_step, si)
            self._csteps[si] = torch.compile(f, mode=self.compile_mode, dynamic=False,
                                             fullgraph=False)
        self.gen(greedy=True)                     # trigger compile
        return self

    @torch.no_grad()
    def gen(self, temp=1.0, greedy=False, seed=None):
        if self._csteps is None:
            return super().gen(temp=temp, greedy=greedy, seed=seed)
        net = self.net
        if seed is not None:
            torch.manual_seed(seed)
        B = self._kvK[0].shape[0]
        h = encode_xattn_fast(net, self.cls_vec.expand(B, 1, -1), 1,
                              self._kvK, self._kvV, self.xparams, self.nh)
        lg = _head(net, h)[:, 0]
        codes = [self._sample(lg, temp, greedy).reshape(B, 1)]
        for si in range(1, len(self.scales)):
            s, sp = self.scales[si], self.scales[si - 1]
            Ls = s * s
            up = self._upsample(codes[si - 1], sp, s, s // sp)
            lg = self._csteps[si](torch.cat(codes[:si], 1), up)
            codes.append(self._sample(lg.reshape(-1, lg.shape[-1]), temp, greedy)
                         .reshape(B, Ls))
        return torch.cat(codes, 1)


# --------------------------------------------------------------------------- #
# GPU: per-scale CUDA/HIP graphs (logits out -> supports temperature sampling) #
# --------------------------------------------------------------------------- #
class GraphXAttn(FastXAttn):
    """1 `CUDAGraph` per scale (static shapes); `gen()` supports greedy OR temp.

    `compile_=True` runs each scale step through Inductor before capture.
    """

    def __init__(self, net, tc, device="cuda", dtype=torch.float32, B=1,
                 compile_=False, compile_mode="max-autotune-no-cudagraphs",
                 force_causal_q=False, verbose=True):
        super().__init__(net, tc, device=device, dtype=dtype,
                         force_causal_q=force_causal_q, verbose=verbose)
        assert torch.device(device).type == "cuda", "GraphXAttn requires CUDA/ROCm"
        self.B = B
        self.compile_ = compile_
        self.compile_mode = compile_mode
        self._gs = {}
        self._kvK = self._kvV = None
        self._lg0 = None
        self._kv_ready = False
        if compile_:
            _bump_dynamo()

    def _step_fn(self, si):
        def step(prefix_codes, up_codes):
            return self.scale_step(si, prefix_codes, up_codes, self._kvK, self._kvV)
        if self.compile_:
            step = torch.compile(step, mode=self.compile_mode, dynamic=False,
                                 fullgraph=False)
        return step

    def prepare(self, tok):
        """Set the text conditioning and (re)capture all per-scale graphs."""
        kvK, kvV = self._kv_lists(tok)
        self._kvK, self._kvV = kvK, kvV
        self._capture0()
        self._gs = {}
        for si in range(1, len(self.scales)):
            self._capture(si)
        self._kv_ready = True
        return self

    @torch.inference_mode()
    def _capture0(self):
        B = self.B
        h = encode_xattn_fast(self.net, self.cls_vec.expand(B, 1, -1), 1,
                              self._kvK, self._kvV, self.xparams, self.nh)
        self._lg0 = _head(self.net, h)[:, 0].detach().clone()

    @torch.inference_mode()
    def _capture(self, si):
        off = self.offs[si]
        Ls = self.scales[si] ** 2
        B = self.B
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

    def _ensure(self, si):
        if si not in self._gs:
            self._capture(si)
        return self._gs[si]

    @torch.inference_mode()
    def gen(self, temp=1.0, greedy=False, seed=None):
        assert self._kv_ready, "call prepare(tok) first"
        if seed is not None:
            torch.manual_seed(seed)
        B = self.B
        codes = [self._sample(self._lg0, temp, greedy).reshape(B, 1)]
        for si in range(1, len(self.scales)):
            s, sp = self.scales[si], self.scales[si - 1]
            Ls = s * s
            g, pc, uc, out = self._ensure(si)
            pc.copy_(torch.cat(codes[:si], 1))
            uc.copy_(self._upsample(codes[si - 1], sp, s, s // sp))
            g.replay()
            codes.append(self._sample(out.reshape(-1, out.shape[-1]), temp, greedy)
                         .reshape(B, Ls))
        return torch.cat(codes, 1)


# --------------------------------------------------------------------------- #
# GPU: ONE graph for the 7 passes (greedy)                                     #
# --------------------------------------------------------------------------- #
class FullGraphXAttn(FastXAttn):
    """Single `CUDAGraph` covering all 7 passes (argmax in-graph => greedy)."""

    def __init__(self, net, tc, device="cuda", dtype=torch.float32, B=1,
                 compile_=False, compile_mode="max-autotune-no-cudagraphs",
                 force_causal_q=False, verbose=True):
        super().__init__(net, tc, device=device, dtype=dtype,
                         force_causal_q=force_causal_q, verbose=verbose)
        assert torch.device(device).type == "cuda", "FullGraphXAttn requires CUDA/ROCm"
        self.B = B
        self.compile_ = compile_
        self.compile_mode = compile_mode
        self._kvK = self._kvV = None
        self._g = None
        self._codes = None
        if compile_:
            _bump_dynamo()

    def _step_fn(self, si):
        def step(prefix_codes, up_codes):
            return self.scale_step(si, prefix_codes, up_codes, self._kvK, self._kvV)
        if self.compile_:
            step = torch.compile(step, mode=self.compile_mode, dynamic=False,
                                 fullgraph=False)
        return step

    @torch.inference_mode()
    def prepare(self, tok):
        kvK, kvV = self._kv_lists(tok)
        self._kvK, self._kvV = kvK, kvV
        self._capture()
        return self

    @torch.inference_mode()
    def _capture(self, B=None):
        B = B or self.B
        self._codes = torch.zeros(B, self.lsum, dtype=torch.long, device=self.device)
        codes = self._codes
        net = self.net
        steps = {si: self._step_fn(si) for si in range(1, len(self.scales))}

        def run():
            h0 = encode_xattn_fast(net, self.cls_vec.expand(B, 1, -1), 1,
                                   self._kvK, self._kvV, self.xparams, self.nh)
            codes[:, 0] = _head(net, h0)[:, 0].argmax(-1)
            for si in range(1, len(self.scales)):
                s, sp = self.scales[si], self.scales[si - 1]
                Ls, off, offp = s * s, self.offs[si], self.offs[si - 1]
                f = s // sp
                prev = codes[:, offp:off].reshape(B, sp, 1, sp, 1)
                up = prev.expand(B, sp, f, sp, f).reshape(B, Ls)
                lg = steps[si](codes[:, :off], up)
                codes[:, off:off + Ls] = lg.argmax(-1).reshape(B, Ls)
            return codes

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
            run()
        self._g = g
        self.B = B

    @torch.no_grad()
    def gen(self, greedy=True):
        assert self._g is not None, "call prepare(tok) first"
        assert greedy, "FullGraphXAttn captures argmax -> greedy only"
        self._g.replay()
        return self._codes.clone()


def _bump_dynamo():
    try:
        torch._dynamo.config.recompile_limit = max(
            getattr(torch._dynamo.config, "recompile_limit", 8), 64)
        torch._dynamo.config.cache_size_limit = max(
            getattr(torch._dynamo.config, "cache_size_limit", 8), 64)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# model / weights construction                                                  #
# --------------------------------------------------------------------------- #
def build_random_net(d=1024, nl=16, nh=16, tcnl=16, seed=0, device="cpu"):
    """Random-init model of the exact architecture (timing is weight-independent)."""
    torch.manual_seed(seed)
    net = TX(K_HIRES, SCALES, LSUM, d=d, nl=nl, nh=nh)
    tc = TextCond(d=d, nh=nh, nl=tcnl)
    net.eval()
    tc.eval()
    return net.to(device), tc.to(device)


def load_weights(net, tc, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    if "textcond" in sd:
        tc.load_state_dict(sd["textcond"])
    return int(sd.get("step", 0) or 0)


def default_dtype(device):
    if torch.device(device).type != "cuda":
        return torch.float32
    cap = torch.cuda.get_device_capability(0)
    # sm75 (T4): no bf16 tensor cores, no flash attention -> fp16.
    return torch.float16 if cap[0] < 8 else torch.bfloat16


# --------------------------------------------------------------------------- #
# verification                                                                  #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def verify(d=1024, nl=16, nh=16, tcnl=16, device="cpu", n=1, seed=0, weights=None,
           dtype=torch.float32, verbose=True):
    net, tc = build_random_net(d, nl, nh, tcnl, seed, device)
    if weights:
        load_weights(net, tc, weights)
    B = n
    torch.manual_seed(seed)
    tok = torch.randn(B, NT, 512, device=device)
    ref = gen_ref(net, tc, tok, temp=1.0, greedy=True)
    fx = FastXAttn(net, tc, device, dtype=dtype, verbose=verbose)
    got = fx.gen(tok, temp=1.0, greedy=True)
    match = (ref == got).float().mean().item()
    # strict: teacher-forced max|dlogit|
    lg_ref = None
    # reference teacher logits
    with torch.no_grad():
        kv = tc.kv(tok)
        cls = _cls(net, B)
        h = encode_prefix_xattn_ref(net, cls, 1, kv, tc.xa)
        outs_r = [_head(net, h)[:, 0:1]]
        prefix = cls
        for si in range(1, len(SCALES)):
            off, Ls, po, pv = OFFS[si], SCALES[si] ** 2, OFFS[si - 1], SCALES[si - 1]
            ce = (net.tok(ref[:, po:off]) + net.lev(net.lev_table[po:off])[None]
                  + net.pos(net.pos_ids[po + 1:off + 1])[None])
            prefix = torch.cat([prefix, ce], 1)
            up = _up(ref[:, po:off], B, pv, SCALES[si])
            q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
                 + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
            P = prefix.shape[1]
            hh = encode_prefix_xattn_ref(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
            outs_r.append(_head(net, hh)[:, P:])
        outs_f = fx.teacher_logits(tok, ref)
        dlogit = max((a - b).abs().max().item() for a, b in zip(outs_r, outs_f))
    res = {"d": d, "nl": nl, "device": device, "dtype": str(dtype),
           "greedy_code_match": match, "max_abs_dlogit": dlogit}
    if verbose:
        print("  verify d=%d nl=%d dtype=%s : greedy code match=%.6f  max|dlogit|=%.3e"
              % (d, nl, str(dtype), match, dlogit), flush=True)
    return res


# --------------------------------------------------------------------------- #
# main (verify / bench runner lives in bench_xattn_speed.py)                    #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="verify", choices=["verify"])
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--d", type=int, default=0)
    ap.add_argument("--nl", type=int, default=0)
    ap.add_argument("--nh", type=int, default=0)
    ap.add_argument("--tcnl", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.small:
        d, nl, nh, tcnl = a.d or 64, a.nl or 2, a.nh or 2, a.tcnl or 2
    else:
        d, nl, nh, tcnl = a.d or 1024, a.nl or 16, a.nh or 16, a.tcnl or 16
    verify(d, nl, nh, tcnl, dev, n=a.n, weights=a.weights,
           dtype=torch.float32, verbose=True)


if __name__ == "__main__":
    main()
