"""Optimised training loops for the VQ / transformer-over-codes / masked-diffusion
pipeline (image + video).  This is the "after" side of the A/B in ``bench_train.py``;
``_opt/RELATORIO-TRAIN-OPT.md`` explains every switch and the expected win.

What changed vs ``train/image_color.py`` / ``train/video_mdlm.py`` / ``train/image_hires.py``
---------------------------------------------------------------------------------------
1. Data generation is vectorised (``data_opt.py``) and, where the function is
   deterministic, PRE-BUILT once into a uint8 tensor.  ``frames_batch`` (a per-sample
   Python loop called inside every step) disappears from the step.
2. bf16 autocast (+ GradScaler for fp16/CUDA) around the forward/loss; the loss is
   cast to fp32 before the reduction.
3. ``torch.compile`` on the hot module when a toolchain is available.
4. Fused AdamW.
5. ``channels_last`` for the conv VQ-VAE.
6. Causal mask is pre-computed once (or, better, removed entirely with
   ``F.scaled_dot_product_attention(is_causal=True)``).
7. Codes are pre-computed once instead of re-encoding every step
   (``train_mdlm_codes.py`` re-runs the frozen encoder each step).
8. EMA is done with ``bincount`` + ``index_add_`` instead of
   ``one_hot`` + ``t().mm()`` -- same math, ~500x fewer FLOPs and no (P,K) allocation.
9. ``zero_grad(set_to_none=True)`` (already present in the originals) and optional
   gradient accumulation.

Run:  python _opt/train_opt.py --component vq --steps 200 --device cuda
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _opt import opt_utils as ou  # noqa: E402
from _opt.data_opt import ProcImageSource, VideoSource  # noqa: E402

warnings.filterwarnings("ignore", message="enable_nested_tensor is True")

# ======================================================================================
# config
# ======================================================================================

# Two ready-made shapes: "gpu" matches the original scripts (so the A/B is apples to
# apples on the MI300X / 5090), "cpu" is a scaled-down version to iterate quickly.
PROFILES = {
    "gpu": dict(tx=dict(d=384, nl=6, nh=6), mdlm=dict(D=320, NL=5, NH=8),
                tx_batch=128, vq_batch=128, vvq_batch=128, mdlm_batch=24,
                mdln_batch=16, n_data=4096, nv=2048, mdln_seq=256),
    "cpu": dict(tx=dict(d=192, nl=3, nh=4), mdlm=dict(D=192, NL=3, NH=4),
                tx_batch=64, vq_batch=32, vvq_batch=32, mdlm_batch=8,
                mdln_batch=8, n_data=1024, nv=1024, mdln_seq=256),
}

IMAGE_K, IMAGE_G, IMAGE_D = 512, 16, 128
VIDEO_K, VIDEO_G, VIDEO_D, VIDEO_T = 512, 8, 128, 16
TX_SCALES = [1, 2, 4, 8, 16]
TX_LSUM = sum(s * s for s in TX_SCALES)           # 341
TX_NC = 10


@dataclass
class OptFlags:
    """Every switch has a False/eager counterpart so we can A/B one at a time."""

    vectorize_data: bool = True     # frames_batch loop -> scatter
    precompute_data: bool = True    # build the dataset once (uint8 tensor)
    precompute_codes: bool = True   # teacher forcing codes computed once
    fast_ema: bool = True           # bincount+index_add vs one_hot+t().mm
    fast_mask: bool = True          # in-place mask + masked_fill (no full_like alloc)
    channels_last: bool = True      # NHWC conv
    fused_optim: bool = True        # fused AdamW
    sdpa: bool = True               # SDPA is_causal (no mask tensor at all)
    precompute_mask: bool = True    # cache the additive mask (used when not sdpa)
    amp: str = "bf16"               # none | bf16 | fp16
    compile: bool = True            # torch.compile (graceful fallback)
    accum: int = 1                  # gradient accumulation micro-steps

    @classmethod
    def baseline(cls) -> "OptFlags":
        return cls(vectorize_data=False, precompute_data=False, precompute_codes=False,
                   fast_ema=False, fast_mask=False, channels_last=False, fused_optim=False,
                   sdpa=False, precompute_mask=False, amp="none", compile=False, accum=1)

    @classmethod
    def optimized(cls, **kw) -> "OptFlags":
        return cls(**kw)


# ======================================================================================
# VQ-VAE (image 32x32->G=16, video 32x32->G=8)
# ======================================================================================


def _conv(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.GroupNorm(8, o), nn.GELU())


class VQVAE(nn.Module):
    def __init__(self, ch=3, sz=32, G=16, D=128, K=512, fast_ema=False):
        super().__init__()
        self.CH, self.SZ, self.G, self.D, self.K = ch, sz, G, D, K
        self.fast_ema = fast_ema
        nd = int(round(math.log2(sz // G)))
        enc = [nn.Conv2d(ch, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU()]
        for _ in range(nd - 1):
            enc += [nn.Conv2d(128, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU()]
        enc += [nn.Conv2d(128, D, 1)]
        self.enc = nn.Sequential(*enc)
        dec = [_conv(D, 128), _conv(128, 128)]
        for _ in range(nd):
            dec += [nn.Upsample(scale_factor=2), _conv(128, 128)]
        dec += [nn.Conv2d(128, ch, 3, 1, 1)]
        self.dec = nn.Sequential(*dec)
        self.codebook = nn.Embedding(K, D)
        self.codebook.weight.data = F.normalize(self.codebook.weight.data, dim=-1)
        self.register_buffer("ema_n", torch.zeros(K))
        self.register_buffer("ema_w", self.codebook.weight.data.clone())

    def encode(self, x):
        z = self.enc(x).permute(0, 2, 3, 1).reshape(-1, self.D)
        zn = F.normalize(z, dim=-1)
        idx = (zn @ F.normalize(self.codebook.weight, dim=-1).t()).argmax(1)
        return idx, z

    def to_map(self, flat):
        return flat.reshape(-1, self.G, self.G, self.D).permute(0, 3, 1, 2)

    def decode(self, idx):
        return self.dec(self.to_map(self.codebook(idx)))

    def forward(self, x):
        idx, z = self.encode(x)
        zq = self.codebook(idx)
        rec_x = self.dec(self.to_map(z + (zq - z).detach()))
        commit = F.mse_loss(zq.detach().float(), z.float())
        return rec_x, commit, idx, z, zq

    @torch.no_grad()
    def ema(self, zn, idx, decay=0.99):
        zn = zn.float()
        if self.fast_ema:
            n = torch.bincount(idx, minlength=self.K).to(self.ema_n.dtype)
            self.ema_n.mul_(decay).add_(n, alpha=1 - decay)
            acc = torch.zeros(self.K, self.D, device=zn.device, dtype=self.ema_w.dtype)
            acc.index_add_(0, idx, zn)
            self.ema_w.mul_(decay).add_(acc, alpha=1 - decay)
        else:
            oh = F.one_hot(idx, self.K).float()
            n = oh.sum(0)
            self.ema_n.mul_(decay).add_(n, alpha=1 - decay)
            self.ema_w.mul_(decay).add_(oh.t() @ zn, alpha=1 - decay)
        w = F.normalize(self.ema_w / (self.ema_n[:, None] + 1e-8), dim=-1)
        dead = (n == 0).nonzero().squeeze(1)
        if dead.numel() > 0:
            rid = torch.randint(0, zn.shape[0], (dead.numel(),), device=zn.device)
            w[dead] = F.normalize(zn[rid], dim=-1)
            self.ema_n[dead] = 1.0
            self.ema_w[dead] = w[dead]
        self.codebook.weight.data.copy_(w)


# ======================================================================================
# transformer over codes
# ======================================================================================


class SDPABlock(nn.Module):
    """Pre-norm transformer block using ``F.scaled_dot_product_attention``.

    ``is_causal=True`` needs no mask tensor at all; ``attn_mask`` is only used to
    demonstrate the cached-vs-rebuilt mask difference in the A/B.
    """

    def __init__(self, d, nh, dropout=0.1, mlp_ratio=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(),
                                 nn.Linear(mlp_ratio * d, d))
        self.drop, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.nh, self.dh = nh, d // nh

    def forward(self, x, attn_mask=None, is_causal=False):
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, L, 3, self.nh, self.dh).permute(2, 0, 3, 1, 4)
        if attn_mask is not None and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(q.dtype)          # keep dtype aligned under autocast
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal,
            dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, L, D)))
        x = x + self.drop2(self.mlp(self.norm2(x)))
        return x


class TXRef(nn.Module):
    """Baseline: ``nn.TransformerEncoder`` + mask rebuilt every forward."""

    def __init__(self, K=IMAGE_K, LSUM=TX_LSUM, NC=TX_NC, d=384, nl=6, nh=6):
        super().__init__()
        self.K, self.LSUM = K, LSUM
        self.tok, self.lev = nn.Embedding(K + 1, d), nn.Embedding(len(TX_SCALES), d)
        self.pos, self.cls = nn.Embedding(LSUM + 1, d), nn.Embedding(NC, d)
        layer = nn.TransformerEncoderLayer(d, nh, 4 * d, batch_first=True, norm_first=True,
                                           dropout=0.1, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, nl)
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, K)

    def forward(self, codes, cls, lev, pos1, cache, use_cache):
        B, L = codes.shape
        ce = self.tok(codes) + self.lev(lev)[None, :L] + self.pos(pos1)[None, :L]
        cl = (self.tok.weight[self.K] + self.pos.weight[0] + self.cls(cls)).unsqueeze(1)
        x = torch.cat([cl, ce], 1)
        T = L + 1
        mask = cache.get(T, codes.device, x.dtype) if use_cache else \
            torch.triu(torch.full((T, T), float("-inf"), device=codes.device, dtype=x.dtype), 1)
        return self.head(self.ln(self.blocks(x, mask=mask)))


class TXFast(nn.Module):
    """Optimised: same embeddings as :class:`TXRef` but attention runs through
    ``SDPABlock`` -- with ``mask_mode="causal"`` the additive mask is *not built at all*
    (``is_causal=True``), and there is no ``nn.TransformerEncoder`` wrapper overhead."""

    def __init__(self, K=IMAGE_K, LSUM=TX_LSUM, NC=TX_NC, d=384, nl=6, nh=6,
                 mask_mode="causal", cache=None):
        super().__init__()
        self.K, self.LSUM, self.mask_mode = K, LSUM, mask_mode
        self.cache = cache or ou.CausalMaskCache()
        self.tok, self.lev = nn.Embedding(K + 1, d), nn.Embedding(len(TX_SCALES), d)
        self.pos, self.cls = nn.Embedding(LSUM + 1, d), nn.Embedding(NC, d)
        lev = torch.cat([torch.full((s * s,), k) for k, s in enumerate(TX_SCALES)]).long()
        self.register_buffer("LEV", lev, persistent=False)
        self.register_buffer("POS", torch.arange(LSUM + 1), persistent=False)
        self.blocks = nn.ModuleList([SDPABlock(d, nh, 0.1) for _ in range(nl)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, K)

    def forward(self, codes, cls):
        B, L = codes.shape
        ce = (self.tok(codes) + self.lev(self.LEV[:L])[None]
              + self.pos(self.POS[1:L + 1])[None])
        cl = (self.tok.weight[self.K] + self.pos.weight[0] + self.cls(cls)).unsqueeze(1)
        x = torch.cat([cl, ce], 1)
        T = L + 1
        if self.mask_mode == "causal":
            for b in self.blocks:
                x = b(x, is_causal=True)
        else:
            mask = (self.cache.get(T, codes.device, x.dtype) if self.mask_mode == "cached"
                    else torch.triu(torch.full((T, T), float("-inf"),
                                               device=codes.device, dtype=x.dtype), 1))
            for b in self.blocks:
                x = b(x, attn_mask=mask)
        return self.head(self.ln(x))


# ======================================================================================
# masked diffusion (MDLM) over codes
# ======================================================================================


class MDLMRef(nn.Module):
    """Baseline: ``nn.TransformerEncoder`` (bidirectional, no mask)."""

    def __init__(self, K, L, T, G, NC=10, D=320, NH=8, NL=5):
        super().__init__()
        self.K, self.L = K, L
        self.tok, self.lev = nn.Embedding(K + 1, D), nn.Embedding(T, D)
        self.pos, self.cls = nn.Embedding(L + 1, D), nn.Embedding(NC, D)
        self.temb = nn.Sequential(nn.Linear(1, D), nn.GELU(), nn.Linear(D, D))
        layer = nn.TransformerEncoderLayer(D, NH, 4 * D, batch_first=True, norm_first=True,
                                           dropout=0.1, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, NL)
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, K)
        self.register_buffer("LEV", torch.arange(T).repeat_interleave(G * G), persistent=False)
        self.register_buffer("POSV", torch.arange(L + 1), persistent=False)

    def forward(self, codes, cls, t):
        ce = (self.tok(codes) + self.lev(self.LEV)[None] + self.pos(self.POSV[1:])[None]
              + self.temb(t.view(-1, 1)).unsqueeze(1))
        cl = (self.tok.weight[self.K] + self.pos.weight[0] + self.cls(cls)).unsqueeze(1)
        x = torch.cat([cl, ce], 1)
        return self.head(self.ln(self.blocks(x)[:, 1:]))


class MDLMFast(nn.Module):
    """Optimised: identical embeddings, attention through ``SDPABlock`` (no mask tensor)."""

    def __init__(self, K, L, T, G, NC=10, D=320, NH=8, NL=5, use_mask=False):
        super().__init__()
        self.K, self.L = K, L
        self.tok, self.lev = nn.Embedding(K + 1, D), nn.Embedding(T, D)
        self.pos, self.cls = nn.Embedding(L + 1, D), nn.Embedding(NC, D)
        self.temb = nn.Sequential(nn.Linear(1, D), nn.GELU(), nn.Linear(D, D))
        self.register_buffer("LEV", torch.arange(T).repeat_interleave(G * G), persistent=False)
        self.register_buffer("POSV", torch.arange(L + 1), persistent=False)
        self.blocks = nn.ModuleList([SDPABlock(D, NH, 0.1) for _ in range(NL)])
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, K)

    def forward(self, codes, cls, t):
        ce = (self.tok(codes) + self.lev(self.LEV)[None] + self.pos(self.POSV[1:])[None]
              + self.temb(t.view(-1, 1)).unsqueeze(1))
        cl = (self.tok.weight[self.K] + self.pos.weight[0] + self.cls(cls)).unsqueeze(1)
        x = torch.cat([cl, ce], 1)
        for b in self.blocks:
            x = b(x, is_causal=False)
        return self.head(self.ln(x[:, 1:]))


# ======================================================================================
# helpers
# ======================================================================================


def to_scales(idx, G, scales, K):
    m = idx.reshape(-1, G, G).float()
    return [F.adaptive_avg_pool2d(m[:, None], s).reshape(idx.shape[0], -1).round().long()
            for s in scales]


def freeze_vq(vq: VQVAE) -> VQVAE:
    for p in vq.parameters():
        p.requires_grad_(False)
    return vq.eval()


@torch.no_grad()
def encode_codes(vq: VQVAE, x: torch.Tensor, chunk: int = 256):
    """``(N,CH,SZ,SZ) -> (N, G*G)`` int64 codes -- ALWAYS 2-D.

    ROOT CAUSE of the ``[4096]`` broadcast crash: :meth:`VQVAE.encode` returns *flat*
    indices ``(B*G*G,)`` (that is what the straight-through trainer consumes), so the
    original helper cached a 1-D tensor.  Consumers that then did
    ``rand(codes.shape).lt_(t[:, None])`` hit ``[B*G^2]`` vs ``[B*G^2, 1]`` ->
    ``[B*G^2, B*G^2]``.  We reshape here, once, so every consumer is guaranteed 2-D.
    """
    G2 = int(vq.G) * int(vq.G)
    outs = []
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        idx = vq.encode(xb)[0]
        outs.append(idx.reshape(xb.shape[0], G2))       # flat (b*G^2,) -> (b, G^2)
    codes = torch.cat(outs, 0)
    assert codes.dim() == 2, \
        "encode_codes must return (N, G*G); got %s" % (tuple(codes.shape),)
    return codes


def ensure_codes(codes: torch.Tensor, batch: int, L: int, where: str) -> torch.Tensor:
    """Guarantee a 2-D ``(batch, L)`` code tensor, or raise a *clear* error.

    The only legitimate 1-D case is a contiguous flat batch of ``batch*L`` codes (the
    legacy shape of ``encode_codes``); it is reshaped.  Anything else is a bug, not a
    shape to guess at -- so we fail loudly with the offending shape instead of letting
    numpy-style broadcasting silently explode to ``[batch*L, batch*L]``.
    """
    if codes.dim() == 1 and codes.numel() == batch * L:
        codes = codes.reshape(batch, L)
    if codes.dim() != 2 or codes.shape[0] != batch or codes.shape[1] != L:
        raise RuntimeError(
            "%s: expected codes (%d,%d) or flat (%d,), got %s"
            % (where, batch, L, batch * L, tuple(codes.shape)))
    return codes


# ======================================================================================
# trainers
# ======================================================================================


class BaseTrainer:
    name = "base"

    def __init__(self, device, flags: OptFlags, prof: dict):
        self.flags = flags
        self.device = device
        self.prof = prof

    def step(self) -> float:
        raise NotImplementedError

    def params(self):
        return [p for p in self._module().parameters() if p.requires_grad]

    def _module(self):
        raise NotImplementedError


# ----------------------------- VQ-VAE train step -------------------------------------


class VQTrainer(BaseTrainer):
    """VQ-VAE step for the image (``vq``) and video (``vqv``) pipelines.

    The image baseline mirrors ``image_color.py`` (data is a pre-loaded tensor, the step
    is encoder+decoder+EMA).  The video baseline mirrors ``video_mdlm.py`` where the step
    *also* builds a batch with the per-sample ``frames_batch`` Python loop.
    """

    def __init__(self, device, flags, prof, data="image", seed=0):
        super().__init__(device, flags, prof)
        self.name = "vq" if data == "image" else "vqv"
        self.data = data
        if data == "image":
            self.G, self.batch = IMAGE_G, prof["vq_batch"]
            self.src = ProcImageSource(n=prof["n_data"], SZ=32, device=device, seed=seed)
        else:
            self.G, self.batch = VIDEO_G, prof["vvq_batch"]
            self.src = VideoSource(n=prof["nv"], T=VIDEO_T, SZ=32, device=device, seed=seed)
        self.vq = VQVAE(ch=3, sz=32, G=self.G, D=(IMAGE_D if data == "image" else VIDEO_D),
                        K=(IMAGE_K if data == "image" else VIDEO_K),
                        fast_ema=flags.fast_ema).to(device)
        if flags.channels_last:
            self.vq = ou.to_channels_last(self.vq)
        self.opt = ou.make_adamw(self.params(), 3e-4, fused=flags.fused_optim)
        self.amp = ou.AMP(flags.amp, device)
        # dataset: images are (like the original) pre-built; video baseline keeps the loop
        self.pre = None
        if data == "image":
            self.pre = self.src.prebuild(dtype=torch.float32)     # == CIFAR tensor X
        elif flags.precompute_data:
            self.pre = self.src.prebuild(dtype=torch.uint8)
        self.vq = ou.maybe_compile(self.vq, flags.compile,
                                   sample_args=(self._dummy(),))
        self.cache = ou.CausalMaskCache()

    def _module(self):
        return self.vq

    def params(self):
        # the codebook is written by the EMA update, not by the optimizer (matches the
        # original scripts, which exclude names starting with "codebook").
        return [p for n, p in self.vq.named_parameters()
                if not n.startswith("codebook") and p.requires_grad]

    def _dummy(self):
        return torch.randn(self.batch, 3, 32, 32, device=self.device)

    def _get_x(self):
        if self.data == "image":
            b = torch.randint(0, self.pre.shape[0], (self.batch,), device=self.device)
            x = self.pre[b]
        else:
            idx = torch.randint(0, self.src.Y.numel(), (self.batch,), device=self.device)
            ts = torch.randint(0, VIDEO_T, (self.batch,), device=self.device)
            if self.pre is not None:                       # pre-built uint8 store
                x = self.pre[idx, ts]
                x = x.float().div_(255.0)
            elif self.flags.vectorize_data:
                x = self.src.frames_vec(idx, ts)
            else:
                x = self.src.frames_ref(idx, ts)
        x = ou.cl(x) if self.flags.channels_last else x
        assert x.dim() == 4, "vq/_get_x: expected (B,CH,SZ,SZ), got %s" % (tuple(x.shape),)
        return x

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        accum, recs = max(1, self.flags.accum), []
        for _ in range(accum):
            with self.amp.ctx():
                x = self._get_x()
                rec_x, commit, idx, z, zq = self.vq(x)
                rec = F.mse_loss(rec_x.float(), x)
                loss = (rec + 0.25 * commit.float()) / accum
            if self.amp.scaler is not None:
                self.amp.scaler.scale(loss).backward()
            else:
                loss.backward()
            self.vq.ema(F.normalize(z.float(), dim=-1), idx)
            recs.append(float(rec.detach()))
        if self.amp.scaler is not None:
            self.amp.scaler.step(self.opt)
            self.amp.scaler.update()
        else:
            self.opt.step()
        return sum(recs) / len(recs)


# --------------------------- transformer over codes ----------------------------------


class TXTrainer(BaseTrainer):
    """``image_color.py`` stage 2: causal transformer over pre-computed VQ codes."""

    name = "tx"

    def __init__(self, device, flags, prof, seed=0):
        super().__init__(device, flags, prof)
        K, LSUM, NC = IMAGE_K, TX_LSUM, TX_NC
        txc = prof["tx"]
        self.K, self.LSUM, self.N, self.batch = K, LSUM, prof["n_data"], prof["tx_batch"]
        self.lev = torch.cat([torch.full((s * s,), k)
                              for k, s in enumerate(TX_SCALES)]).long().to(device)
        self.pos1 = torch.arange(1, LSUM + 1, device=device)
        # mode: causal (SDPA is_causal, no mask) | cached | rebuild
        self.mode = "causal" if flags.sdpa else ("cached" if flags.precompute_mask else "rebuild")
        self.cache = _NoCache() if self.mode == "rebuild" else ou.CausalMaskCache()
        if self.mode == "causal":
            self.net = TXFast(K, LSUM, NC, d=txc["d"], nl=txc["nl"], nh=txc["nh"],
                              mask_mode="causal").to(device)
        else:
            self.net = TXRef(K, LSUM, NC, d=txc["d"], nl=txc["nl"], nh=txc["nh"]).to(device)
        # frozen VQ -> codes (identical for baseline and optimised: image_color does this
        # once already, so it is NOT part of the measured step).
        vq = freeze_vq(VQVAE(ch=3, sz=32, G=IMAGE_G, D=IMAGE_D, K=K, fast_ema=True).to(device))
        src = ProcImageSource(n=prof["n_data"], SZ=32, device=device, seed=seed)
        X = src.prebuild(dtype=torch.float32)
        idx_all = encode_codes(vq, X)
        self.seq_all = torch.cat(to_scales(idx_all, IMAGE_G, TX_SCALES, K), 1)   # (N,341)
        assert self.seq_all.dim() == 2 and self.seq_all.shape[1] == LSUM, \
            "tx/seq_all: expected (%d,%d), got %s" % (self.N, LSUM, tuple(self.seq_all.shape))
        self.Y = torch.randint(0, NC, (self.N,), device=device)
        self.opt = ou.make_adamw(self.params(), 3e-4, 0.01, fused=flags.fused_optim)
        self.amp = ou.AMP(flags.amp, device)
        self.net = ou.maybe_compile(self.net, flags.compile,
                                    sample_args=(self.seq_all[:2, :-1], self.Y[:2]))

    def _module(self):
        return self.net

    def _fwd(self, tgt, y):
        if self.mode == "causal":
            return self.net(tgt[:, :-1], y)
        return self.net(tgt[:, :-1], y, self.lev, self.pos1, self.cache,
                        self.mode == "cached")

    def step(self):
        last = [None]

        def micro():
            b = torch.randint(0, self.N, (self.batch,), device=self.device)
            tgt = ensure_codes(self.seq_all[b], self.batch, self.LSUM, "tx/seq_all")
            y = self.Y[b]
            logits = self._fwd(tgt, y)
            loss = F.cross_entropy(logits.reshape(-1, self.K), tgt.reshape(-1))
            last[0] = float(loss.detach())
            return loss

        self.amp.optimize(self.opt, self.params(),
                          [micro for _ in range(max(1, self.flags.accum))], clip=1.0)
        return last[0]


class _NoCache:
    def get(self, T, device, dtype=torch.float32):
        return torch.triu(torch.full((T, T), float("-inf"), device=device, dtype=dtype), 1)


# ------------------------------ MDLM over codes ---------------------------------------


class MDLMTrainer(BaseTrainer):
    """``video_mdlm.py``: masked diffusion over the video codes."""

    name = "mdlmv"

    def __init__(self, device, flags, prof, seed=0):
        super().__init__(device, flags, prof)
        K, G, T = VIDEO_K, VIDEO_G, VIDEO_T
        self.K, self.L, self.MASK = K, T * G * G, K
        self.batch = prof["mdlm_batch"]
        vq = freeze_vq(VQVAE(ch=3, sz=32, G=G, D=VIDEO_D, K=K, fast_ema=True).to(device))
        src = VideoSource(n=prof["nv"], T=T, SZ=32, device=device, seed=seed)
        vid = src.video_vec(torch.arange(src.Y.numel(), device=device))   # (n,T,3,32,32)
        self.seq_all = encode_codes(vq, vid.reshape(-1, 3, 32, 32)).reshape(-1, self.L)
        assert self.seq_all.dim() == 2 and self.seq_all.shape[1] == self.L, \
            "mdlmv/seq_all: expected (*,%d), got %s" % (self.L, tuple(self.seq_all.shape))
        self.Y = src.Y
        mdlm = prof["mdlm"]
        cls = MDLMRef if not flags.sdpa else MDLMFast
        self.net = cls(K, self.L, T, G, D=mdlm["D"], NH=mdlm["NH"], NL=mdlm["NL"]).to(device)
        self.opt = ou.make_adamw(self.params(), 3e-4, 0.01, fused=flags.fused_optim)
        self.amp = ou.AMP(flags.amp, device)
        self.net = ou.maybe_compile(self.net, flags.compile,
                                    sample_args=(self.seq_all[:2], self.Y[:2], torch.rand(2, device=device)))

    def _module(self):
        return self.net

    def step(self):
        last = [None]

        def micro():
            b = torch.randint(0, self.seq_all.shape[0], (self.batch,), device=self.device)
            codes = ensure_codes(self.seq_all[b], self.batch, self.L, "mdlmv/seq_all")
            y = self.Y[b]
            t = torch.rand(codes.shape[0], device=self.device)
            if self.flags.fast_mask:
                m = torch.rand(codes.shape, device=self.device) < t[:, None]
                z = codes.masked_fill(m, self.MASK)
            else:
                m = torch.rand_like(codes.float()) < t[:, None]
                z = torch.where(m, torch.full_like(codes, self.MASK), codes)
            logits = self.net(z, y, t)
            ce = F.cross_entropy(logits.reshape(-1, self.K), codes.reshape(-1),
                                 reduction="none").reshape_as(codes)
            w = (1.0 / (1.0 - t)).clamp(max=50.0)[:, None]
            loss = (w * ce * m).sum() / m.sum().clamp(min=1)
            last[0] = float(loss.detach())
            return loss

        self.amp.optimize(self.opt, self.params(),
                          [micro for _ in range(max(1, self.flags.accum))], clip=1.0)
        return last[0]


class MDLMCodesTrainer(BaseTrainer):
    """``train_mdlm_codes.py``: MDLM over codes of a frozen tokenizer.

    Baseline re-encodes the batch every step inside the training loop; optimised reads
    pre-computed codes (``prep_codes.py`` / ``NCMPairsCodes`` already establishes this is
    lossless: teacher forcing is deterministic).
    """

    name = "mdlmc"

    def __init__(self, device, flags, prof, seed=0):
        super().__init__(device, flags, prof)
        K, G = IMAGE_K, IMAGE_G
        self.K, self.L, self.MASK = K, G * G, K
        self.batch = prof["mdln_batch"]
        self.vq = freeze_vq(VQVAE(ch=3, sz=32, G=G, D=IMAGE_D, K=K, fast_ema=True).to(device))
        self.src = ProcImageSource(n=prof["n_data"], SZ=32, device=device, seed=seed)
        X = self.src.prebuild(dtype=torch.float32)
        self.X = X
        self.codes_all = encode_codes(self.vq, X)          # (N, G*G) -- 2-D by construction
        assert self.codes_all.dim() == 2 and self.codes_all.shape == (X.shape[0], self.L), \
            "mdlmc/codes_all: expected (%d,%d), got %s" % (X.shape[0], self.L,
                                                           tuple(self.codes_all.shape))
        self.Y = torch.randint(0, 10, (X.shape[0],), device=device)
        D = prof["mdlm"]["D"]
        NH = prof["mdlm"]["NH"]
        NL = prof["mdlm"]["NL"]
        # a 2D "code" MDLM: (B, G*G) bidirectional, pre-folded pos buffer.
        # T=1, G=G makes T*G*G == L so the level buffer is all-zeros (correct: no levels).
        self.net = MDLMFast(K, self.L, 1, G, NC=10, D=D, NH=NH, NL=NL).to(device)
        self.opt = ou.make_adamw(self.params(), 3e-4, 0.01, fused=flags.fused_optim)
        self.amp = ou.AMP(flags.amp, device)
        self.net = ou.maybe_compile(self.net, flags.compile,
                                    sample_args=(self.codes_all[:2], self.Y[:2], torch.rand(2, device=device)))

    def _module(self):
        return self.net

    def step(self):
        last = [None]
        b = torch.randint(0, self.X.shape[0], (self.batch,), device=self.device)
        y = self.Y[b]

        def micro():
            if self.flags.precompute_codes:
                codes = ensure_codes(self.codes_all[b], self.batch, self.L, "mdlmc/codes_all")
            else:                                             # re-encode every step (original)
                with torch.no_grad():
                    codes = ensure_codes(encode_codes(self.vq, self.X[b]),
                                         self.batch, self.L, "mdlmc/re-encode")
            t = torch.rand(codes.shape[0], device=self.device)
            if self.flags.fast_mask:
                m = torch.rand(codes.shape, device=self.device) < t[:, None]
                z = codes.masked_fill(m, self.MASK)
            else:
                m = torch.rand_like(codes.float()) < t[:, None]
                z = torch.where(m, torch.full_like(codes, self.MASK), codes)
            logits = self.net(z, y, t)
            ce = F.cross_entropy(logits.reshape(-1, self.K), codes.reshape(-1),
                                 reduction="none").reshape_as(codes)
            w = (1.0 / (1.0 - t)).clamp(max=50.0)[:, None]
            loss = (w * ce * m).sum() / m.sum().clamp(min=1)
            last[0] = float(loss.detach())
            return loss

        self.amp.optimize(self.opt, self.params(), [micro], clip=1.0)
        return last[0]


COMPONENTS = {
    "vq": lambda dev, fl, pr: VQTrainer(dev, fl, pr, data="image"),
    "vqv": lambda dev, fl, pr: VQTrainer(dev, fl, pr, data="video"),
    "tx": lambda dev, fl, pr: TXTrainer(dev, fl, pr),
    "mdlmv": lambda dev, fl, pr: MDLMTrainer(dev, fl, pr),
    "mdlmc": lambda dev, fl, pr: MDLMCodesTrainer(dev, fl, pr),
}


def build(component: str, device="cuda", flags: OptFlags | None = None, profile="gpu"):
    prof = PROFILES[profile]
    return COMPONENTS[component](device, flags or OptFlags.optimized(), prof)


# ======================================================================================
# CLI: run the optimised loop for real (deliverable demo)
# ======================================================================================


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", default="all",
                    choices=["all"] + sorted(COMPONENTS))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--profile", default="gpu" if torch.cuda.is_available() else "cpu",
                    choices=sorted(PROFILES))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0, help="override batch for all components")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--amp", default="bf16", choices=["none", "bf16", "fp16"])
    ap.add_argument("--big-batch", action="store_true",
                    help="also report throughput at 4x batch (grad-scaled)")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args(argv)

    ou.setup_backend(a.device, threads=a.threads or None)
    comps = sorted(COMPONENTS) if a.component == "all" else [a.component]
    for c in comps:
        flags = OptFlags.optimized(amp=a.amp, compile=not a.no_compile, accum=a.accum)
        t = build(c, a.device, flags, a.profile)
        if a.batch:
            t.batch = a.batch
        for _ in range(3):                       # warmup (JIT/compile/alloc)
            t.step()
        ou.sync(a.device)
        t0 = time.perf_counter()
        for _ in range(a.steps):
            loss = t.step()
        ou.sync(a.device)
        dt = time.perf_counter() - t0
        print("[%s] %d steps in %.1fs -> %.2f step/s   loss=%.4f   (amp=%s, compile=%s)"
              % (c, a.steps, dt, a.steps / dt, loss, a.amp, not a.no_compile), flush=True)
        if a.big_batch:
            # throughput view: 4x batch (compensation is via --accum in the real run)
            t.batch = int(t.batch) * 4
            for _ in range(3):
                t.step()
            ou.sync(a.device)
            t0 = time.perf_counter()
            for _ in range(a.steps):
                t.step()
            ou.sync(a.device)
            dt = time.perf_counter() - t0
            print("   [%s] batch %d: %.2f step/s -> %.1f samples/s"
                  % (c, t.batch, a.steps / dt, a.steps * t.batch / dt), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
