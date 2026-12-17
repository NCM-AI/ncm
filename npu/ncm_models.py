"""NCM model definitions for the Qualcomm AI Hub (Hexagon NPU) port.

Copied verbatim from the production inference path (`opt/kg_cpu/run.py`,
`exp/exp6_sample.py`, `opt/infer533.py`) so the exported graphs use the exact
same weights and math as the PyTorch checkpoints.  Only the fixed-shape,
NPU-exportable wrappers are new (in `npu/export_models.py`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

K = 256
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = sum(s * s for s in SCALES)  # 5461
NT = 16
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s


def _ln(norm, x, bf16):
    if bf16:
        return norm(x)
    return norm(x.float()).to(x.dtype)


def _sdpa(q, k, v, P):
    """Prefix-LM attention: [0,P) causal, [P,L) sees everything."""
    L = q.shape[2]
    if P <= 0:
        return F.scaled_dot_product_attention(q, k, v)
    if P >= L:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y_pre = F.scaled_dot_product_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P],
                                           is_causal=True)
    y_q = F.scaled_dot_product_attention(q[:, :, P:], k, v)
    return torch.cat([y_pre, y_q], dim=2)


class TX(nn.Module):
    def __init__(self, k, scales, lsum, d=512, nl=6, nh=8):
        super().__init__()
        self.K = k
        self.lsum = lsum
        self.tok = nn.Embedding(k + 1, d)
        self.lev = nn.Embedding(len(scales), d)
        self.pos = nn.Embedding(lsum + 1, d)
        layer = nn.TransformerEncoderLayer(d, nh, 4 * d, batch_first=True, norm_first=True,
                                           dropout=0.1, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, nl)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, k)
        lev = torch.cat([torch.full((s * s,), j) for j, s in enumerate(scales)]).long()
        self.register_buffer("lev_table", lev, persistent=False)
        self.register_buffer("pos_ids", torch.arange(lsum + 1), persistent=False)


class XAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.0)

    def forward(self, x, kv):
        return x + self.ca(self.norm(x), kv, kv, need_weights=False)[0]


class TextCond(nn.Module):
    def __init__(self, d=512, nh=8, nl=6, nt=NT):
        super().__init__()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Parameter(torch.zeros(nt, d))
        self.xa = nn.ModuleList([XAttn(d, nh) for _ in range(nl)])

    def kv(self, tok):
        return self.proj(tok.float()) + self.pos[None]


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class Dec(nn.Module):
    """Production 512x512 VQ perceptual decoder (3.10 M params)."""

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


def load_small(weights_dir, device="cpu"):
    """Load config + checkpoints produced by `npu/download_weights.py`."""
    import os
    small = os.path.join(weights_dir, "ckpt", "small512.pt")
    perc = os.path.join(weights_dir, "vq", "hiresvq_512_perc.pt")
    sd = torch.load(small, map_location="cpu", weights_only=False)
    d, nl, nh = int(sd.get("d", 512)), int(sd.get("nl", 6)), int(sd.get("nh", 8))
    tcnl = int(sd.get("tc_nl", nl))
    net = TX(K, SCALES, LSUM, d=d, nl=nl, nh=nh)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(device).eval()
    tc = TextCond(d=d, nh=nh, nl=tcnl)
    tc.load_state_dict(sd["textcond"])
    tc.to(device).eval()
    dsd = torch.load(perc, map_location="cpu", weights_only=False)
    dec = Dec(dsd.get("dec_ch", 160), dsd.get("dec_nres", 2))
    dec.load_state_dict(dsd["dec"])
    dec.to(device).eval()
    meta = {"d": d, "nl": nl, "nh": nh, "tc_nl": tcnl, "step": sd.get("step"),
            "dec_ch": dsd.get("dec_ch", 160), "dec_nres": dsd.get("dec_nres", 2)}
    return net, tc, dec, meta
