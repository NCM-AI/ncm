"""Vectorised, pre-computable data sources.

The single biggest *pure-Python* cost in the video pipeline is ``frames_batch``: it
loops ``for b in range(n)`` and, per sample, converts tensors to ``int`` and does a
28x28 slice-assign.  ``video_batch`` calls that ``T=16`` times, so one 128-sample video
batch costs ``16 * 128 = 2048`` Python iterations *per training step* -- all of it
recomputing a purely deterministic function of (digit, class, t).

Two levels of fix, both implemented here:

1. ``*_vec``  -- remove the per-sample loop entirely with ``scatter_`` on flat indices.
                 (No Python loop at all; indexing/broadcast only.)
2. ``prebuild`` -- since the function is deterministic, materialise the whole dataset
                 ONCE into a single uint8 tensor and ``index_select`` from it.  uint8
                 keeps it 4x smaller than fp32 (12k videos * 16 frames * 3*32*32 =
                 589 MB instead of 2.36 GB) and the cast back to fp32 is a cheap
                 memory-bound op compared with the encoder forward.

For images the procedural generator in ``image_hires.py`` is already vectorised over the
batch, so the win there is only ``prebuild`` (generate once, not every step) plus
hoisting the constant ``_y/_x`` grids.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ======================================================================================
# video: coloured, class-dependently moving MNIST digits
# ======================================================================================


class VideoSource:
    """Same geometry/colours as ``train/video_mdlm.py`` but with vectorised builders."""

    def __init__(self, n: int = 4096, T: int = 16, SZ: int = 32, CH: int = 3,
                 device: str = "cpu", seed: int = 0):
        self.T, self.SZ, self.CH, self.dev = T, SZ, CH, device
        g = torch.Generator(device="cpu").manual_seed(seed)
        # deterministic stand-in for MNIST: 28x28 "digit-like" blobs in [0,1]
        base = torch.rand(n, 1, 28, 28, generator=g)
        base = (base > 0.5).float() * (0.3 + 0.7 * torch.rand(n, 1, 28, 28, generator=g))
        self.DGT = base.to(device)                                  # (n,1,28,28)
        self.Y = torch.randint(0, 10, (n,), generator=g).to(device)  # (n,)
        self.PAL = torch.tensor(
            [[0.95, 0.25, 0.25], [0.25, 0.85, 0.30], [0.25, 0.45, 0.95], [0.95, 0.85, 0.20],
             [0.90, 0.40, 0.90], [0.20, 0.85, 0.85], [0.95, 0.55, 0.15], [0.60, 0.35, 0.90],
             [0.95, 0.95, 0.95], [0.45, 0.85, 0.55]], device=device)
        self.H0 = torch.tensor([1 + (c % 3) for c in range(10)], device=device)
        self.W0 = torch.tensor([1 + ((c // 3) % 2) for c in range(10)], device=device)
        self.VH = torch.tensor([0.18 * (1 if c % 2 == 0 else -1) for c in range(10)], device=device)
        self.VW = torch.tensor([0.18 * (1 if c % 3 == 0 else -1) for c in range(10)], device=device)
        self._ar28 = torch.arange(28, device=device)

    # ---- reference: per-sample Python loop (what video_mdlm.py does today) --------
    def frames_ref(self, idxs: torch.Tensor, ts: torch.Tensor | None = None):
        n = idxs.shape[0]
        cl = self.Y[idxs]
        d = self.DGT[idxs]
        col = self.PAL[cl].view(n, 3, 1, 1)
        if ts is None:
            ts = torch.randint(0, self.T, (n,), device=self.dev)
        out = torch.zeros(n, self.CH, self.SZ, self.SZ, device=self.dev)
        for b in range(n):
            h = int((self.H0[cl[b]] + self.VH[cl[b]] * float(ts[b])).clamp(0, 4).round())
            w = int((self.W0[cl[b]] + self.VW[cl[b]] * float(ts[b])).clamp(0, 4).round())
            out[b, :, h:h + 28, w:w + 28] = d[b] * col[b]
        return out

    def video_ref(self, idxs: torch.Tensor):
        n = idxs.shape[0]
        return torch.stack(
            [self.frames_ref(idxs, torch.full((n,), t, device=self.dev, dtype=torch.long))
             for t in range(self.T)], 1)

    # ---- vectorised: zero per-sample Python loop ---------------------------------
    def _hw(self, cl: torch.Tensor, ts: torch.Tensor):
        h = (self.H0[cl] + self.VH[cl] * ts.float()).clamp(0, 4).round().long()
        w = (self.W0[cl] + self.VW[cl] * ts.float()).clamp(0, 4).round().long()
        return h, w

    def frames_vec(self, idxs: torch.Tensor, ts: torch.Tensor | None = None):
        n = idxs.shape[0]
        cl = self.Y[idxs]
        d = self.DGT[idxs].reshape(n, 784)                 # (n,784)
        col = self.PAL[cl]                                 # (n,3)
        if ts is None:
            ts = torch.randint(0, self.T, (n,), device=self.dev)
        h, w = self._hw(cl, ts)
        rr = h[:, None, None] + self._ar28[None, :, None]   # (n,28,1)
        cc = w[:, None, None] + self._ar28[None, None, :]   # (n,1,28)
        dst = (rr * self.SZ + cc).reshape(n, 784)           # (n,784) flat targets
        out = torch.empty(n, self.CH, self.SZ * self.SZ, device=self.dev, dtype=d.dtype)
        out.zero_()
        vals = d.unsqueeze(1) * col.unsqueeze(2)            # (n,3,784)
        out.scatter_(2, dst[:, None, :].expand(n, self.CH, 784), vals)
        return out.reshape(n, self.CH, self.SZ, self.SZ)

    def video_vec(self, idxs: torch.Tensor):
        """(n,) -> (n,T,CH,SZ,SZ) in ONE fused scatter (vs T stack calls)."""
        n = idxs.shape[0]
        cl = self.Y[idxs]
        d = self.DGT[idxs].reshape(n, 784)
        col = self.PAL[cl]                                 # (n,3)
        ts = torch.arange(self.T, device=self.dev).float()  # (T,)
        h = (self.H0[cl][:, None] + self.VH[cl][:, None] * ts[None]).clamp(0, 4).round().long()
        w = (self.W0[cl][:, None] + self.VW[cl][:, None] * ts[None]).clamp(0, 4).round().long()
        ar = self._ar28
        rr = h[:, :, None, None] + ar[None, None, :, None]  # (n,T,28,1)
        cc = w[:, :, None, None] + ar[None, None, None, :]  # (n,T,1,28)
        dst = (rr * self.SZ + cc).reshape(n, self.T, 784)
        out = torch.empty(n, self.T, self.CH, self.SZ * self.SZ, device=self.dev, dtype=d.dtype)
        out.zero_()
        vals = d[:, None, None, :] * col[:, None, :, None]  # (n,1,3,784)
        out.scatter_(3, dst[:, :, None, :].expand(n, self.T, self.CH, 784),
                     vals.expand(n, self.T, self.CH, 784))
        return out.reshape(n, self.T, self.CH, self.SZ, self.SZ)

    # ---- pre-build the dataset once ---------------------------------------------
    def prebuild(self, n: int | None = None, dtype: torch.dtype = torch.uint8, chunk: int = 256):
        n = n or self.Y.numel()
        idx = torch.arange(n, device=self.dev)
        outs = []
        for s in range(0, n, chunk):
            v = self.video_vec(idx[s:s + chunk])
            outs.append((v * 255.0).round().to(torch.uint8) if dtype == torch.uint8
                        else v.to(dtype))
        return torch.cat(outs, 0)

    @staticmethod
    def from_pre(store: torch.Tensor, b: torch.Tensor):
        x = store[b]
        return x.float().div_(255.0) if store.dtype == torch.uint8 else x.float()


# ======================================================================================
# image: procedural gradient + shapes (same recipe as image_hires.py)
# ======================================================================================


class ProcImageSource:
    """``gen_images`` from ``image_hires.py`` -- already vectorised over the batch, so
    the only structural win is generating once (``prebuild``) and hoisting ``_y/_x``."""

    def __init__(self, n: int = 4096, SZ: int = 32, CH: int = 3, NS: int = 4,
                 device: str = "cpu", seed: int = 0):
        self.SZ, self.CH, self.NS, self.dev = SZ, CH, NS, device
        self.n = n
        self._y = torch.linspace(0, 1, SZ, device=device).view(1, SZ, 1)
        self._x = torch.linspace(0, 1, SZ, device=device).view(1, 1, SZ)
        self._g = torch.Generator(device="cpu").manual_seed(seed)
        self._rng_dev = device

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self._g, device="cpu").to(self.dev)

    def gen(self, n: int):
        c0 = self._rand(n, self.CH, 1, 1)
        c1 = self._rand(n, self.CH, 1, 1)
        img = c0 + (c1 - c0) * (0.5 * (self._y + self._x))
        for _ in range(self.NS):
            cy = 0.15 + 0.7 * self._rand(n, 1, 1)
            cx = 0.15 + 0.7 * self._rand(n, 1, 1)
            col = self._rand(n, self.CH, 1, 1)
            if float(self._rand(1).item()) < 0.5:
                r = 0.05 + 0.35 * self._rand(n, 1, 1)
                d2 = (self._y - cy) ** 2 + (self._x - cx) ** 2
                m = (d2 < r ** 2).float().unsqueeze(1)
            else:
                h = 0.05 + 0.30 * self._rand(n, 1, 1)
                w = 0.05 + 0.30 * self._rand(n, 1, 1)
                m = (((self._y - cy).abs() < h / 2) &
                     ((self._x - cx).abs() < w / 2)).float().unsqueeze(1)
            img = img * (1 - m) + col * m
        return img.clamp(0, 1)

    def prebuild(self, dtype: torch.dtype = torch.uint8, chunk: int = 512):
        outs = []
        for s in range(0, self.n, chunk):
            v = self.gen(min(chunk, self.n - s))
            outs.append((v * 255.0).round().to(torch.uint8) if dtype == torch.uint8 else v.to(dtype))
        return torch.cat(outs, 0)

    @staticmethod
    def from_pre(store: torch.Tensor, b: torch.Tensor):
        x = store[b]
        return x.float().div_(255.0) if store.dtype == torch.uint8 else x.float()