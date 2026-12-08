"""TREINA CODEC VQGAN 8x (mesma taxa: 64x64 tokens) com K=1024, D=128, loss perceptual VGG.
Objetivo: preservar a CENA nos códigos (hoje o VQ K=256/D=64 leva 0.571 -> 0.26).
Salva jyrrj/ncm-codes-land-pure/vq/vq8_k1024.pt.
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from torchvision.models import VGG16_Weights, vgg16

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
REPO = "jyrrj/ncm-codes-land-pure"
OUT = "/marimo/codec_vq.pt"
PATH = "vq/vq8_k1024.pt"
SZ = 512
G = 64


def conv(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.GroupNorm(8, o), nn.GELU())


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class Enc(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.GroupNorm(8, 256), nn.GELU(),
            nn.Conv2d(256, 256, 4, 2, 1), nn.GroupNorm(8, 256), nn.GELU(),
            nn.Conv2d(256, D, 1))

    def forward(self, x):
        return self.net(x)


class Dec(nn.Module):
    def __init__(self, D, ch=256, nres=2):
        super().__init__()
        self.inp = conv(D, ch)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(3):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), conv(ch, ch), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


class VQ(nn.Module):
    def __init__(self, D=128, K=1024):
        super().__init__()
        self.D, self.K = D, K
        self.enc, self.dec = Enc(D), Dec(D)
        self.codebook = nn.Embedding(K, D)
        nn.init.normal_(self.codebook.weight, std=0.02)
        self.register_buffer("ema_n", torch.zeros(K))
        self.register_buffer("ema_w", self.codebook.weight.data.clone())

    def encode(self, x):
        z = self.enc(x).permute(0, 2, 3, 1).reshape(-1, self.D)
        zn = F.normalize(z, dim=-1)
        idx = (zn @ F.normalize(self.codebook.weight, dim=-1).t()).argmax(1)
        return idx, z, zn

    @torch.no_grad()
    def ema(self, zn, idx, decay=0.99):
        zn = zn.float()
        n = torch.bincount(idx, minlength=self.K).to(self.ema_n.dtype)
        self.ema_n.mul_(decay).add_(n, alpha=1 - decay)
        acc = torch.zeros(self.K, self.D, device=zn.device, dtype=self.ema_w.dtype)
        acc.index_add_(0, idx, zn)
        self.ema_w.mul_(decay).add_(acc, alpha=1 - decay)
        w = F.normalize(self.ema_w / (self.ema_n[:, None] + 1e-8), dim=-1)
        dead = (n == 0).nonzero().squeeze(1)
        if dead.numel() > 0:
            rid = torch.randint(0, zn.shape[0], (dead.numel(),), device=zn.device)
            w[dead] = F.normalize(zn[rid], dim=-1)
            self.ema_n[dead] = 1.0
            self.ema_w[dead] = w[dead]
        self.codebook.weight.data.copy_(w)

    def forward(self, x):
        idx, z, zn = self.encode(x)
        zq = self.codebook(idx)
        zq = z + (zq - z).detach()
        B = x.shape[0]
        rec = self.dec(zq.reshape(B, G, G, self.D).permute(0, 3, 1, 2))
        commit = F.mse_loss(self.codebook(idx).detach().float(), z.float())
        return rec, commit, idx, zn


class VGGPerc(nn.Module):
    def __init__(self):
        super().__init__()
        f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in f.parameters():
            p.requires_grad_(False)
        self.f = f
        self.idx = {3, 8, 15}

    def forward(self, a, b):
        mean = torch.tensor([0.485, 0.456, 0.406], device=a.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=a.device).view(1, 3, 1, 1)
        a = (a - mean) / std
        b = (b - mean) / std
        loss = 0.0
        x, y = a, b
        for i, layer in enumerate(self.f):
            x = layer(x)
            y = layer(y)
            if i in self.idx:
                loss = loss + F.l1_loss(x, y)
        return loss


def psnr(a, b):
    mse = F.mse_loss(a.float(), b.float())
    return float(10 * math.log10(1.0 / max(float(mse), 1e-8)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    data = np.load("/marimo/codec_data.npy", mmap_mode="r")
    labels = np.load("/marimo/codec_labels.npy")
    n = len(labels)
    nval = 2000
    print("data", data.shape, "labels", np.bincount(labels, minlength=7).tolist(), flush=True)

    vq = VQ(128, 1024).to(DEV)
    perc = VGGPerc().to(DEV)
    start = 0
    if a.resume:
        try:
            pth = hf_hub_download(REPO, PATH, repo_type="dataset", token=TOK)
            sd = torch.load(pth, map_location="cpu", weights_only=False)
            vq.load_state_dict(sd["vq"])
            start = int(sd.get("step", 0))
            print("RESUME", start, flush=True)
        except Exception as e:
            print("novo", str(e)[:80], flush=True)

    opt = torch.optim.AdamW(vq.parameters(), lr=a.lr, betas=(0.5, 0.9), weight_decay=0.0)
    api = HfApi(token=TOK)
    tr = np.arange(0, n - nval)
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        idx = np.random.choice(tr, a.bs, replace=False)
        x = torch.from_numpy(np.asarray(data[idx])).to(DEV).float().div_(255.0)
        x = x.permute(0, 3, 1, 2).contiguous()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, commit, cidx, zn = vq(x)
            l1 = F.l1_loss(rec.float(), x)
            r2 = F.interpolate(rec.float(), size=256, mode="bilinear")
            x2 = F.interpolate(x, size=256, mode="bilinear")
            lp = perc(r2, x2)
            loss = l1 + 0.5 * lp + 0.25 * commit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vq.parameters(), 1.0)
        opt.step()
        vq.ema(zn, cidx)
        if step % 50 == 0:
            print("step %d loss %.4f l1 %.4f perc %.3f psnr %.2f %.2f step/s" % (
                step, float(loss), float(l1), float(lp), psnr(rec.float(), x),
                step / (time.time() - t0)), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"vq": vq.state_dict(), "step": step, "K": 1024, "D": 128,
                        "ch": 256, "sz": SZ, "g": G}, OUT)
            try:
                api.upload_file(path_or_fileobj=OUT, path_in_repo=PATH, repo_id=REPO,
                                repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:80], flush=True)
            print("SAVED", step, flush=True)
    print("CODEC_DONE", flush=True)


if __name__ == "__main__":
    main()
