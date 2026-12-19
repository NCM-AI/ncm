"""B — DECODER PERCEPTUAL (LPIPS + PatchGAN) para o upscale ficar mais nítido.

Encoder/codebook VQ congelados; só o decoder (forte) treina, em paisagens puras.
Salva hiresvq_512_perc.pt (formato do hiresvq_512_strong.pt) + avalia PSNR/LPIPS/HF
contra o strong antigo. Uso:

  HF_TOKEN=... python exp/exp3_dec_perc.py --steps 6000 --bs 8 --out hiresvq_512_perc.pt
"""
import argparse
import io
import json
import math
import os
import re
import sys
import tarfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("HIRES_DOWN", "8")
sys.path.insert(0, os.path.join(ROOT, "_opt"))
from infer_opt import VQ, cfg_for                              # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SZ, G, D, ND, K = 512, 64, 64, 3, 256
SCENE = re.compile(r"\b(landscapes?|mountains?|valley|lakes?|rivers?|beaches?|coast(line)?|"
                   r"oceans?|seas?|forests?|woods|deserts?|canyons?|cliffs?|islands?|"
                   r"glaciers?|countryside|meadows?|hills?|scenery|panorama|national park)\b", re.I)


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class StrongDec(nn.Module):
    def __init__(self, ch=160, nres=2):
        super().__init__()
        self.inp = nn.Conv2d(D, ch, 3, 1, 1)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(ND):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1),
                    nn.GroupNorm(8, ch), nn.GELU(), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


class PatchD(nn.Module):
    def __init__(self, ch=64):
        super().__init__()

        def c(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 4, s, 1), nn.LeakyReLU(0.2, True))
        self.net = nn.Sequential(c(3, ch, 2), c(ch, ch * 2, 2), c(ch * 2, ch * 4, 2),
                                 c(ch * 4, ch * 8, 2), nn.Conv2d(ch * 8, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x)


def collect(n, skip=0):
    out = []
    seen = 0
    for i in range(120):
        f = "cc12m-train-%04d.tar" % i
        try:
            p = hf_hub_download("pixparse/cc12m-wds", f, repo_type="dataset", token=TOK)
        except Exception:
            continue
        pending = None
        with tarfile.open(p, "r|") as t:
            for m in t:
                low = m.name.lower()
                if low.endswith((".jpg", ".jpeg", ".png")):
                    pending = t.extractfile(m).read()
                elif low.endswith(".json") and pending is not None:
                    try:
                        cap = json.loads(t.extractfile(m).read()).get("caption") or ""
                    except Exception:
                        cap = ""
                    if SCENE.search(cap):
                        seen += 1
                        if seen > skip:
                            try:
                                out.append(np.asarray(Image.open(io.BytesIO(pending))
                                                      .convert("RGB").resize((SZ, SZ)), np.uint8))
                            except Exception:
                                pass
                    pending = None
                    if len(out) >= n:
                        return out
        os.remove(p)
    return out


def psnr(a, b):
    return -10 * math.log10(max(((a - b) ** 2).mean().item(), 1e-10))


def hf_energy(t):
    g = t.mean(0)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n-data", type=int, default=9000)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--out", default="hiresvq_512_perc.pt")
    ap.add_argument("--save-every", type=int, default=1000)
    args = ap.parse_args()

    vq_sd = torch.load(hf_hub_download("jyrrj/ncm-checkpoints", "hiresvq_512.pt",
                                       repo_type="dataset", token=TOK),
                       map_location="cpu", weights_only=False)["vq"]
    enc = VQ(cfg_for(512)).to(DEV).eval()
    enc.load_state_dict(vq_sd)
    for p in enc.parameters():
        p.requires_grad_(False)
    cb = enc.codebook

    sdd = torch.load(hf_hub_download("jyrrj/ncm-checkpoints", "hiresvq_512_strong.pt",
                                     repo_type="dataset", token=TOK),
                     map_location="cpu", weights_only=False)
    dec = StrongDec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(DEV)
    dec.load_state_dict(sdd["dec"])
    print("strong step", sdd.get("step"), flush=True)

    import lpips
    lp = lpips.LPIPS(net="alex").to(DEV).eval()
    for p in lp.parameters():
        p.requires_grad_(False)
    disc = PatchD().to(DEV)

    print("coletando dados...", flush=True)
    imgs = collect(args.n_data + args.n_val)
    val = imgs[:args.n_val]
    tr = imgs[args.n_val:]
    print("train", len(tr), "val", len(val), flush=True)

    opt_g = torch.optim.Adam(dec.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    api = HfApi(token=TOK)

    def batch(n):
        idx = np.random.randint(0, len(tr), n)
        arr = np.stack([tr[i] for i in idx])
        return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255).to(DEV)

    t0 = time.time()
    dec.train()
    for step in range(1, args.steps + 1):
        x = batch(args.bs)
        with torch.no_grad():
            idx, _ = enc.encode(x)
            z = cb(idx).reshape(-1, G, G, D).permute(0, 3, 1, 2)
        # ---- D ----
        with torch.no_grad():
            fake = dec(z).detach()
        opt_d.zero_grad(set_to_none=True)
        d_real = bce(disc(x), torch.ones_like(disc(x)))
        d_fake = bce(disc(fake), torch.zeros_like(disc(fake)))
        (d_real + d_fake).backward()
        opt_d.step()
        # ---- G ----
        opt_g.zero_grad(set_to_none=True)
        fake = dec(z)
        l1 = F.l1_loss(fake, x)
        pl = lp(fake * 2 - 1, x * 2 - 1).mean()
        adv = bce(disc(fake), torch.ones_like(disc(fake)))
        loss = 10 * l1 + 1.0 * pl + 0.1 * adv
        loss.backward()
        opt_g.step()
        if step % 50 == 0:
            print("step %d  l1 %.4f  lpips %.4f  adv %.3f  %.2f step/s"
                  % (step, float(l1), float(pl), float(adv), step / (time.time() - t0)), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"dec": dec.state_dict(), "dec_ch": sdd.get("dec_ch", 160),
                        "dec_nres": sdd.get("dec_nres", 2), "step": step,
                        "perceptual": True}, args.out)
            try:
                api.upload_file(path_or_fileobj=args.out,
                                path_in_repo="ckpt/" + os.path.basename(args.out),
                                repo_id="jyrrj/ncm-codes-land-pure", repo_type="dataset")
            except Exception as e:
                print("hf err", str(e)[:80], flush=True)
            # eval rapida
            dec.eval()
            with torch.no_grad():
                ps, lp_s, hfs = [], [], []
                for im in val[:24]:
                    xt = torch.from_numpy(im).permute(2, 0, 1).float().div(255)[None].to(DEV)
                    idx, _ = enc.encode(xt)
                    zt = cb(idx).reshape(1, G, G, D).permute(0, 3, 1, 2)
                    y = dec(zt).clamp(0, 1)
                    ps.append(psnr(y, xt))
                    lp_s.append(float(lp(y * 2 - 1, xt * 2 - 1)))
                    hfs.append(hf_energy(y[0]))
                print("EVAL step %d  PSNR %.2f  LPIPS %.4f  HF %.5f"
                      % (step, np.mean(ps), np.mean(lp_s), np.mean(hfs)), flush=True)
            dec.train()
    print("EXP3_DONE", flush=True)


if __name__ == "__main__":
    main()
