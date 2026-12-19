"""TETO do pipeline: CLIP de imagens REAIS reconstruídas pelo codec VQ (D8) vs texto.

Responde a pergunta honesta: o 0.232 gerado está longe do possível, ou já é o teto
imposto pelo decoder? Se o teto for ~0.25, o gargalo é o DECODER, não o condicionamento.
"""
import argparse
import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
NAMES = ["landscape", "mountain", "beach", "forest", "lake", "desert", "field"]


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class Dec(nn.Module):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=16)
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()

    vq = torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt", repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)["vq"]
    cb = nn.Embedding(256, 64).to(DEV)
    cb.load_state_dict({"weight": vq["codebook.weight"]})
    sdd = torch.load(hf_hub_download(PURE, "vq/hiresvq_512_perc.pt", repo_type="dataset", token=TOK),
                     map_location="cpu", weights_only=False)
    dec = Dec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(DEV).eval()
    dec.load_state_dict(sdd["dec"])

    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    codes = np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % a.shard,
                                    repo_type="dataset", token=TOK))
    labels = np.load(hf_hub_download(TEXT, "class.npy", repo_type="dataset", token=TOK))
    class_pooled = torch.from_numpy(
        np.load(hf_hub_download(TEXT, "class_pooled.npy", repo_type="dataset", token=TOK))
        .astype(np.float32)).to(DEV)
    cap_pooled = torch.from_numpy(
        np.load(hf_hub_download(TEXT, "text/part_%05d.npy" % a.shard,
                                repo_type="dataset", token=TOK)).astype(np.float32)).to(DEV)

    off = a.shard * 10000
    rs = np.random.RandomState(0)
    idx = rs.choice(len(codes), a.n, replace=False)
    idx_t = torch.from_numpy(idx).to(DEV)
    lab = torch.from_numpy(labels[off + idx].astype(np.int64)).to(DEV)

    imgs = []
    with torch.no_grad():
        for i in range(0, a.n, a.bs):
            sl = idx[i:i + a.bs]
            z = cb(torch.from_numpy(codes[sl][:, -4096:]).long().to(DEV))
            z = z.reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
            imgs.append(dec(z.float()).clamp(0, 1))
    imgs = torch.cat(imgs, 0)

    feats = []
    with torch.no_grad():
        for i in range(0, a.n, a.bs):
            x = imgs[i:i + a.bs]
            inp = cp(images=[Image.fromarray((im.permute(1, 2, 0).cpu().numpy() * 255)
                                             .astype("uint8")) for im in x],
                     return_tensors="pt").to(DEV)
            feats.append(F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output),
                                     dim=-1))
    imf = torch.cat(feats, 0)

    sc_class = (imf * class_pooled[lab]).sum(-1)
    sc_cap = (imf * cap_pooled[idx_t]).sum(-1)
    perm = torch.randperm(a.n, device=DEV)
    ctrl = (imf * class_pooled[lab[perm]]).sum(-1)

    print("CEILING decoded-real vs class   %.4f" % float(sc_class.mean()), flush=True)
    print("CEILING decoded-real vs caption %.4f" % float(sc_cap.mean()), flush=True)
    print("CONTROL shuffled-class          %.4f" % float(ctrl.mean()), flush=True)
    print("GENERATED (class @ckpt)         0.2320 (medido antes)", flush=True)
    for k in range(7):
        m = (lab == k)
        if int(m.sum()) > 0:
            print("%-10s n=%3d  class %.4f" % (NAMES[k], int(m.sum()), float(sc_class[m].mean())),
                  flush=True)
    print("CEILING_OK", flush=True)


if __name__ == "__main__":
    main()
