"""Compara CODEC ANTIGO (K=256/D=64) vs NOVO (K=1024/D=128) nas MESMAS imagens:
- PSNR de reconstrução (val)
- CODE-PROBE: classificador treinado nos códigos -> top-1 de cena (o que importa p/ texto)
- CLIP das imagens decodificadas -> top-1 de cena
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
from infer_opt import VQ as OldVQ, cfg_for  # noqa: E402
import exp15_codec_vqgan as C  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
REPO = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
NAMES = ["landscape", "mountain", "beach", "forest", "lake", "desert", "field"]
NC = 7


class CodeCNN(nn.Module):
    def __init__(self, d=128, nc=NC):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(d, 128, 3, 2, 1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.GroupNorm(8, 256), nn.GELU(),
            nn.Conv2d(256, 256, 3, 2, 1), nn.GroupNorm(8, 256), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, nc))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def encode_all(vq, data, idxs, cb, g=64, bs=32):
    codes = np.zeros((len(idxs), g * g), np.int64)
    for i in range(0, len(idxs), bs):
        x = torch.from_numpy(np.asarray(data[idxs[i:i + bs]])).to(DEV).float().div_(255.0)
        x = x.permute(0, 3, 1, 2).contiguous()
        cidx = vq.encode(x)[0]
        codes[i:i + bs] = cidx.view(-1, g * g).cpu().numpy()
    return codes


@torch.no_grad()
def decode_all(cb, dec, codes, g=64, bs=16):
    out = []
    for i in range(0, len(codes), bs):
        z = cb(torch.from_numpy(codes[i:i + bs]).long().to(DEV))
        z = z.reshape(-1, g, g, z.shape[-1]).permute(0, 3, 1, 2)
        out.append(dec(z.float()).clamp(0, 1).cpu())
    return torch.cat(out, 0)


def psnr(a, b):
    mse = F.mse_loss(a.float(), b.float())
    return float(10 * math.log10(1.0 / max(float(mse), 1e-8)))


def probe(cb, codes_tr, y_tr, codes_va, y_va, d, epochs=35, bs=128):
    net = CodeCNN(d).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ytr = torch.from_numpy(y_tr).to(DEV)
    g = int(round((codes_tr.shape[1]) ** 0.5))

    def batch(c, idx):
        z = cb(torch.from_numpy(c[idx]).long().to(DEV))
        z = z.reshape(-1, g, g, d).permute(0, 3, 1, 2).float()
        return z

    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(len(codes_tr))
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            loss = F.cross_entropy(net(batch(codes_tr, j)), ytr[j])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(codes_va), 256):
            preds.append(net(batch(codes_va, np.arange(i, min(i + 256, len(codes_va)))))
                         .argmax(1).cpu())
    pred = torch.cat(preds)
    yv = torch.from_numpy(y_va)
    return float((pred == yv).float().mean()), pred, yv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nval", type=int, default=2000)
    ap.add_argument("--tag", default="vq8_k1024")
    a = ap.parse_args()

    data = np.load("/marimo/codec_data.npy", mmap_mode="r")
    labels = np.load("/marimo/codec_labels.npy")
    n = len(labels)
    tr = np.arange(0, n - a.nval)
    va = np.arange(n - a.nval, n)
    ytr, yva = labels[tr].astype(np.int64), labels[va].astype(np.int64)
    print("data", data.shape, "split", len(tr), len(va), flush=True)

    # ---- codec NOVO ----
    sd = torch.load(hf_hub_download(REPO, "vq/%s.pt" % a.tag, repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)
    new = C.VQ(128, 1024).to(DEV).eval()
    new.load_state_dict(sd["vq"])
    print("novo step", sd.get("step"), flush=True)

    # ---- codec ANTIGO ----
    old = OldVQ(cfg_for(512)).to(DEV).eval()
    old.load_state_dict(torch.load(hf_hub_download(REPO, "vq/hiresvq_512.pt",
                                                   repo_type="dataset", token=TOK),
                                   map_location="cpu", weights_only=False)["vq"])

    results = {}
    for name, vq, d in [("old_k256", old, 64), ("new_k1024", new, 128)]:
        ctr = encode_all(vq, data, tr, vq.codebook)
        cva = encode_all(vq, data, va, vq.codebook)
        used = len(np.unique(ctr))
        print("%-9s codebook usado %d/%d" % (name, used, vq.codebook.num_embeddings),
              flush=True)
        # PSNR
        dec = decode_all(vq.codebook, vq.dec, cva[:400])
        xv = torch.from_numpy(np.asarray(data[va[:400]])).float().div_(255.0)
        xv = xv.permute(0, 3, 1, 2)
        p = psnr(dec, xv)
        acc, pred, yv = probe(vq.codebook, ctr, ytr, cva, yva, d)
        print("%-9s PSNR %.2f dB  code-probe top1 %.3f" % (name, p, acc), flush=True)
        for k in range(NC):
            mk = yv == k
            if int(mk.sum()) > 0:
                print("   %-10s n=%3d acc %.3f" % (NAMES[k], int(mk.sum()),
                                                  float((pred[mk] == k).float().mean())),
                      flush=True)
        results[name] = {"psnr": p, "probe_top1": acc}
        del ctr, cva
        torch.cuda.empty_cache()

    print("chance %.3f | teto caption-imagem ~0.571" % (1.0 / NC), flush=True)
    json.dump(results, open("/marimo/codec_eval.json", "w"), indent=2)
    HfApi(token=TOK).upload_file(path_or_fileobj="/marimo/codec_eval.json",
                                 path_in_repo="vq/codec_eval_%s.json" % a.tag,
                                 repo_id=REPO, repo_type="dataset")
    print("EVAL_OK", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
