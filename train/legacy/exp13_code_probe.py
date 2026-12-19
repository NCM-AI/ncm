"""Os CÓDIGOS carregam a cena? Classificador treinado DIRETO nos códigos (sem decoder).
- Se acurácia val ~0.5 -> códigos têm a informação; o DECODER é o gargalo.
- Se ~0.2 -> os códigos já perderam a cena; precisa CODEC de taxa maior.
Teto esperado ~0.57 (concordância caption x imagem original). Acaso 0.143.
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

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
NAMES = ["landscape", "mountain", "beach", "forest", "lake", "desert", "field"]


class CodeCNN(nn.Module):
    def __init__(self, d=64, nc=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(d, 128, 3, 2, 1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.GroupNorm(8, 256), nn.GELU(),
            nn.Conv2d(256, 256, 3, 2, 1), nn.GroupNorm(8, 256), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, nc))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()

    vq = torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt", repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)["vq"]
    cb = nn.Embedding(256, 64).to(DEV)
    cb.load_state_dict({"weight": vq["codebook.weight"]})
    for p in cb.parameters():
        p.requires_grad_(False)

    codes = np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % a.shard,
                                    repo_type="dataset", token=TOK))
    labels = np.load(hf_hub_download(TEXT, "class.npy", repo_type="dataset", token=TOK))
    off = a.shard * 10000
    y = labels[off:off + len(codes)].astype(np.int64)
    print("codes", codes.shape, "labels", np.bincount(y, minlength=7).tolist(), flush=True)

    n = len(codes)
    rs = np.random.RandomState(0)
    perm = rs.permutation(n)
    nval = min(2000, n // 5)
    val_i, tr_i = perm[:nval], perm[nval:]

    def batch(idx):
        c = torch.from_numpy(codes[idx][:, -4096:]).long().to(DEV)
        g = cb(c).reshape(-1, 64, 64, 64).permute(0, 3, 1, 2).float()
        return g, torch.from_numpy(y[idx]).to(DEV)

    # ---- 1) sonda LINEAR no histograma de códigos (baseline barato) ----
    def counts_feat(idx):
        c = codes[idx][:, -4096:]
        out = np.zeros((len(c), 256), np.float32)
        for i in range(len(c)):
            out[i] = np.bincount(c[i], minlength=256)
        out /= out.sum(1, keepdims=True)
        return torch.from_numpy(out)
    Xtr, Xva = counts_feat(tr_i).to(DEV), counts_feat(val_i).to(DEV)
    ytr = torch.from_numpy(y[tr_i]).to(DEV)
    yva = torch.from_numpy(y[val_i]).to(DEV)
    lin = nn.Linear(256, 7).to(DEV)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(200):
        opt.zero_grad()
        loss = F.cross_entropy(lin(Xtr), ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        lin_acc = float((lin(Xva).argmax(1) == yva).float().mean())
    print("LINEAR (histograma de códigos) val top1 %.3f" % lin_acc, flush=True)

    # ---- 2) CNN nos códigos ----
    net = CodeCNN().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best = 0.0
    for ep in range(a.epochs):
        net.train()
        rs.shuffle(tr_i)
        tot = 0.0
        for i in range(0, len(tr_i), a.bs):
            g, t = batch(tr_i[i:i + a.bs])
            opt.zero_grad()
            loss = F.cross_entropy(net(g), t)
            loss.backward()
            opt.step()
            tot += float(loss) * len(t)
        sched.step()
        net.eval()
        with torch.no_grad():
            accs = []
            for i in range(0, len(val_i), 256):
                g, t = batch(val_i[i:i + 256])
                accs.append((net(g).argmax(1) == t).float().cpu())
            acc = float(torch.cat(accs).mean())
            sub = tr_i[:2000]
            taccs = []
            for i in range(0, len(sub), 256):
                g, t = batch(sub[i:i + 256])
                taccs.append((net(g).argmax(1) == t).float().cpu())
            tracc = float(torch.cat(taccs).mean())
        best = max(best, acc)
        print("ep %2d loss %.4f train %.3f val top1 %.3f" % (ep, tot / len(tr_i), tracc, acc),
              flush=True)

    print("--- chance %.3f | teto caption-imagem ~0.571 ---" % (1.0 / 7), flush=True)
    print("LINEAR (histograma) val top1 %.3f" % lin_acc, flush=True)
    print("CODE-CNN val top1 %.3f (best %.3f)" % (acc, best), flush=True)
    net.eval()
    with torch.no_grad():
        accs = []
        for i in range(0, len(val_i), 256):
            g, t = batch(val_i[i:i + 256])
            accs.append((net(g).argmax(1) == t).float().cpu())
        pred = []
        for i in range(0, len(val_i), 256):
            g, t = batch(val_i[i:i + 256])
            pred.append(net(g).argmax(1).cpu())
        pred = torch.cat(pred)
    true = torch.from_numpy(y[val_i])
    for k in range(7):
        mk = true == k
        if int(mk.sum()) > 0:
            print("  %-10s n=%3d acc %.3f" % (NAMES[k], int(mk.sum()),
                                              float((pred[mk] == k).float().mean())), flush=True)
    print("EXP13_OK", flush=True)


if __name__ == "__main__":
    main()
