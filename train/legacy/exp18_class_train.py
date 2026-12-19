"""Treina o modelo de CLASSE em CÓDIGOS ALINHADOS (14k) e mede aderência com o probe.
Se a hipótese estiver certa (o bug era alinhamento), a aderência sobe de 0.156 para perto
do teto 0.436.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp7_class as E7          # noqa: E402
import exp7_sample as S          # noqa: E402
from infer_opt import K_HIRES, TX  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
NAMES = S.NAMES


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


def cb_embed(cb, codes, bs=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(codes), bs):
            z = cb(torch.from_numpy(codes[i:i + bs][:, -4096:]).long().to(DEV))
            out.append(z.reshape(-1, 64, 64, z.shape[-1]).permute(0, 3, 1, 2).float())
    return torch.cat(out, 0)


def train_probe(cb, codes, y, nval=2000, epochs=30):
    ctr, cva = codes[:-nval], codes[-nval:]
    ytr = torch.from_numpy(y[:-nval].astype(np.int64)).to(DEV)
    yva = torch.from_numpy(y[-nval:].astype(np.int64)).to(DEV)
    ztr, zva = cb_embed(cb, ctr), cb_embed(cb, cva)
    net = CodeCNN(ztr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ztr))
        for i in range(0, len(perm), 128):
            j = perm[i:i + 128].to(DEV)
            opt.zero_grad()
            loss = F.cross_entropy(net(ztr[j]), ytr[j])
            loss.backward()
            opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        acc = float((net(zva).argmax(1) == yva).float().mean())
    print("PROBE real val top1 %.3f (teto)" % acc, flush=True)
    return net, acc


@torch.no_grad()
def classify(net, cb, codes, bs=64):
    out = []
    for i in range(0, len(codes), bs):
        out.append(net(cb_embed(cb, codes[i:i + bs])).argmax(1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    ap.add_argument("--pdrop", type=float, default=0.1)
    ap.add_argument("--out", default="hirespar_512_class_aligned.pt")
    a = ap.parse_args()

    if not os.path.exists("/marimo/aligned_codes.npy"):
        import shutil
        shutil.copy(hf_hub_download(TEXT, "aligned/codes_14k.npy", repo_type="dataset", token=TOK),
                    "/marimo/aligned_codes.npy")
        shutil.copy(hf_hub_download(TEXT, "aligned/labels_14k.npy", repo_type="dataset", token=TOK),
                    "/marimo/codec_labels.npy")
    codes = np.load("/marimo/aligned_codes.npy")
    y = np.load("/marimo/codec_labels.npy")
    nval = 2000
    tr_c = codes[:-nval]
    print("aligned", codes.shape, "labels", np.bincount(y, minlength=7).tolist(), flush=True)

    class_pooled = torch.from_numpy(
        np.load(hf_hub_download(TEXT, "class_pooled.npy", repo_type="dataset", token=TOK))
        .astype(np.float32)).to(DEV)
    vq = torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt", repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)["vq"]
    cb = nn.Embedding(256, 64).to(DEV)
    cb.load_state_dict({"weight": vq["codebook.weight"]})

    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    net.text_proj = nn.Linear(512, 1024)
    sd = torch.load(hf_hub_download(PURE, a.warm,
                                    repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(DEV).train()
    print("warm step", sd.get("step"), flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    api = HfApi(token=TOK)
    probe = None
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = np.random.randint(0, len(tr_c), a.bs)
        x = torch.from_numpy(tr_c[idx]).long().to(DEV)
        t = class_pooled[torch.from_numpy(y[idx].astype(np.int64)).to(DEV)]
        if a.pdrop > 0:
            drop = (torch.rand(len(t), device=DEV) < a.pdrop)[:, None]
            t = torch.where(drop, torch.zeros_like(t), t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = E7.loss_fn(net, x, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print("step %d ce %.4f %.2f step/s" % (step, float(loss),
                                                   step / (time.time() - t0)), flush=True)
        if step % 1000 == 0 or step == a.steps:
            torch.save({"tx": net.state_dict(), "step": step, "text": True, "classes": True,
                        "aligned": True}, "/marimo/" + a.out)
            try:
                api.upload_file(path_or_fileobj="/marimo/" + a.out,
                                path_in_repo="ckpt/" + a.out, repo_id=PURE, repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:80], flush=True)
            print("SAVED", a.out, step, flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            try:
                if probe is None:
                    probe, _ = train_probe(cb, codes, y)
                net.eval()
                accs, allp, allt = [], [], []
                for k in range(7):
                    te = class_pooled[k:k + 1].repeat(20, 1)
                    gc = S.gen(net, te, temp=0.7).cpu().numpy()
                    pr = classify(probe, cb, gc).cpu()
                    allp.append(pr)
                    allt.append(torch.full((20,), k, dtype=torch.long))
                    accs.append(float((pr == k).float().mean()))
                net.train()
                allp = torch.cat(allp)
                allt = torch.cat(allt)
                gen_acc = float((allp == allt).float().mean())
                print("EVAL step %d ADERENCIA gerado-probe %.3f  por classe %s" % (
                    step, gen_acc, ["%.2f" % x for x in accs]), flush=True)
            except Exception as e:
                print("EVAL_ERR", str(e)[:150], flush=True)
    print("ALIGNED_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
