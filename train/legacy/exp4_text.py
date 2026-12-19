"""TREINO TEXT-CONDITIONED: embedding CLIP do texto somado ao CLS do NCM.
Warm do hirespar_512_landpure.pt; 7 passes; loss paralela. Salva hirespar_512_text.pt.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, ROOT)
from infer_opt import K_HIRES, TX, cfg_for                     # noqa: E402
from par_train_fast import encode_prefix_lm                    # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"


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
        D = 64
        self.inp = nn.Conv2d(D, ch, 3, 1, 1)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(3):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1),
                    nn.GroupNorm(8, ch), nn.GELU(), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


def cls_emb(net, text):
    base = (net.tok.weight[K] + net.pos.weight[0])[None]
    return (base + net.text_proj(text))[:, None, :]


def logits(net, x, text):
    B = x.shape[0]
    cls = cls_emb(net, text)
    outs = [net.head(net.ln(encode_prefix_lm(net, cls, 1)))[:, 0:1]]
    prefix = cls
    for si in range(1, len(SCALES)):
        off = OFFS[si]
        Ls = SCALES[si] ** 2
        prev_off = OFFS[si - 1]
        prev = SCALES[si - 1]
        ce = (net.tok(x[:, prev_off:off]) + net.lev(net.lev_table[prev_off:off])[None]
              + net.pos(net.pos_ids[prev_off + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce], 1)
        up = F.interpolate(x[:, prev_off:off].reshape(B, prev, prev).float()[:, None],
                           size=(SCALES[si], SCALES[si]), mode="nearest")[:, 0].reshape(B, -1).long()
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
        P = prefix.shape[1]
        h = net.ln(encode_prefix_lm(net, torch.cat([prefix, q], 1), P))
        outs.append(net.head(h)[:, P:])
    return outs


def loss_fn(net, x, text):
    total = 0
    o = 0
    for lg, s in zip(logits(net, x, text), SCALES):
        n = s * s
        total = total + F.cross_entropy(lg.reshape(-1, K), x[:, o:o + n].reshape(-1),
                                        reduction="sum")
        o += n
    return total / (x.shape[0] * LSUM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="hirespar_512_text.pt")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--warm", default="ckpt/hirespar_512_text.pt")
    a = ap.parse_args()

    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    net.text_proj = nn.Linear(512, 1024)
    nn.init.normal_(net.text_proj.weight, std=1e-3)
    nn.init.zeros_(net.text_proj.bias)
    sd = torch.load(hf_hub_download(PURE, a.warm, repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(DEV).train()
    print("base step", sd.get("step"), "shards", a.shards, flush=True)

    codes, texts = [], []
    for i in range(a.shards):
        codes.append(np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % i,
                                             repo_type="dataset", token=TOK)))
        texts.append(np.load(hf_hub_download(TEXT, "text/part_%05d.npy" % i,
                                             repo_type="dataset", token=TOK)))
        print("shard", i, codes[-1].shape, texts[-1].shape, flush=True)
    codes = np.concatenate(codes, 0)
    texts = np.concatenate(texts, 0).astype(np.float32)
    n_val = 5000
    tr_c, va_c = codes[:-n_val], codes[-n_val:]
    tr_t, va_t = texts[:-n_val], texts[-n_val:]
    print("train", tr_c.shape, "val", va_c.shape, flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    api = HfApi(token=TOK)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = np.random.randint(0, len(tr_c), a.bs)
        x = torch.from_numpy(tr_c[idx]).long().to(DEV)
        t = torch.from_numpy(tr_t[idx]).float().to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(net, x, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print("step %d  ce %.4f  %.2f step/s" % (step, float(loss), step / (time.time() - t0)),
                  flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"tx": net.state_dict(), "step": step, "text": True}, a.out)
            try:
                api.upload_file(path_or_fileobj=a.out, path_in_repo="ckpt/" + os.path.basename(a.out),
                                repo_id=PURE, repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:80], flush=True)
            print("SAVED", a.out, step, flush=True)
    print("EXP4_DONE", flush=True)


if __name__ == "__main__":
    main()
