"""TEXT CONDITIONING v2: tokens de texto no PREFIXO (T=8) + CLS.
Reusa os 170k embeddings (pooled repetido + posição aprendida). Warm do text@6k."""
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
sys.path.insert(0, ROOT)
from infer_opt import K_HIRES, TX, cfg_for                     # noqa: E402
from par_train_fast import encode_prefix_lm                    # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
T = int(os.environ.get("T", "8"))
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"


def prefix0(net, text):
    tt = net.text_proj(text)[:, None, :] + net.text_pos[None, :, :]
    base = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(text.shape[0], 1, -1)
    return torch.cat([tt, base], 1)                       # B, T+1, d


def logits(net, x, text):
    B = x.shape[0]
    pre0 = prefix0(net, text)
    h = encode_prefix_lm(net, pre0, T + 1)
    outs = [net.head(h[:, -1])[:, None, :]]
    prefix = pre0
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
        h = encode_prefix_lm(net, torch.cat([prefix, q], 1), P)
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
    ap.add_argument("--shards", type=int, default=17)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="hirespar_512_prefix.pt")
    ap.add_argument("--save-every", type=int, default=500)
    a = ap.parse_args()

    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    net.text_proj = nn.Linear(512, 1024)
    net.text_pos = nn.Parameter(torch.zeros(T, 1024))
    ck = torch.load(hf_hub_download(PURE, "ckpt/hirespar_512_text.pt",
                                    repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)
    miss, unexp = net.load_state_dict(ck["tx"], strict=False)
    print("warm text step", ck.get("step"), "missing", len(miss), flush=True)
    net.to(DEV).train()

    codes, texts = [], []
    for i in range(a.shards):
        codes.append(np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % i,
                                             repo_type="dataset", token=TOK)))
        texts.append(np.load(hf_hub_download(TEXT, "text/part_%05d.npy" % i,
                                             repo_type="dataset", token=TOK)))
    codes = np.concatenate(codes, 0)
    texts = np.concatenate(texts, 0).astype(np.float32)
    n_val = 5000
    tr_c, tr_t = codes[:-n_val], texts[:-n_val]
    print("train", tr_c.shape, flush=True)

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
            print("step %d ce %.4f %.2f step/s" % (step, float(loss), step / (time.time() - t0)),
                  flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"tx": net.state_dict(), "step": step, "text": True, "prefix": T}, a.out)
            try:
                api.upload_file(path_or_fileobj=a.out, path_in_repo="ckpt/" + os.path.basename(a.out),
                                repo_id=PURE, repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:80], flush=True)
            print("SAVED", a.out, step, flush=True)
    print("EXP5_DONE", flush=True)


if __name__ == "__main__":
    main()
