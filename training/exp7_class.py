"""TEXT v4 — CONDIÇÃO POR CLASSE DE CENA (7 rótulos limpos: praia/montanha/...).
Warm do text2; CLS recebe o embedding pooled da CLASSE (não o caption ruidoso)."""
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
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"


def logits(net, x, text):
    base = (net.tok.weight[K] + net.pos.weight[0])[None]
    cls = (base + net.text_proj(text))[:, None, :]
    B = x.shape[0]
    h = net.ln(encode_prefix_lm(net, cls, 1))
    outs = [net.head(h)[:, 0:1]]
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
    ap.add_argument("--shards", type=int, default=17)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="hirespar_512_class.pt")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--warm", default="ckpt/hirespar_512_text2.pt")
    a = ap.parse_args()

    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    net.text_proj = nn.Linear(512, 1024)
    nn.init.normal_(net.text_proj.weight, std=1e-3)
    nn.init.zeros_(net.text_proj.bias)
    sd = torch.load(hf_hub_download(PURE, a.warm, repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(DEV).train()
    print("warm", a.warm, "step", sd.get("step"), flush=True)

    labels = np.load(hf_hub_download(TEXT, "class.npy", repo_type="dataset", token=TOK))
    pooled = np.load(hf_hub_download(TEXT, "class_pooled.npy", repo_type="dataset", token=TOK)).astype(np.float32)
    codes = []
    for i in range(a.shards):
        codes.append(np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % i,
                                              repo_type="dataset", token=TOK)))
    codes = np.concatenate(codes, 0)
    texts = pooled[labels]
    print("codes", codes.shape, "labels", np.bincount(labels, minlength=7).tolist(), flush=True)
    tr_c, tr_t = codes[:-2000], texts[:-2000]

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    fn = loss_fn
    if a.compile:
        try:
            fn = torch.compile(loss_fn, mode="default", dynamic=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fn(net, torch.from_numpy(tr_c[:a.bs]).long().to(DEV),
                   torch.from_numpy(tr_t[:a.bs]).to(DEV))
            print("COMPILE ok", flush=True)
        except Exception as e:
            print("COMPILE falhou (%s) -> eager" % str(e)[:100], flush=True)
            fn = loss_fn
    api = HfApi(token=TOK)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = np.random.randint(0, len(tr_c), a.bs)
        x = torch.from_numpy(tr_c[idx]).long().to(DEV)
        t = torch.from_numpy(tr_t[idx]).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fn(net, x, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print("step %d ce %.4f %.2f step/s" % (step, float(loss), step / (time.time() - t0)),
                  flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"tx": net.state_dict(), "step": step, "text": True, "classes": True}, a.out)
            try:
                api.upload_file(path_or_fileobj=a.out, path_in_repo="ckpt/" + os.path.basename(a.out),
                                repo_id=PURE, repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:80], flush=True)
            print("SAVED", a.out, step, flush=True)
    print("EXP7_DONE", flush=True)


if __name__ == "__main__":
    main()
