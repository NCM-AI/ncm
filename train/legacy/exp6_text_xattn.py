"""TEXT v3 — CROSS-ATTENTION com os 16 tokens do CLIP (por camada).
Warm do hirespar_512_landpure.pt; salva hirespar_512_xattn.pt."""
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
from par_train_fast import _ln, _sdpa                          # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
NT = 16
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"


class XAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.0)

    def forward(self, x, kv):
        return x + self.ca(self.norm(x), kv, kv, need_weights=False)[0]


class TextCond(nn.Module):
    def __init__(self, d=1024, nh=16, nl=16, nt=NT):
        super().__init__()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Parameter(torch.zeros(nt, d))
        self.xa = nn.ModuleList([XAttn(d, nh) for _ in range(nl)])

    def kv(self, tok):
        return self.proj(tok.float()) + self.pos[None]


def encode_prefix_xattn(net, x, P, kv, xa):
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    for i, layer in enumerate(layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = xa[i](x, kv)
        h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
        x = x + h
    return x


def logits(net, tc, x, tok):
    kv = tc.kv(tok)
    B = x.shape[0]
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    h = encode_prefix_xattn(net, cls, 1, kv, tc.xa)
    outs = [net.head(net.ln(h))[:, 0:1]]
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
        h = encode_prefix_xattn(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        outs.append(net.head(net.ln(h))[:, P:])
    return outs


def loss_fn(net, tc, x, tok, scale_weight="token"):
    outs = logits(net, tc, x, tok)
    B = x.shape[0]
    per = []
    o = 0
    for lg, s in zip(outs, SCALES):
        n = s * s
        ce = F.cross_entropy(lg.reshape(-1, K), x[:, o:o + n].reshape(-1), reduction="sum")
        per.append((ce, n))
        o += n
    if scale_weight == "token":
        return sum(ce for ce, _ in per) / (B * LSUM)
    # peso igual (ou sqrt) por escala -> dá gradiente ao LAYOUT (escalas grossas)
    total = 0.0
    wsum = 0.0
    for i, (ce, n) in enumerate(per):
        mean_ce = ce / (B * n)
        # equal: cada escala pesa igual | sqrt: contribuicao por escala ~ sqrt(n_s)
        w = 1.0 if scale_weight == "equal" else (n ** 0.5)
        total = total + w * mean_ce
        wsum += w
    return total / wsum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="hirespar_512_xattn.pt")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--warm", default="hirespar_512_xattn.pt")
    a = ap.parse_args()

    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    sd = torch.load(hf_hub_download(PURE, "ckpt/hirespar_512_landpure.pt",
                                    repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(DEV).train()
    tc = TextCond().to(DEV)
    if a.warm and os.path.exists(a.warm):
        sd2 = torch.load(a.warm, map_location="cpu", weights_only=False)
        net.load_state_dict(sd2["tx"], strict=False)
        tc.load_state_dict(sd2["textcond"])
        print("RESUME xattn step", sd2.get("step"), flush=True)
    print("base step", sd.get("step"), "shards", a.shards, flush=True)

    codes, toks = [], []
    for i in range(a.shards):
        codes.append(np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % i,
                                             repo_type="dataset", token=TOK)))
        toks.append(np.load(hf_hub_download(TEXT, "tokens/part_%05d.npy" % i,
                                            repo_type="dataset", token=TOK)))
    codes = np.concatenate(codes, 0)
    toks = np.concatenate(toks, 0).astype(np.float32)
    n_val = min(2000, len(codes) // 10)
    tr_c, tr_t = codes[:-n_val], toks[:-n_val]
    print("train", tr_c.shape, "val", n_val, flush=True)

    opt = torch.optim.AdamW(list(net.parameters()) + list(tc.parameters()),
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    api = HfApi(token=TOK)
    fn = loss_fn
    if a.compile:
        try:
            fn = torch.compile(loss_fn, mode="default", dynamic=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fn(net, tc, torch.from_numpy(tr_c[:a.bs]).long().to(DEV),
                   torch.from_numpy(tr_t[:a.bs]).bfloat16().to(DEV))
            print("COMPILE ok", flush=True)
        except Exception as e:
            print("COMPILE falhou (%s) -> eager" % str(e)[:100], flush=True)
            fn = loss_fn
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = np.random.randint(0, len(tr_c), a.bs)
        x = torch.from_numpy(tr_c[idx]).long().to(DEV)
        tk = torch.from_numpy(tr_t[idx]).bfloat16().to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fn(net, tc, x, tk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(tc.parameters()), 1.0)
        opt.step()
        if step % 50 == 0:
            print("step %d ce %.4f %.2f step/s" % (step, float(loss), step / (time.time() - t0)),
                  flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "step": step, "xattn": True}, a.out)
            try:
                api.upload_file(path_or_fileobj=a.out, path_in_repo="ckpt/" + os.path.basename(a.out),
                                repo_id=PURE, repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:80], flush=True)
            print("SAVED", a.out, step, flush=True)
    print("EXP6_DONE", flush=True)


if __name__ == "__main__":
    main()
