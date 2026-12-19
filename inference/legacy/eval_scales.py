"""Avaliacao por escala (CE e top-1) de um ckpt xattn no cache memmap.

Uso:
  HF_TOKEN=... NCM_DEV=cuda python exp/eval_scales.py --ckpt ckpt/x.pt \
      --cache-dir cache --cache-tag general --short-frac 0.5 --n 64 --bs 4 --out eval.json
Imprime CE por escala (token = pesos iguais? mostra token-mean por escala) e top-1 por escala,
para checar se o modelo aprende de TODAS as escalas (grossas e finas).
"""
import argparse
import json
import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import numpy as np
import torch
import torch.nn.functional as F

import exp6_text_xattn as E6
from exp6_sample import load_model
from infer_opt import K_HIRES, TX

SCALES = [1, 2, 4, 8, 16, 32, 64]
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s
DEV = os.environ.get("NCM_DEV", "cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--cache-tag", default="general")
    ap.add_argument("--short-frac", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--text-drop", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="eval_scales.json")
    a = ap.parse_args()

    codes = np.load(os.path.join(a.cache_dir, "codes_%s.npy" % a.cache_tag), mmap_mode="r")
    toks = np.load(os.path.join(a.cache_dir, "toks_%s.npy" % a.cache_tag), mmap_mode="r")
    spath = os.path.join(a.cache_dir, "toks_s_%s.npy" % a.cache_tag)
    toks_s = np.load(spath, mmap_mode="r") if os.path.exists(spath) else None
    net, tc, step = load_model(a.ckpt)
    log(f"ckpt step {step} model d? params {sum(p.numel() for p in net.parameters())+sum(p.numel() for p in tc.parameters()):,}")
    g = np.random.default_rng(a.seed)
    idx_all = g.choice(len(codes), size=min(a.n, len(codes)), replace=False)
    ce_sum = np.zeros(len(SCALES))
    ce_tok = np.zeros(len(SCALES))
    cnt = np.zeros(len(SCALES))
    top1 = np.zeros(len(SCALES))
    tot_tok = 0
    for bi in range(0, len(idx_all), a.bs):
        idx = idx_all[bi:bi + a.bs]
        x = torch.from_numpy(codes[idx]).long().to(DEV)
        tt = toks[idx].copy()
        if toks_s is not None and a.short_frac > 0:
            ms = g.random(len(idx)) < a.short_frac
            if ms.any():
                tt[ms] = toks_s[idx[ms]]
        tk = torch.from_numpy(tt).bfloat16().to(DEV)
        if a.text_drop > 0 and g.random() < a.text_drop:
            tk = torch.zeros_like(tk)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            outs = E6.logits(net, tc, x, tk)
        B = x.shape[0]
        o = 0
        for si, (lg, s) in enumerate(zip(outs, SCALES)):
            n = s * s
            tgt = x[:, o:o + n].reshape(-1)
            ce = F.cross_entropy(lg.reshape(-1, K_HIRES).float(), tgt, reduction="sum")
            pred = lg.reshape(-1, K_HIRES).argmax(-1).reshape(-1)
            top1[si] += float((pred == tgt).float().sum())
            ce_sum[si] += float(ce)
            ce_tok[si] += float(ce)
            cnt[si] += B * n
            tot_tok += B * n
            o += n
    res = {"step": step, "n": int(len(idx_all)), "short_frac": a.short_frac,
           "scales": {}, "ce_equal_weight": 0.0}
    eq = 0.0
    for si, s in enumerate(SCALES):
        cei = ce_sum[si] / max(1.0, cnt[si])
        t1 = top1[si] / max(1.0, cnt[si])
        res["scales"][str(s)] = {"ce": round(cei, 4), "top1": round(t1, 5), "tok": int(cnt[si])}
        eq += cei
    res["ce_equal_weight"] = round(eq / len(SCALES), 4)
    res["ce_token_weight"] = round(float(ce_sum.sum() / max(1, tot_tok)), 4)
    print(json.dumps(res, indent=1), flush=True)
    open(a.out, "w").write(json.dumps(res, indent=1))
    print("SAVED", a.out, flush=True)


def log(*a):
    print(*a, flush=True)


if __name__ == "__main__":
    main()
