"""exp22 xattn-aligned: FP8 (torchao) test harness.

Mede: CE (eval, batch fixo) bf16 vs FP8, e step/s + samples/s em bs 32/48/64.
Arquitetura/loss/dados identicos; so os nn.Linear grandes viram Float8Linear.
"""
import copy
import json
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp6_text_xattn as E6  # noqa
from infer_opt import K_HIRES, TX  # noqa

DEV = "cuda"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
CKPT = "/marimo/hirespar_512_xattn_aligned_40k.pt"
if not os.path.exists(CKPT):
    import glob
    cand = glob.glob("/root/.cache/huggingface/hub/datasets--jyrrj--ncm-codes-land-pure/"
                     "snapshots/*/ckpt/hirespar_512_xattn_aligned_40k.pt")
    if cand:
        CKPT = cand[0]
    else:
        from huggingface_hub import hf_hub_download
        CKPT = hf_hub_download("jyrrj/ncm-codes-land-pure",
                               "ckpt/hirespar_512_xattn_aligned_40k.pt",
                               repo_type="dataset", token=os.environ["HF_TOKEN"])


def build():
    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    tc = E6.TextCond()
    tc.load_state_dict(sd["textcond"])
    net.to(DEV).train(); tc.to(DEV).train()
    return net, tc, sd.get("step")


def batch(codes, toks, idx):
    return (torch.from_numpy(codes[idx]).long().to(DEV, non_blocking=True),
            torch.from_numpy(toks[idx]).bfloat16().to(DEV, non_blocking=True))


def ce_eval(net, tc, x, tk):
    net.eval(); tc.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        v = float(E6.loss_fn(net, tc, x[:8].contiguous(), tk[:8].contiguous()))
    net.train(); tc.train()
    torch.cuda.empty_cache()
    return v


def run(net, tc, codes, toks, bs, iters=5, resume=None):
    ps = list(net.parameters()) + list(tc.parameters())
    opt = torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(99)
    idxs = [torch.randint(0, len(codes), (bs,), generator=g).numpy() for _ in range(iters + 6)]
    xb, tb = batch(codes, toks, idxs[0])
    ce0 = ce_eval(net, tc, xb, tb)
    for i in range(1, 4):
        x, tk = batch(codes, toks, idxs[i])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = E6.loss_fn(net, tc, x, tk)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
    torch.cuda.synchronize()
    ts = []
    for i in range(4, 4 + iters):
        x, tk = batch(codes, toks, idxs[i])
        torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = E6.loss_fn(net, tc, x, tk)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
        torch.cuda.synchronize(); ts.append(time.time() - t0)
    med = sorted(ts)[len(ts) // 2]
    print(json.dumps(dict(bs=bs, step_s=round(med, 4), step_per_s=round(1 / med, 3),
                          samples_s=round(bs / med, 2), ce_fixed=round(ce0, 5),
                          peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
    del opt
    torch.cuda.empty_cache()


def main():
    codes = np.load("/workspace/ncm/cache/codes.npy")
    toks = np.load("/workspace/ncm/cache/toks.npy")
    net, tc, step = build()
    print("ckpt step", step, flush=True)

    # --- bf16 reference (bs16: bs32 fica no limite de VRAM deste pod) ---
    run(net, tc, codes, toks, 16, iters=3)

    # --- FP8 convert ---
    from torchao.float8 import Float8LinearConfig
    from torchao.float8.float8_linear import Float8Linear
    cfg = Float8LinearConfig.from_recipe_name("tensorwise")

    def swap(mod, prefix=""):
        for name, child in list(mod.named_children()):
            fq = prefix + name
            if isinstance(child, torch.nn.Linear) and child.in_features >= 1024 and fq != "head":
                setattr(mod, name, Float8Linear.from_float(child, cfg))
            else:
                swap(child, fq + ".")
    try:
        swap(net)
        n8 = sum(1 for m in net.modules() if isinstance(m, Float8Linear))
        print("converted %d Float8Linear" % n8, flush=True)
    except Exception as e:
        print("convert FAIL", repr(e)[:400], flush=True)
        return
    for bs in (16, 32, 48):
        try:
            run(net, tc, codes, toks, bs, iters=4)
        except Exception as e:
            print("bs%d FAIL %s" % (bs, repr(e)[:200]), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
