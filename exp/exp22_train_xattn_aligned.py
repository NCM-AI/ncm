"""Treina CROSS-ATTENTION nos 170k ALINHADOS (tokens de caption + códigos na mesma passada).
Carrega os shards `aligned/part_*_{codes,tokens}.npy` do HF. Warm do landpure.
Salva hirespar_512_xattn_aligned.pt.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import requests
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp6_text_xattn as E6          # noqa: E402
from infer_opt import K_HIRES, TX     # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES


def list_parts():
    r = requests.get("https://huggingface.co/api/datasets/%s/tree/main/aligned" % TEXT,
                     headers={"Authorization": "Bearer " + TOK}, timeout=60)
    names = [x["path"] for x in r.json()]
    codes = sorted(n for n in names if n.endswith("_codes.npy"))
    return codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    ap.add_argument("--out", default="hirespar_512_xattn_aligned.pt")
    a = ap.parse_args()

    parts = list_parts()
    if a.limit:
        parts = parts[:a.limit]
    print("parts", len(parts), flush=True)
    codes, toks = [], []
    for p in parts:
        codes.append(np.load(hf_hub_download(TEXT, p, repo_type="dataset", token=TOK)))
        q = p.replace("_codes.npy", "_tokens.npy")
        toks.append(np.load(hf_hub_download(TEXT, q, repo_type="dataset", token=TOK)))
    codes = np.concatenate(codes, 0)
    toks = np.concatenate(toks, 0)
    print("data", codes.shape, toks.shape, flush=True)

    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    sd = torch.load(hf_hub_download(PURE, a.warm, repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(DEV).train()
    tc = E6.TextCond().to(DEV).train()
    start = 0
    if "textcond" in sd:
        tc.load_state_dict(sd["textcond"])
        start = int(sd.get("step", 0))
    print("warm", a.warm, "resume step", start, flush=True)

    opt = torch.optim.AdamW(list(net.parameters()) + list(tc.parameters()),
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    api = HfApi(token=TOK)
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        idx = np.random.randint(0, len(codes), a.bs)
        x = torch.from_numpy(codes[idx]).long().to(DEV)
        tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = E6.loss_fn(net, tc, x, tk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(tc.parameters()), 1.0)
        opt.step()
        if step % 50 == 0:
            print("step %d ce %.4f %.2f step/s" % (step, float(loss),
                                                   step / (time.time() - t0)), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"tx": net.state_dict(), "textcond": tc.state_dict(),
                        "step": step, "xattn": True, "aligned": True}, "/marimo/" + a.out)
            try:
                api.upload_file(path_or_fileobj="/marimo/" + a.out,
                                path_in_repo="ckpt/" + a.out, repo_id=PURE, repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:80], flush=True)
            print("SAVED", a.out, step, flush=True)
    print("XATTN_ALIGNED_DONE", flush=True)


if __name__ == "__main__":
    main()
