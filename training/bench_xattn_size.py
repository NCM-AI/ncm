"""Bench de ESCALA do exp22 (xattn alinhado): mede CE, step/s, samp/s e VRAM para
uma combinacao --d/--nl/--nh/--tc_nl/--bs. Reusa dados/warm/loss do trainer.

  HF_TOKEN=... python -u exp/bench_xattn_size.py --d 1280 --nl 20 --tc_nl 20 --bs 8 --iters 5
"""
import argparse
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")

import torch                                   # noqa: E402
from huggingface_hub import hf_hub_download    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("HF_TOKEN", "")   # exp6_text_xattn le no import
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp6_text_xattn as E6                                  # noqa: E402
from exp22_train_xattn_aligned_400m import (                  # noqa: E402
    K, LSUM, PURE, SCALES, load_data, maybe_compile, partial_warm)
from infer_opt import TX                                      # noqa: E402

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--nl", type=int, default=16)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--compile", default="default",
                    choices=["off", "default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--fused", type=int, nargs="?", const=1, default=1)
    ap.add_argument("--warm", default="ckpt/hirespar_512_landpure.pt")
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    a = ap.parse_args()

    tok = os.environ["HF_TOKEN"]
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    codes, toks = load_data(tok, a.cache_dir)

    net = TX(K, SCALES, LSUM, d=a.d, nl=a.nl, nh=a.nh)
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl)
    n_tx = sum(p.numel() for p in net.parameters())
    n_tc = sum(p.numel() for p in tc.parameters())
    print("PARAMS tx %.2fM tc %.2fM total %.2fM"
          % (n_tx / 1e6, n_tc / 1e6, (n_tx + n_tc) / 1e6), flush=True)
    sd = torch.load(hf_hub_download(PURE, a.warm, repo_type="dataset", token=tok),
                    map_location="cpu", weights_only=False)
    c, t, s = partial_warm(net, tc, sd)
    print("WARM slice %d/%d copiados %d pulados" % (c, t, s), flush=True)
    net.to(DEV).train()
    tc.to(DEV).train()

    ps = list(net.parameters()) + list(tc.parameters())
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                            fused=bool(a.fused))
    fn, how = maybe_compile(E6.loss_fn, a.compile)
    print("COMPILE", how, "bs", a.bs, flush=True)

    g = torch.Generator().manual_seed(1)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    loss = None
    for i in range(a.iters + 1):           # 1 de warmup (compile)
        idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
        x = torch.from_numpy(codes[idx]).long().to(DEV)
        tk = torch.from_numpy(toks[idx]).bfloat16().to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fn(net, tc, x, tk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        if i == 0:
            torch.cuda.synchronize()
            print("WARMUP %.1fs" % (time.time() - t0), flush=True)
            t0 = time.time()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / a.iters
    print("RESULT d=%d nl=%d nh=%d tc_nl=%d bs=%d ce=%.4f step_s=%.3f samp_s=%.1f "
          "peakGB=%.1f reservedGB=%.1f"
          % (a.d, a.nl, a.nh, a.tc_nl, a.bs, float(loss), dt, a.bs / dt,
             torch.cuda.max_memory_allocated() / 1e9,
             torch.cuda.max_memory_reserved() / 1e9), flush=True)


if __name__ == "__main__":
    main()
