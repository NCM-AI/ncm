"""Trainer XLA/TPU para o 533M (xattn alinhado) — NCM.

Port do exp22_train_xattn_aligned_400m.py para TPU (torch_xla).
- Reusa load_data/partial_warm/modelo do modulo CUDA (sem CUDA no loop).
- bf16 nativo; AdamW via xm.optimizer_step; mark_step por step.
Uso: PJRT_DEVICE=TPU python exp22_train_xattn_aligned_400m_xla.py --steps 2000 --bs 2
"""
import argparse
import os
import sys
import time

os.environ.setdefault("PJRT_DEVICE", "TPU")

import numpy as np                      # noqa: E402
import torch                            # noqa: E402
import torch_xla.core.xla_model as xm   # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)

import exp6_text_xattn as E6                       # noqa: E402
import exp22_train_xattn_aligned_400m as C         # noqa: E402
from infer_opt import K_HIRES, TX                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=1280)
    ap.add_argument("--nl", type=int, default=20)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--tc_nl", type=int, default=20)
    ap.add_argument("--resume-hf", default="diloco/zo400m_s2/r005_avg.pt")
    ap.add_argument("--out", default="xattn_tpu_400m.pt")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--scale-weight", default="sqrt")
    ap.add_argument("--text-drop", type=float, default=0.1)
    ap.add_argument("--cache-dir", default="/kaggle/working/cache")
    ap.add_argument("--save-dir", default="/kaggle/working/out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tok = os.environ["HF_TOKEN"]
    dev = xm.xla_device()
    print("XLA device:", dev, "torch", torch.__version__, flush=True)

    codes, toks = C.load_data(tok, a.cache_dir, 0, ("aligned",), "aligned")
    print("data", codes.shape, toks.shape, flush=True)

    net = TX(K_HIRES, C.SCALES, C.LSUM, d=a.d, nl=a.nl, nh=a.nh)
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl)
    p = hf_hub_download(C.PURE, a.resume_hf, repo_type="dataset", token=tok)
    sd = torch.load(p, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"])
    tc.load_state_dict(sd["textcond"])
    start = int(sd.get("step", 0))
    print("resume step", start, flush=True)

    net.to(dev).to(torch.bfloat16)
    tc.to(dev).to(torch.bfloat16)
    net.train()
    tc.train()

    ps = list(net.parameters()) + list(tc.parameters())
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    api = HfApi(token=tok)
    g = torch.Generator().manual_seed(a.seed + 1)
    tw = time.time()
    size = dict(d=a.d, nl=a.nl, nh=a.nh, tc_nl=a.tc_nl)

    for step in range(start + 1, a.steps + 1):
        idx = torch.randint(0, len(codes), (a.bs,), generator=g).numpy()
        x = torch.from_numpy(codes[idx]).long().to(dev)
        tk = torch.from_numpy(toks[idx]).bfloat16().to(dev)
        if a.text_drop > 0:
            m = torch.rand(tk.shape[0], generator=g) < a.text_drop
            if m.any():
                tk = tk.clone()
                tk[m.to(dev)] = 0
        opt.zero_grad(set_to_none=True)
        loss = E6.loss_fn(net, tc, x, tk, scale_weight=a.scale_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        xm.optimizer_step(opt)
        xm.mark_step()

        if step % a.log_every == 0:
            now = time.time()
            sps = a.log_every / (now - tw)
            print("step %d ce %.4f %.2f step/s" % (step, float(loss), sps), flush=True)
            tw = now

        if step % a.save_every == 0 or step == a.steps:
            os.makedirs(a.save_dir, exist_ok=True)
            path = os.path.join(a.save_dir, a.out)
            ck = {"tx": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                  "textcond": {k: v.detach().cpu() for k, v in tc.state_dict().items()},
                  "step": step, "xattn": True, "aligned": True, **size}
            torch.save(ck, path)
            try:
                api.upload_file(path_or_fileobj=path, path_in_repo="ckpt/" + a.out,
                                repo_id=C.PURE, repo_type="dataset")
            except Exception as e:
                print("hf", str(e)[:100], flush=True)
            print("SAVED", a.out, step, flush=True)

    print("XLA_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
