"""A (fine-tune) — ensina o TX a preencher a escala 64 com máscara aleatória.

É a etapa que transforma o probe do `exp1_refine.py` (inference-only, máscara OOD)
em um decodificador mascarado de verdade. Continua UM modelo, não-AR, sem refiner:
o TX aprende P(código_fino | grosso, subconjunto do fino), que é o que o loop
iterativo usa em test-time.

Custo esperado: 15k passos @ bs2 ≈ 3 h numa RTX PRO 6000 (1,5 step/s).
Não faz upload; salva local. Uso:

  python exp/exp1b_finetune_mask.py \
      --seq seq_landpure.npy --ckpt hirespar_512_landpure.pt \
      --steps 15000 --bs 2 --accum 2 --lr 5e-5 \
      --out hirespar_512_landpure_mask.pt

  python exp/exp1b_finetune_mask.py --dry-run
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")

import numpy as np                                              # noqa: E402
import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
import torch.nn.functional as F                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
from infer_opt import K_HIRES, TX, cfg_for                        # noqa: E402
from exp1_refine import Refiner, K                                # noqa: E402


def load_tx(ckpt, cf, device, dry=False):
    d, nl, nh = (64, 1, 2) if dry else (1024, 16, 16)
    net = TX(K, cf["scales"], cf["lsum"], d=d, nl=nl, nh=nh)
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        txsd = ck.get("tx", ck)
        if "mask" in txsd:
            net.mask = nn.Parameter(txsd["mask"].clone())
        miss, unexp = net.load_state_dict(txsd, strict=False)
        print("ckpt %s step %s | missing %d unexpected %d"
              % (ckpt, ck.get("step"), len(miss), len(unexp)), flush=True)
    else:
        print("AVISO: %s não existe -> pesos aleatórios (só serve p/ smoke)" % ckpt,
              flush=True)
    # máscara aprendida (embedding separado; NÃO mexe no vocabulário)
    if not hasattr(net, "mask"):
        net.mask = nn.Parameter(net.tok.weight[K].detach().clone())
    net.to(device)
    return net


def masked_logits(rf, seq, off, pmin, pmax):
    """logits e alvos SÓ nas posições mascaradas (MaskGIT)."""
    B = seq.shape[0]
    coarse, fine = seq[:, :off], seq[:, off:]
    Ls = fine.shape[1]
    p = torch.rand(B, 1, device=seq.device) * (pmax - pmin) + pmin
    m = torch.rand(B, Ls, device=seq.device) < p
    m[~m.any(1), 0] = True                     # garante >=1 mascarado por imagem
    logits = rf.fine_logits(coarse, fine, m)
    return logits[m], fine[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="seq_landpure.npy")
    ap.add_argument("--ckpt", default="hirespar_512_landpure.pt")
    ap.add_argument("--out", default="hirespar_512_landpure_mask.pt")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--pmin", type=float, default=0.10, help="fração mínima mascarada")
    ap.add_argument("--pmax", type=float, default=1.00, help="fração máxima mascarada")
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dev = torch.device(args.device)
    bf16 = dev.type == "cuda"

    if args.dry_run:
        cf = {"scales": [1, 2, 4, 8], "lsum": 85, "g": 8}
        net = load_tx("", cf, dev, dry=True)
        rf = Refiner(net, cf)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        for step in range(2):
            seq = torch.randint(0, K, (2, cf["lsum"]), device=dev)
            logits, tgt = masked_logits(rf, seq, cf["lsum"] - cf["scales"][-1] ** 2, 0.5, 0.5)
            loss = F.cross_entropy(logits, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            print("step", step, "loss", round(loss.item(), 3), "masked", len(tgt))
        print("DRY_RUN_OK")
        return

    if not os.path.exists(args.seq):
        raise SystemExit("seq não encontrado: %s" % args.seq)
    cf = cfg_for(512)
    off = cf["lsum"] - cf["scales"][-1] ** 2          # 1365 (escalas 1..32)
    net = load_tx(args.ckpt, cf, dev)
    rf = Refiner(net, cf)
    net.train()

    seq_all = torch.from_numpy(np.asarray(np.load(args.seq)))   # N,5461 uint8 (RAM)
    N = len(seq_all)
    print("seq %s N=%d off=%d Ls=%d" % (args.seq, N, off, cf["lsum"] - off), flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    t0 = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = 0
        for _ in range(args.accum):
            idx = torch.randint(0, N, (args.bs,))
            seq = seq_all[idx].long().to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits, tgt = masked_logits(rf, seq, off, args.pmin, args.pmax)
                loss = F.cross_entropy(logits, tgt) / args.accum
            loss.backward()
            tot += float(loss.item())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run = 0.98 * run + 0.02 * tot if step > 1 else tot
        if step % args.log_every == 0:
            print("step %d  ce_masked %.4f (ema %.4f)  %.2f step/s  mem %.1fG"
                  % (step, tot, run, step / (time.time() - t0),
                     torch.cuda.max_memory_allocated() / 1e9 if bf16 else 0), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            tmp = args.out + ".tmp"
            torch.save({"tx": net.state_dict(), "step": step, "masked_ft": True}, tmp)
            os.replace(tmp, args.out)
            print("saved %s @%d" % (args.out, step), flush=True)

    print("EXP1B_DONE", flush=True)


if __name__ == "__main__":
    main()
