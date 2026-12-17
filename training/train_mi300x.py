"""Treino do gerador NCM em AMD MI300X (>=76k text-tok/s com o 94M).

O caminho ``fast_logits_q0`` roda o stack de 12 blocos **7 vezes** (uma por nivel:
128/192/256/384/512/768/1024 codigos).  Este trainer empacota todos os niveis numa
unica sequencia

    [ prefixo(512) | queries do nivel 0(128) | codigos niveis 1..6(3136) ]   S=3776

e roda o stack **uma vez** (``models/fast_pack.py``), com atencao exata bloco-diagonal
(SDPA por nivel, sem mascara densa).  Combinado com ``torch.compile`` e autocast fp16
isso da ~3x o throughput do baseline bf16 eager.

Uso tipico (medicao de 60 steps):
    python train/train_mi300x.py --config train/config_100m_wide.yaml \
        --tokenizer ~/tokwide/tokenizer.pt --data ~/data_syn \
        --steps 60 --batch 24 --compile --autocast fp16 --backend split

Para o treino real e' so remover --steps (ou por --steps 200000) e passar --out.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.next_concept import NextConceptTransformer          # noqa: E402
from models.fast_block import fast_logits_q0                     # noqa: E402
import models.fast_pack as fast_pack                             # noqa: E402
from tokenization.vqvae_tokenizer import VQVAETokenizer          # noqa: E402
from train.dataset import NCMPairs                               # noqa: E402
from train.amp_utils import make_scaler, amp_step, NanGuard      # noqa: E402


# --------------------------------------------------------------------------- #
def level_weights(levels, alpha):
    lv = torch.tensor([float(l) for l in levels])
    w = lv.pow(-alpha) / lv.pow(1 - alpha).sum()
    return w.repeat_interleave(lv.long()).cuda()


def build(args):
    cfg = OmegaConf.load(args.config)
    cfg.tokenizer.vqvae.checkpoint_path = args.tokenizer
    if args.query_l0:
        cfg.model.query_level0 = True
        cfg.model.predict_level0 = False
    tk = VQVAETokenizer.from_config(cfg.tokenizer)
    tk.vqvae = tk.vqvae.cuda().eval().requires_grad_(False)
    vq = tk.vqvae.vq
    if args.query_l0:
        cfg.model.vocab_size = [int(vq.vqvae_vocab_sizes[0])] * len(vq.levels)
    net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).cuda()
    return cfg, tk, vq, net


def prep_batches(tk, vq, args):
    """Pre-encoda os codigos VQ uma unica vez (teacher forcing e' deterministico).

    Fica na CPU (pinned) e e' copiado por step (poucos MB), entao o encode do
    tokenizador (~17% do step no caminho antigo) nao entra na medicao -- igual aos
    baselines reportados.  Com ``--encode`` o encode volta para dentro do step.
    """
    ds = NCMPairs(args.data, prefix_len=args.prefix_len, seq_len=args.seq_len,
                  prefix_pad_id=args.prefix_pad_id, target_pad_id=args.target_pad_id)
    n_steps = args.steps + 4
    g = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(ds), generator=g)[: max(1, n_steps * args.batch)]
    prompts, codes = [], []
    t0 = time.time()
    for i in range(0, min(len(order), n_steps * args.batch) - args.batch + 1, args.batch):
        ids = order[i:i + args.batch].tolist()
        p = torch.stack([ds[j][0] for j in ids])
        t = torch.stack([ds[j][1] for j in ids]).cuda()
        if args.encode:                      # guarda os tokens crus; encode no step
            codes.append(t.cpu().pin_memory())
        else:
            with torch.no_grad():
                idx = tk.vqvae.encode(t)
            codes.append(idx.cpu().pin_memory())
            del idx
        prompts.append(p.pin_memory())
        del t
    torch.cuda.empty_cache()
    print("batches prontos: %d de %d (%s) em %.1fs"
          % (len(prompts), args.batch, "encode no step" if args.encode else "codes pre-computados",
             time.time() - t0), flush=True)
    return prompts, codes


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix-len", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--prefix-pad-id", type=int, default=50256)
    ap.add_argument("--target-pad-id", type=int, default=50256)
    ap.add_argument("--query-l0", action="store_true", default=True)
    ap.add_argument("--no-query-l0", dest="query_l0", action="store_false")
    ap.add_argument("--backend", choices=["split", "flex", "fast7"], default="split",
                    help="split=1 passada+SDPA por nivel (melhor), flex=1 passada com "
                         "flex_attention, fast7=fast_logits_q0 (7 passadas)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--mode", default="default",
                    help="modo do torch.compile (default / max-autotune-no-cudagraphs / "
                         "max-autotune / reduce-overhead)")
    ap.add_argument("--autocast", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--corruption", type=float, default=None,
                    help="prob. de corromper codigos de entrada (default = cfg.train.corruption)")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--head-fp32", dest="head_fp32", action="store_true", default=True,
                    help="roda as cabecas em fp32 no caminho fp16 (2.5%% dos FLOPs)")
    ap.add_argument("--no-head-fp32", dest="head_fp32", action="store_false")
    ap.add_argument("--attn-bf16", action="store_true",
                    help="mantem so o SDPA em bf16 no caminho fp16 (mata overflow de range)")
    ap.add_argument("--diag-every", type=int, default=0,
                    help=">0: hooks de inf/nan por camada a cada N steps")
    ap.add_argument("--encode", action="store_true",
                    help="roda o encode do tokenizador no step (nao recomendado)")
    ap.add_argument("--fused-adam", action="store_true", default=True)
    ap.add_argument("--no-fused-adam", dest="fused_adam", action="store_false")
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    ac_dtype = torch.float16 if a.autocast == "fp16" else torch.bfloat16
    # fp16 safety: heads in fp32 (+ optional SDPA in bf16). Only for fp16 -- in bf16 it
    # would just slow the baseline down and change its numerics.
    _fp16 = a.autocast == "fp16"
    _hf = bool(a.head_fp32 and _fp16)
    _ab = bool(a.attn_bf16 and _fp16)
    fast_pack.set_fp16_safety(head_fp32=_hf, attn_bf16=_ab)
    scaler = make_scaler(a.autocast)
    print("precision=%s scaler=%s head_fp32=%s attn_bf16=%s"
          % (a.autocast, "on" if scaler is not None else "off", _hf, _ab),
          flush=True)
    free, tot = torch.cuda.mem_get_info()
    print("GPU %s | torch %s | hip %s" % (torch.cuda.get_device_name(0),
                                          torch.__version__, torch.version.hip), flush=True)
    print("VRAM livre %.0f GB / %.0f GB" % (free / 1e9, tot / 1e9), flush=True)

    cfg, tk, vq, net = build(a)
    w = level_weights(list(net.levels), cfg.train.level_alpha)
    corr = float(cfg.train.corruption) if a.corruption is None else a.corruption

    prompts, codes = prep_batches(tk, vq, a)
    free, _ = torch.cuda.mem_get_info()
    if free / 1e9 < 70:
        raise SystemExit("abortado: so' %.0f GB livres (guarda anti-OOM)" % (free / 1e9))
    gc.collect(); torch.cuda.empty_cache()

    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01,
                            fused=a.fused_adam)
    params = [p for p in net.parameters() if p.requires_grad]

    bm = fast_pack.block_mask(net, torch.device("cuda")) if a.backend == "flex" else None

    def forward_logits(p_, nc_):
        if a.backend == "split":
            return fast_pack.fast_logits_q0_split(net, p_, nc_)
        if a.backend == "flex":
            return fast_pack.fast_logits_q0_flex(net, p_, nc_, bm)
        return fast_logits_q0(net, p_, nc_)

    def loss_fn(p_, nc_, idx_):
        with torch.autocast("cuda", dtype=ac_dtype):
            logits = forward_logits(p_, nc_)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                             idx_.reshape(-1), reduction="none")
        return (ce.view_as(idx_) * w).sum(1).mean()

    fwd = torch.compile(loss_fn, mode=a.mode, dynamic=False) if (a.compile and a.diag_every == 0) else loss_fn
    if a.compile and a.diag_every > 0:
        print("--diag-every>0 desliga o torch.compile (hooks por camada pedem eager)", flush=True)

    def lr_at(s):
        return a.lr * min(1.0, (s + 1) / max(1, a.warmup)) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    # buffers fixos no device: a copia H2D por step e' o que um run real faz
    dev_p = torch.empty(a.batch, a.prefix_len, dtype=torch.long, device="cuda")
    dev_i = torch.empty(a.batch, sum(net.levels), dtype=torch.long, device="cuda")
    dev_t = torch.empty(a.batch, a.seq_len, dtype=torch.long, device="cuda") if a.encode else None

    net.train()
    guard = NanGuard(net) if a.diag_every > 0 else None
    if guard is not None:
        guard.__enter__()
    t_first = None
    t0 = time.time()
    step_loss = []
    for step in range(a.steps):
        if guard is not None:
            guard.active = (step % a.diag_every == 0)
            guard.step = step
        bi = step % len(prompts)
        dev_p.copy_(prompts[bi], non_blocking=True)
        if a.encode:
            dev_t.copy_(codes[bi], non_blocking=True)
        else:
            dev_i.copy_(codes[bi], non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        idx = dev_i
        if a.encode:                      # caminho lento, so' para comparar
            with torch.no_grad():
                idx = tk.vqvae.encode(dev_t)
        with torch.no_grad():
            src = idx
            if corr > 0:
                src = idx.clone()
                m = torch.rand_like(src, dtype=torch.float) < corr
                src[m] = torch.randint(0, int(vq.vqvae_vocab_sizes[0]),
                                       (int(m.sum()),), device=src.device)
            nc = vq.idx_to_ncm_input(src)
        loss = fwd(dev_p, nc, idx)
        # fp16-stable: scale -> backward -> unscale -> clip -> step -> update
        amp_step(opt, scaler, params, loss, clip=None if a.no_clip else 1.0)

        if step == 2:
            torch.cuda.synchronize()
            t_first = time.time()          # descarta compile + 2 steps de aquecimento
        if step >= 2:
            step_loss.append(loss.detach())
        if (step + 1) % a.log_every == 0 or step == 0:
            torch.cuda.synchronize()
            el = time.time() - (t_first or t0)
            n = step - 1 if step >= 2 else step + 1
            tps = a.batch * 1024.0 * max(1, n) / max(1e-9, el)
            print("step %4d  loss %.4f  lr %.2e  %.3f s/step  %7.0f tok/s  vram %.0f GB"
                  % (step + 1, float(loss.detach()), lr_at(step), el / max(1, n), tps,
                     torch.cuda.max_memory_allocated() / 1e9), flush=True)

    if guard is not None:
        guard.__exit__()
        print("DIAG: " + guard.report(), flush=True)

    torch.cuda.synchronize()
    total_t = time.time() - t_first
    n_meas = a.steps - 2
    s_step = total_t / n_meas
    tps = a.batch * 1024.0 / s_step
    peak = torch.cuda.max_memory_allocated() / 1e9
    res = {
        "backend": a.backend, "compile": a.compile, "mode": a.mode,
        "autocast": a.autocast, "batch": a.batch, "steps": a.steps,
        "scaler": scaler is not None, "head_fp32": _hf, "attn_bf16": _ab,
        "s_per_step": round(s_step, 4), "tok_per_s": round(tps, 0),
        "vram_gb": round(peak, 1),
        "loss_first": round(step_loss[0].item(), 4),
        "loss_last": round(step_loss[-1].item(), 4),
        "loss_delta": round(step_loss[-1].item() - step_loss[0].item(), 4),
        "rtx_ratio": round(tps / 38000.0, 2),
    }
    print("\n=== RESUMO ===")
    print(json.dumps(res, indent=2), flush=True)

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        torch.save({"model": net.state_dict(), "step": a.steps,
                    "config": OmegaConf.to_container(cfg)}, os.path.join(a.out, "generator.pt"))
        print("salvo em %s" % os.path.join(a.out, "generator.pt"), flush=True)


if __name__ == "__main__":
    main()