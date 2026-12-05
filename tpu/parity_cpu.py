"""PARIDADE numérica — **medida** em CPU: JAX (`tpu/ncm_jax.py`) vs PyTorch
(`_opt/scale_par.py::ParGen` / `par_ce_loss` e `opt/par_train_fast.py::ParFast`).

Isto é o que o runbook do TPU exige antes de gastar TRC: o forward JAX tem que
reproduzir o caminho rápido do PyTorch **token a token**, porque é o mesmo objetivo
(prefix-LM por escala, 7 forwards, CE por escala).

Dois modos:
  * `--weights real`      — usa um ckpt de verdade (default `_opt/w/hirespar_256.pt`,
                            d=384/L6/nh6, 5 escalas, LSUM 341). Curto em CPU.
  * `--weights synthetic` — TX aleatório (mesmo seed) nos dois frames; serve para
                            arquiteturas pequenas/estranhas (d=64, 3 escalas...).

O que é comparado (nada estimado, tudo `max|d|` medido):
  1. logits por escala (fp32)  -> max|d| + concordância de argmax;
  2. CE média por token       -> vs `scale_par.par_ce_loss`;
  3. CE `equal` e `sqrt`      -> vs `par_train_fast.ParFast(scale_weight=...)`;
  4. bf16 (compute)           -> vs o fp32 do PyTorch (é o que vai rodar no TPU).

Uso:
    python tpu/parity_cpu.py                          # ckpt real 256, bs=2
    python tpu/parity_cpu.py --weights synthetic --scales 1,2,4,8 --d 64 --nl 2 --nh 2
    python tpu/parity_cpu.py --batch 2 --max-scales 4 --json tpu/parity.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, os.path.join(ROOT, "opt"))   # par_train_fast ATUAL (com --scale-weight)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402

import ncm_jax as M  # noqa: E402
from infer_opt import TX, K_HIRES  # noqa: E402
from scale_par import ParGen, par_ce_loss  # noqa: E402
# `scale_par` faz `sys.path.insert(0, _opt)` no import -> reafirma `opt` na frente
sys.path.insert(0, os.path.join(ROOT, "opt"))
import par_train_fast as PTF  # noqa: E402


def _dims_from_sd(sd, nh_default=None):
    st = sd["tx"] if "tx" in sd else sd
    d = int(st["tok.weight"].shape[1])
    nl = len({k.split(".")[2] for k in st if k.startswith("blocks.layers.")})
    nh = int(nh_default or (16 if d >= 768 else 6))
    cf = sd.get("cf") or {}
    scales = tuple(int(x) for x in cf.get("scales") or M.scales_from_lsum(
        int(st["pos.weight"].shape[0]) - 1))
    lsum = int(cf.get("lsum") or (st["pos.weight"].shape[0] - 1))
    return scales, lsum, d, nl, nh


def build_torch(scales, lsum, d, nl, nh, seed=None, sd=None):
    net = TX(K_HIRES, list(scales), int(lsum), d=int(d), nl=int(nl), nh=int(nh))
    if sd is not None:
        net.load_state_dict(sd["tx"] if "tx" in sd else sd)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    cf = {"scales": list(scales), "lsum": int(lsum), "sz": 0, "down": 0, "g": 0, "nd": 0}
    return net, cf


def _cmp(name, a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dmax = float(np.max(np.abs(a - b)))
    rel = dmax / max(1e-12, float(np.max(np.abs(b))))
    return {"name": name, "max_abs": dmax, "rel": rel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="real", choices=["real", "synthetic"])
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "_opt", "w", "hirespar_256.pt"))
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-scales", type=int, default=0, help="0 = todas")
    ap.add_argument("--scales", default="", help="synthetic: ex. 1,2,4,8")
    ap.add_argument("--d", type=int, default=0)
    ap.add_argument("--nl", type=int, default=0)
    ap.add_argument("--nh", type=int, default=0)
    ap.add_argument("--lsum", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--seq", default="",
                    help="seq real (N, LSUM) uint8; usa o prefixo lsum (pirâmide)")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.manual_seed(a.seed)

    if a.weights == "real":
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        scales, lsum, d, nl, nh = _dims_from_sd(sd, a.nh or None)
        if a.max_scales:
            scales, lsum = scales[:a.max_scales], sum(s * s for s in scales[:a.max_scales])
            # o ckpt tem tabelas maiores: corta lev/pos p/ o prefixo de escalas
            sd = {"tx": dict(sd["tx"] if "tx" in sd else sd)}
            sd["tx"]["lev.weight"] = sd["tx"]["lev.weight"][:len(scales)]
            sd["tx"]["pos.weight"] = sd["tx"]["pos.weight"][:lsum + 1]
        net, cf = build_torch(scales, lsum, d, nl, nh, sd=sd)
        cfg = M.NCfg(scales=tuple(scales), lsum=int(lsum), d=int(d), nl=int(nl),
                     nh=int(nh), dtype="fp32", attn="xla", remat=False)
        params = M.state_dict_to_params(sd["tx"], cfg)
        origin = "%s (d=%d L=%d nh=%d) @step %s" % (
            os.path.basename(a.ckpt), d, nl, nh, sd.get("step"))
    else:
        scales = tuple(int(x) for x in (a.scales or "1,2,4,8").split(","))
        lsum = int(a.lsum or sum(s * s for s in scales))
        d = int(a.d or 64)
        nl = int(a.nl or 2)
        nh = int(a.nh or 2)
        net, cf = build_torch(scales, lsum, d, nl, nh)
        cfg = M.NCfg(scales=scales, lsum=lsum, d=d, nl=nl, nh=nh,
                     dtype="fp32", attn="xla", remat=False)
        params = M.state_dict_to_params(net.state_dict(), cfg)
        origin = "synthetic TX%s" % (tuple(scales),)

    print("=== paridade NCM: JAX(CPU) vs PyTorch(CPU) ===")
    print("  origem : %s" % origin)
    print("  cfg    : scales=%s lsum=%d d=%d nl=%d nh=%d bs=%d"
          % (list(cfg.scales), cfg.lsum, cfg.d, cfg.nl, cfg.nh, a.batch))
    print("  jax    : %s | %s" % (jax.__version__, M.describe()))

    rng = np.random.default_rng(a.seed + 7)
    if a.seq:
        arr = np.load(a.seq)
        if arr.shape[1] < cfg.lsum:
            raise SystemExit("--seq: %d colunas < lsum %d" % (arr.shape[1], cfg.lsum))
        seq_np = np.asarray(arr[:a.batch, :cfg.lsum], dtype=np.int64)
        print("  dados  : %s (%d x %d; primeiras %d colunas da piramide)"
              % (a.seq, a.batch, cfg.lsum, cfg.lsum))
    else:
        seq_np = rng.integers(0, K_HIRES, size=(a.batch, cfg.lsum)).astype(np.int64)
        print("  dados  : codigos ALEATORIOS (CE nao e' realista; paridade sim)")
    seq_t = torch.from_numpy(seq_np)
    seq_j = jnp.asarray(seq_np, jnp.int32)

    # ---------------- referência PyTorch (fp32 e bf16-autocast) ---------------- #
    def torch_ref(bf16):
        import contextlib
        ctx = (torch.autocast("cpu", dtype=torch.bfloat16) if bf16
               else contextlib.nullcontext())
        with ctx:
            pg = ParGen(net, cf)
            lgs = [o.float().numpy() for o in pg.teacher_logits(seq_t)]
            ce_tok = float(par_ce_loss(net, cf, seq_t))
            sw = {}
            for s in ("token", "equal", "sqrt"):
                fast = PTF.ParFast(net, cf, PTF.FastCfg(amp="none", scale_weight=s))
                sw[s] = float(fast.loss(seq_t))
        return lgs, ce_tok, sw

    ref_logits, ref_ce_token, ce_sw = torch_ref(False)
    ref16_logits, ref16_ce_token, ce16_sw = torch_ref(True)
    # sanidade do próprio repo: par_ce_loss == ParFast(token)?
    sanity = abs(ce_sw["token"] - ref_ce_token)
    sanity16 = abs(ce16_sw["token"] - ref16_ce_token)

    # ---------------- JAX fp32 ---------------- #
    lg32 = [np.asarray(x) for x in M.teacher_logits(params, seq_j, cfg)]
    rows = []
    for i, (r, g) in enumerate(zip(ref_logits, lg32)):
        c = _cmp("scale %d" % cfg.scales[i], g, r)
        c["argmax_agree"] = float((np.asarray(g).argmax(-1) ==
                                   np.asarray(r).argmax(-1)).mean())
        c["shape"] = list(np.shape(r))
        rows.append(c)
    loss32 = float(M.par_loss(params, seq_j, cfg, aux=False))

    jax_sw = {}
    for s in ("token", "equal", "sqrt"):
        c2 = M.NCfg.from_dict({**cfg.as_dict(), "scale_weight": s})
        jax_sw[s] = float(M.par_loss(params, seq_j, c2, aux=False))

    # ---------------- JAX bf16 (o que roda no TPU) ---------------- #
    cfg16 = M.NCfg.from_dict({**cfg.as_dict(), "dtype": "bf16"})
    lg16 = [np.asarray(x) for x in M.teacher_logits(params, seq_j, cfg16)]
    rows16 = [_cmp("scale %d" % cfg.scales[i], g, r)
              for i, (r, g) in enumerate(zip(ref16_logits, lg16))]
    rows16_f32 = [_cmp("scale %d" % cfg.scales[i], g, r)
                  for i, (r, g) in enumerate(zip(ref_logits, lg16))]
    def _agree(ref):
        return float(np.mean([(np.asarray(g).argmax(-1) == np.asarray(r).argmax(-1)).mean()
                              for r, g in zip(ref, lg16)]))
    agree16 = _agree(ref16_logits)
    jax16_sw = {}
    for s in ("token", "equal", "sqrt"):
        c2 = M.NCfg.from_dict({**cfg16.as_dict(), "scale_weight": s})
        jax16_sw[s] = float(M.par_loss(params, seq_j, c2, aux=False))
    m32 = max(c["max_abs"] for c in rows)
    m16 = max(c["max_abs"] for c in rows16)
    m16f = max(c["max_abs"] for c in rows16_f32)

    # ---------------- relatório ---------------- #
    print("\n  [1] logits fp32: JAX(fp32) vs torch(fp32) — por escala")
    for c in rows:
        print("      %-10s %-16s max|d|=%.3e  rel=%.2e  argmax=%.6f"
              % (c["name"], c["shape"], c["max_abs"], c["rel"], c["argmax_agree"]))
    print("      max|d| global = %.3e" % m32)

    print("\n  [2] CE fp32 — vs par_ce_loss / ParFast")
    print("      torch par_ce_loss = %.6f | ParFast(token) = %.6f (|d|=%.1e sanidade)"
          % (ref_ce_token, ce_sw["token"], sanity))
    for s in ("token", "equal", "sqrt"):
        print("      %-6s torch=%.6f jax=%.6f  |d|=%.3e"
              % (s, ce_sw[s], jax_sw[s], abs(ce_sw[s] - jax_sw[s])))
    print("      loss(equal) fp32 = %.6f" % loss32)

    print("\n  [3] bf16: JAX(bf16) vs torch(bf16 autocast) — mesma aritmetica")
    for c in rows16:
        print("      %-10s max|d|=%.3e  rel=%.2e" % (c["name"], c["max_abs"], c["rel"]))
    print("      argmax_agree = %.6f | max|d| global = %.3e" % (agree16, m16))
    print("      CE token: jax16=%.6f torch16=%.6f |d|=%.3e"
          % (jax16_sw["token"], ref16_ce_token,
             abs(jax16_sw["token"] - ref16_ce_token)))
    print("      CE equal: jax16=%.6f torch16=%.6f |d|=%.3e"
          % (jax16_sw["equal"], ce16_sw["equal"], abs(jax16_sw["equal"] - ce16_sw["equal"])))
    print("\n  [4] custo do formato: JAX(bf16) vs torch(fp32)")
    print("      max|d| global = %.3e | CE token torch32=%.6f jax16=%.6f |d|=%.3e"
          % (m16f, ref_ce_token, jax16_sw["token"],
             abs(jax16_sw["token"] - ref_ce_token)))

    # ---------------- [5] geracao greedy (ParGen) ---------------- #
    with torch.no_grad():
        g_t = np.asarray(ParGen(net, cf).gen(B=a.batch, temp=1.0, greedy=True,
                                             seed=a.seed))
    g_j = np.asarray(M.gen_codes(params, cfg, jax.random.PRNGKey(a.seed),
                                 B=a.batch, greedy=True))
    agree_gen = []
    o = 0
    for s in cfg.scales:
        n = s * s
        agree_gen.append(float((g_t[:, o:o + n] == g_j[:, o:o + n]).mean()))
        o += n
    print("\n  [5] geracao GREEDY (ParGen vs JAX) — tokens iguais por escala")
    print("      " + " ".join("%d:%.4f" % (s, v) for s, v in zip(cfg.scales, agree_gen))
          + "  | geral=%.6f" % float((g_t == g_j).mean()))

    out = {"origin": origin, "cfg": cfg.as_dict(), "fp32": rows,
           "ce": {"torch_par_ce_loss": ref_ce_token, "torch_parfast": ce_sw,
                  "jax": jax_sw, "jax_loss_fp32": loss32},
           "bf16": {"rows_vs_torch16": rows16, "rows_vs_torch32": rows16_f32,
                    "ce_jax": jax16_sw, "ce_torch16": ce16_sw,
                    "ce_torch16_par_ce": ref16_ce_token,
                    "argmax_agree": agree16, "max_abs_vs_torch16": m16,
                    "max_abs_vs_torch32": m16f},
           "max_abs_fp32": m32,
           "sanity_parfast_vs_par_ce": sanity,
           "sanity_bf16": sanity16,
           "gen_greedy_agree_per_scale": dict(
               (int(s), v) for s, v in zip(cfg.scales, agree_gen)),
           "gen_greedy_agree": float((g_t == g_j).mean())}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)
        print("\n  -> %s" % a.json)

    # critério: fp32 tem que ser ~1e-5 (mesma matematica); bf16 vs bf16 ~1e-2
    ok = m32 < 5e-3 and abs(jax_sw["token"] - ref_ce_token) < 2e-3
    print("\n  PARIDADE %s (fp32 max|d|=%.3e, CE |d|=%.3e)"
          % ("OK" if ok else "FALHOU", m32, abs(jax_sw["token"] - ref_ce_token)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
