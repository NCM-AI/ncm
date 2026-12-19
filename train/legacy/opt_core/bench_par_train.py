"""A/B HONESTO do TREINO paralelo (prefix-LM): `scale_par.par_ce_loss` vs `par_train_fast`.

Cada célula roda em SUBPROCESSO (RAM deste PC é 8 GB: 1 processo por medida evita OOM e
contaminação de alocador/cache de thread).  O orquestrador imprime tabelas e escreve
`_opt/bench_par_train.json` + `_opt/bench_par_train.md`.

Mede:
  1. `equiv`   — equivalência numérica (logits por escala + CE) vs `ParGen`.
  2. `traj`    — mesma trajetória de loss (N passos, MESMOS batches, mesma seed).
  3. `step`    — step/s e tok/s por variante (escada de ablação, um lever por linha).
  4. `latent`  — D16 (LSUM 1365) vs D8 (LSUM 5461) em 512: o lever de FLOPs.
  5. `model`   — modelo analítico: tokens e pares de atenção por escala (o "porquê").

Uso:
    python _opt/bench_par_train.py --sz 256 --steps 8 --bs 8
    python _opt/bench_par_train.py --only step,equiv --sz 256
    python _opt/bench_par_train.py --cell '{"kind":"step","sz":256,"variant":"sdpa",...}'
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import par_train_fast as P                                          # noqa: E402
from infer_opt import K_HIRES, cfg_for                              # noqa: E402
from scale_par import par_ce_loss                                   # noqa: E402
import opt_utils as ou                                              # noqa: E402

OUT_JSON = os.path.join(HERE, "bench_par_train.json")
OUT_MD = os.path.join(HERE, "bench_par_train.md")


# ===================================================================================== #
# escada de ablação: cada linha adiciona UM lever EM CIMA da anterior (cumulativo)      #
# ===================================================================================== #
LADDER_STEPS = [
    ("+ sdpa (sem máscara)", {"impl": "sdpa"}),
    ("+ attn dropout 0", {"attn_dropout": 0.0}),
    ("+ micro (emb/head/upsample)", {"incr_emb": True, "query_head": True,
                                    "int_upsample": True}),
    ("+ AdamW fused", {"fused": True}),
    ("+ bf16 (só GPU)", {"amp": "bf16"}),
    ("+ torch.compile (só GPU)", {"compile": True}),
]

BASE_CFG = dict(impl="mask", incr_emb=False, query_head=False, int_upsample=False,
                attn_dropout=0.1, amp="none", fused=False, accum=1, clip=1.0)
FAST_CFG = dict(impl="sdpa", incr_emb=True, query_head=True, int_upsample=True,
                attn_dropout=0.0, amp="bf16", fused=True)


def cfg_from_overrides(ov):
    d = dict(BASE_CFG)
    d.update(ov or {})
    return P.FastCfg(**d)


def ladder(cuda=False):
    """Lista CUMULATIVA de (nome, cfg) — a 1a é o baseline real (`ParGen`).

    Em CPU os levers `bf16` e `compile` são omitidos (bf16 é 30× mais lento em AVX2 e
    `compile` não existe sem `cl.exe`); eles aparecem como linhas próprias no relatório.
    """
    rows = [("baseline (ParGen)", None), ("mask reimpl", dict(BASE_CFG))]
    cur = dict(BASE_CFG)
    for name, ov in LADDER_STEPS:
        if not cuda and (ov.get("amp") == "bf16" or ov.get("compile")):
            continue
        cur = dict(cur, **ov)
        rows.append((name, dict(cur)))
    return rows


# ===================================================================================== #
# helpers                                                                              #
# ===================================================================================== #
def _cf(spec):
    if spec.get("down"):
        os.environ["HIRES_DOWN"] = str(spec["down"])
    elif "HIRES_DOWN" in os.environ:
        del os.environ["HIRES_DOWN"]
    return cfg_for(spec.get("sz", 256))


def _build(spec, device="cpu"):
    """Modelo + códigos, do mesmo jeito para todas as células (init determinística)."""
    torch.manual_seed(0)
    cf = _cf(spec)
    net = P.build_net(cf, spec.get("dw"), spec.get("nl"), spec.get("nh"), device)
    if spec.get("codes") == "real" and not spec.get("cg"):
        vq = P.build_vq(cf, cf["sz"], os.environ.get("NCM_LOCAL_DIR"), device)
        if vq is not None:
            seq = P.real_codes(cf, vq, spec.get("nv", 512), device)
            return cf, net, seq
    seq = P.random_codes(spec.get("nv", 512), cf["lsum"], device, seed=1)
    return cf, net, seq


def _timeit(fn, steps, warm=1, device="cpu"):
    """MIN de (wall, cpu) por iteração.

    O PC é compartilhado (outro agente roda benchmarks em CPU ao mesmo tempo), então
    wall-clock é ruidoso. `time.process_time()` conta só a CPU gasta pelo NOSSO processo
    (soma das threads) e é imune a quem mais está usando a máquina — é a métrica justa
    para A/B em CPU. Na GPU só wall faz sentido (o tempo é do device).
    """
    for _ in range(warm):
        fn()
    ou.sync(device)
    wall, cpu = [], []
    for _ in range(steps):
        ou.sync(device)
        w0, c0 = time.perf_counter(), time.process_time()
        fn()
        ou.sync(device)
        wall.append(time.perf_counter() - w0)
        cpu.append(time.process_time() - c0)
    return {"wall": min(wall), "cpu": min(cpu)}


# ===================================================================================== #
# células                                                                              #
# ===================================================================================== #
def cell_step(spec):
    """step/s + tok/s de UMA variante (baseline real ou `par_train_fast` + overrides)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ou.setup_backend(device, threads=spec.get("threads") or None)
    cf, net, seq = _build(spec, device)
    bs = spec.get("bs", 8)
    steps = spec.get("steps", 8)
    lsum = cf["lsum"]
    out = {"kind": "step", "variant": spec["variant"], "sz": cf["sz"], "down": cf["down"],
           "lsum": lsum, "bs": bs, "device": P.dev_name() if device == "cuda" else "cpu",
           "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 3)}
    net.train()

    if spec.get("variant") == "baseline (ParGen)":
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
        g = torch.Generator().manual_seed(3)

        def step():
            b = torch.randint(0, seq.shape[0], (bs,), generator=g).to(device)
            loss = par_ce_loss(net, cf, seq[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            return float(loss.detach())

        t = _timeit(step, steps, device=device)
        out.update(variant="baseline (ParGen)", compile=False, amp="none")
    else:
        cfg = cfg_from_overrides(spec.get("cfg"))
        tr = P.ParTrainer(net, cf, seq, device, cfg, lr=1e-4, bs=bs, log_every=0, seed=3)
        t = _timeit(tr.step, steps, device=device)
        out.update(cfg.as_dict())
        out["compile_error"] = tr.compile_error
    ref = t["cpu"] if device == "cpu" else t["wall"]
    out["ms_step"] = round(ref * 1e3, 1)
    out["step_s"] = round(1.0 / ref, 3)
    out["tok_s"] = round(bs * lsum / ref)
    out["ms_wall"] = round(t["wall"] * 1e3, 1)
    out["wall_step_s"] = round(1.0 / t["wall"], 3)
    return out


def cell_equiv(spec):
    """Equivalência: logits (por escala) + CE vs `ParGen`, em eval/fp32."""
    device = "cpu"
    ou.setup_backend(device, threads=spec.get("threads") or None)
    cf, net, seq = _build(spec, device)
    net.eval()
    bs = min(spec.get("bs", 8), seq.shape[0])
    seq = seq[:bs]
    with torch.no_grad():
        ref = P.ParGen(net, cf).teacher_logits(seq)
        ref_ce = F.cross_entropy(
            torch.cat([o.reshape(bs, -1, K_HIRES) for o in ref], 1).reshape(-1, K_HIRES),
            seq.reshape(-1)).item()
        rows = []
        for name, cfg in [("mask reimpl", P.FastCfg.baseline_like()),
                          ("sdpa", replace(P.FastCfg.baseline_like(), impl="sdpa")),
                          ("sdpa+all", replace(P.FastCfg(), amp="none"))]:
            got = P.ParFast(net, cf, cfg).logits(seq)
            rows.append({"name": name,
                         "max_dlogit": max((x - y).abs().max().item()
                                           for x, y in zip(ref, got)),
                         "argmax_agree": min((x.argmax(-1) == y.argmax(-1)).float().mean().item()
                                             for x, y in zip(ref, got)),
                         "ce": P.ParFast(net, cf, cfg).loss(seq).item()})
    return {"kind": "equiv", "sz": cf["sz"], "lsum": cf["lsum"], "bs": bs,
            "ref_ce": ref_ce, "rows": rows, "device": device}


def cell_traj(spec):
    """Mesma trajetória: N passos com os MESMOS batches e os MESMOS pesos iniciais."""
    device = "cpu"
    ou.setup_backend(device, threads=spec.get("threads") or None)
    cf, net, seq = _build(spec, device)
    bs, steps = spec.get("bs", 8), spec.get("steps", 24)
    attn_dp = spec.get("attn_dp", 0.0)
    comp = spec.get("compile", False)
    sd0 = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if spec.get("all_dp0"):                     # modo de EQUIVALÊNCIA EXATA
        for m in net.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0

    def batches():
        g = torch.Generator().manual_seed(11)
        return [torch.randint(0, seq.shape[0], (bs,), generator=g) for _ in range(steps)]

    def run_baseline():
        net.load_state_dict(sd0)
        torch.manual_seed(5)
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
        ces = []
        for b in batches():
            loss = par_ce_loss(net, cf, seq[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ces.append(float(loss.detach()))
        return ces

    def run_fast():
        net.load_state_dict(sd0)
        torch.manual_seed(5)
        cfg = replace(P.FastCfg(), attn_dropout=attn_dp, amp="none", clip=1.0,
                      compile=comp)
        tr = P.ParTrainer(net, cf, seq, device, cfg, lr=1e-4, bs=bs, log_every=0, seed=5)
        ces = []
        for b in batches():
            tr._fixed = b                                   # força o mesmo batch
            ces.append(tr.step())
        return ces

    t0 = time.time()
    cb = run_baseline()
    tb = time.time() - t0
    t0 = time.time()
    cf_ = run_fast()
    tf = time.time() - t0
    dmax = max(abs(x - y) for x, y in zip(cb, cf_))
    return {"kind": "traj", "sz": cf["sz"], "lsum": cf["lsum"], "bs": bs, "steps": steps,
            "attn_dropout": attn_dp, "all_dp0": bool(spec.get("all_dp0")),
            "compile": comp,
            "ce_baseline": [round(v, 6) for v in cb],
            "ce_fast": [round(v, 6) for v in cf_],
            "max_dce": dmax, "ce_first": cb[0], "ce_last": cb[-1],
            "baseline_s": round(tb, 2), "fast_s": round(tf, 2),
            "speedup_wall": round(tb / tf, 3)}


def _interleave(steps, rounds, device):
    """Mede `steps` (nome, fn) INTERCALADOS; devolve (min_cpu_ou_wall, min_wall) por nome.

    Motivo: o PC é compartilhado. Medir uma variante de cada vez faz um pico de carga
    cair inteiro sobre ela. Intercalar + min por variante é o estimador justo.
    """
    for name, fn in steps:
        fn()                                          # warmup (JIT/alocador/cache)
    best = {name: 1e9 for name, _ in steps}
    bestw = {name: 1e9 for name, _ in steps}
    for r in range(rounds):
        order = steps if r % 2 == 0 else list(reversed(steps))
        for name, fn in order:
            ou.sync(device)
            w0, c0 = time.perf_counter(), time.process_time()
            fn()
            ou.sync(device)
            wall = time.perf_counter() - w0
            cpu = time.process_time() - c0
            best[name] = min(best[name], cpu if device == "cpu" else wall)
            bestw[name] = min(bestw[name], wall)
    return best, bestw


def cell_ladder(spec):
    """Escada de ablação intercalada. `spec["variants"]` = [[nome, cfg|None], ...]."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ou.setup_backend(device, threads=spec.get("threads") or None)
    cf, net, seq = _build(spec, device)
    bs = spec.get("bs", 4)
    rounds = spec.get("rounds", 3)
    lsum = cf["lsum"]
    net.train()

    steps = []
    for vi, (name, ov) in enumerate(spec["variants"]):
        if ov is None:
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
            g = torch.Generator().manual_seed(17 + vi)

            def fn(opt=opt, g=g):
                b = torch.randint(0, seq.shape[0], (bs,), generator=g).to(device)
                loss = par_ce_loss(net, cf, seq[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                return float(loss.detach())
        else:
            tr = P.ParTrainer(net, cf, seq, device, cfg_from_overrides(ov), lr=1e-4,
                              bs=bs, log_every=0, seed=17 + vi)
            fn = tr.step
        steps.append((name, fn))

    best, bestw = _interleave(steps, rounds, device)
    base = best.get("baseline (ParGen)")
    rows = [{"variant": name, "cfg": spec["variants"][i][1],
             "ms_step": round(best[name] * 1e3, 1),
             "step_s": round(1 / best[name], 3),
             "tok_s": round(bs * lsum / best[name]),
             "ms_wall": round(bestw[name] * 1e3, 1),
             "x_vs_baseline": round(base / best[name], 3) if base else None}
            for i, (name, _) in enumerate(steps)]
    return {"kind": "ladder", "sz": cf["sz"], "down": cf["down"], "lsum": lsum, "bs": bs,
            "rounds": rounds,
            "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 3),
            "device": P.dev_name() if device == "cuda" else "cpu", "rows": rows}


def cell_latent(spec):
    """O lever de FLOPs: D16 (LSUM 1365) × D8 (LSUM 5461) em 512 — intercalados.

    ⚠️ O **baseline** em D8 não roda nesta máquina: a máscara aditiva + a matriz de
    atenção `(B,nh,5461,5461)` não cabem em 8 GB (o processo morre com access violation
    — é justamente uma das razões do caminho novo). Então medimos aqui:
    `baseline D16`, `fast D16`, `fast D8`; o baseline D8 vai como célula própria (que
    falha e é reportada como "não cabe").
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ou.setup_backend(device, threads=spec.get("threads") or None)
    bs = spec.get("bs", 1)
    rounds = spec.get("rounds", 3)
    steps, meta = [], {}
    plan = [(16, "baseline (ParGen)", None), (16, "fast", spec.get("fast_cfg") or {}),
            (8, "fast", spec.get("fast_cfg") or {})]
    if spec.get("with_d8_baseline"):
        plan.insert(3, (8, "baseline (ParGen)", None))
    for down, tag, ov in plan:
        s = dict(spec, down=down)
        cf, net, seq = _build(s, device)
        net.train()
        meta[down] = {"lsum": cf["lsum"], "params_m": round(
            sum(p.numel() for p in net.parameters()) / 1e6, 3)}
        name = "%s D%d" % (tag, down)
        if ov is None:
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
            g = torch.Generator().manual_seed(23 + down)

            def fn(net=net, cf=cf, seq=seq, opt=opt, g=g):
                b = torch.randint(0, seq.shape[0], (bs,), generator=g).to(device)
                loss = par_ce_loss(net, cf, seq[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                return float(loss.detach())
        else:
            tr = P.ParTrainer(net, cf, seq, device, cfg_from_overrides(ov), lr=1e-4,
                              bs=bs, log_every=0, seed=23 + down)
            fn = tr.step
        steps.append((name, fn))
    best, bestw = _interleave(steps, rounds, device)
    rows = [{"variant": name,
             "lsum": meta[int(name.split(" D")[1])]["lsum"],
             "ms_step": round(best[name] * 1e3, 1),
             "step_s": round(1 / best[name], 3),
             "tok_s": round(bs * meta[int(name.split(" D")[1])]["lsum"] / best[name]),
             "ms_wall": round(bestw[name] * 1e3, 1)} for name, _ in steps]
    return {"kind": "latent", "sz": 512, "bs": bs, "rounds": rounds,
            "device": P.dev_name() if device == "cuda" else "cpu",
            "meta": {str(k): v for k, v in meta.items()}, "rows": rows}


def cell_model(spec):
    """Modelo analítico: tokens e pares de atenção por escala (o porquê dos ganhos)."""
    cf = _cf(spec)
    scales = cf["scales"]
    rows, P_, Q_ = [], 0, 0
    for si, s in enumerate(scales):
        q = s * s
        pre = P_
        full = (pre + q) ** 2                       # o que a máscara aditiva FAZ
        need = pre * (pre + 1) // 2 + q * (pre + q)  # o que o prefix-LM PRECISA
        rows.append({"scale": s, "prefix": pre, "queries": q,
                     "seq": pre + q, "attn_full": full, "attn_need": need})
        P_ += q
    tot = {"lsum": cf["lsum"],
           "tokens_baseline": sum(r["seq"] for r in rows),
           "attn_full": sum(r["attn_full"] for r in rows),
           "attn_need": sum(r["attn_need"] for r in rows)}
    tot["token_ratio"] = round(tot["tokens_baseline"] / tot["lsum"], 3)
    tot["attn_ratio"] = round(tot["attn_full"] / tot["attn_need"], 3)
    return {"kind": "model", "sz": cf["sz"], "down": cf["down"], "rows": rows, **tot}


CELL_FN = {"step": cell_step, "equiv": cell_equiv, "traj": cell_traj, "model": cell_model,
           "ladder": cell_ladder, "latent": cell_latent}


# ===================================================================================== #
# orquestrador                                                                         #
# ===================================================================================== #
def run_isolated(spec, timeout=3600):
    code = json.dumps(spec)
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--cell", code],
                       capture_output=True, text=True, timeout=timeout,
                       cwd=os.path.dirname(HERE))
    dt = time.time() - t0
    for line in r.stdout.splitlines():
        if line.startswith("CELL_JSON "):
            d = json.loads(line[10:])
            d["wall_s"] = round(dt, 1)
            return d
    print(r.stdout[-3000:], flush=True)
    print(r.stderr[-3000:], file=sys.stderr, flush=True)
    return {"kind": spec.get("kind"), "error": "no CELL_JSON (rc=%d)" % r.returncode,
            "variant": spec.get("variant")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="", help="(interno) executa uma célula e imprime JSON")
    ap.add_argument("--sz", type=int, default=256)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--hbs", type=int, default=8, help="bs do headline (baseline × fast)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--codes", default="random", choices=["real", "random"])
    ap.add_argument("--cg", action="store_true")
    ap.add_argument("--only", default="model,equiv,traj,step,latent")
    ap.add_argument("--no-latent", action="store_true")
    ap.add_argument("--big", action="store_true", help="também mede o modelo d1024/L16")
    ap.add_argument("--out", default="", help="caminho do JSON (default _opt/bench_par_train.json)")
    ap.add_argument("--merge", default="", help="merge de JSONs: 'a.json,b.json' -> escreve o --out")
    ap.add_argument("--cooldown", type=int, default=12,
                    help="segundos de pausa entre células (throttle térmico da CPU)")
    a = ap.parse_args(argv)

    if a.merge:
        reps = []
        for p in [x for x in a.merge.split(",") if x.strip()]:
            with open(p) as f:
                reps.append(json.load(f))
        rep = {"meta": reps[0]["meta"], "cells": [c for r in reps for c in r["cells"]]}
        out_json = a.out or OUT_JSON
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        write_md(rep, (out_json[:-5] + ".md") if out_json.endswith(".json") else OUT_MD)
        print("merged %d cells -> %s" % (len(rep["cells"]), out_json), flush=True)
        return

    if a.cell:
        spec = json.loads(a.cell)
        spec.setdefault("threads", a.threads)
        spec.setdefault("codes", a.codes)
        spec.setdefault("cg", a.cg)
        torch.set_num_threads(a.threads or torch.get_num_threads())
        d = CELL_FN[spec["kind"]](spec)
        print("CELL_JSON " + json.dumps(d), flush=True)
        return

    only = set(x.strip() for x in a.only.split(",") if x.strip())
    common = {"codes": a.codes, "cg": a.cg, "threads": a.threads}
    rep = {"meta": {"torch": torch.__version__,
                    "device": "cuda" if torch.cuda.is_available() else "cpu",
                    "cpu": P.dev_name() if torch.cuda.is_available() else "cpu",
                    "threads": a.threads or torch.get_num_threads(),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"), "sz": a.sz,
                    "bs": a.bs, "steps": a.steps},
           "cells": []}

    def add(spec):
        spec = dict(spec, **common)
        print("[cell] %s" % json.dumps({k: v for k, v in spec.items()
                                        if k in ("kind", "variant", "sz", "bs", "down",
                                                 "cfg")}), flush=True)
        if a.cooldown and rep["cells"]:
            time.sleep(a.cooldown)          # deixa a CPU esfriar (throttle térmico)
        d = run_isolated(spec)
        rep["cells"].append(d)
        flush(rep, a)
        return d

    def flush(r, args):
        """Salva JSON+MD a cada célula (o run é longo e o PC é compartilhado)."""
        p = args.out or OUT_JSON
        try:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(r, f, indent=2)
            write_md(r, (p[:-5] + ".md") if p.endswith(".json") else OUT_MD)
        except Exception as e:                                    # noqa: BLE001
            print("[warn] flush: %s" % str(e)[:80], flush=True)

    if "model" in only:
        for sz, down in ((a.sz, 0), (512, 16), (512, 8)):
            add({"kind": "model", "sz": sz, "down": down})

    if "equiv" in only:
        add({"kind": "equiv", "sz": a.sz, "bs": min(a.bs, 16), "nv": 256})

    if "traj" in only:
        add({"kind": "traj", "sz": a.sz, "bs": min(a.bs, 8), "steps": max(10, a.steps * 2),
             "nv": 256, "attn_dp": 0.0, "all_dp0": True})
        add({"kind": "traj", "sz": a.sz, "bs": min(a.bs, 8), "steps": max(10, a.steps * 2),
             "nv": 256, "attn_dp": 0.0, "all_dp0": False})

    if "step" in only:
        cuda = torch.cuda.is_available()
        FA = dict(FAST_CFG)
        if not cuda:
            FA["amp"] = "none"      # bf16 em CPU AVX2 é 30× MAIS LENTO (medido; ver doc)
        rounds = max(3, a.steps)
        # Cada linha é um PAR intercalado [baseline, variante] num processo só: janelas
        # curtas ⇒ o throttle térmico/lock não distorce a razão (o baseline sofre igual).
        for name, ov in ladder(cuda):
            if ov is None:
                continue
            add({"kind": "ladder", "sz": a.sz, "bs": a.bs, "rounds": rounds, "nv": 512,
                 "variants": [["baseline (ParGen)", None], [name, ov]]})
        # headline: baseline × fast completo, no bs do `scale_par.py train`
        add({"kind": "ladder", "sz": a.sz, "bs": a.hbs, "rounds": rounds, "nv": 512,
             "variants": [["baseline (ParGen)", None], ["fast (headline)", FA]]})
        # batch sweep (throughput): baseline × fast em bs crescentes
        for mult in (1, 2, 4):
            add({"kind": "ladder", "sz": a.sz, "bs": a.bs * mult, "rounds": 2, "nv": 512,
                 "variants": [["baseline (ParGen)", None],
                              ["fast (bs sweep)", FA]]})
        if not cuda:                # registro honesto: bf16 no CPU é um desastre
            add({"kind": "ladder", "sz": a.sz, "bs": 1, "rounds": 1, "nv": 32,
                 "variants": [["bf16 no CPU (não usar)", dict(FA, amp="bf16")]]})

    if "latent" in only and not a.no_latent:
        # D16 (LSUM 1365) × D8 (LSUM 5461) em 512, intercalados (bs=1)
        FA = dict(FAST_CFG) if torch.cuda.is_available() else dict(FAST_CFG, amp="none")
        add({"kind": "latent", "sz": 512, "bs": 1, "rounds": max(2, a.steps),
             "nv": 32, "fast_cfg": FA})
        # o baseline em D8 não cabe em 8 GB (máscara+atenção): célula própria, que falha
        # e é reportada — é parte do resultado, não um bug do bench.
        add({"kind": "step", "sz": 512, "down": 8, "bs": 1, "steps": 1, "nv": 8,
             "variant": "baseline D8 (não cabe em 8 GB)"})

    if a.big:
        add({"kind": "step", "sz": a.sz, "bs": max(1, a.bs // 4), "steps": max(1, a.steps // 2),
             "nv": 32, "variant": "model-d1024", "dw": 1024, "nl": 16, "nh": 16,
             "cfg": FAST_CFG})

    out_json = a.out or OUT_JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    out_md = (out_json[:-5] + ".md") if out_json.endswith(".json") else OUT_MD
    write_md(rep, out_md)
    print("\n-> %s\n-> %s" % (out_json, out_md), flush=True)


def write_md(rep, path=None):
    L = ["# Bench do TREINO paralelo (prefix-LM) — `_opt/bench_par_train.py`", ""]
    m = rep["meta"]
    L.append("- device: `%s` | torch `%s` | threads %d | %s"
             % (m["device"], m["torch"], m["threads"], m["time"]))
    L.append("")
    step_rows = []
    for c in rep["cells"]:
        if c.get("error"):
            L += ["## %s — ERRO" % c.get("variant", c["kind"]), "", "`%s`" % c["error"], ""]
            continue
        k = c["kind"]
        if k == "model":
            L += ["## analítico sz=%d down=%d (LSUM %d)" % (c["sz"], c["down"], c["lsum"]), "",
                  "| escala | prefixo | queries | seq | pares máscara | pares necessários |",
                  "|---:|---:|---:|---:|---:|---:|"]
            for r in c["rows"]:
                L.append("| %d | %d | %d | %d | %d | %d |"
                         % (r["scale"], r["prefix"], r["queries"], r["seq"],
                            r["attn_full"], r["attn_need"]))
            L += ["", "totais: tokens `%d` (%.2f× LSUM), pares `%d` vs `%d` (%.2f×)"
                  % (c["tokens_baseline"], c["token_ratio"], c["attn_full"],
                     c["attn_need"], c["attn_ratio"]), ""]
        elif k == "equiv":
            L += ["## equivalência sz=%d LSUM=%d bs=%d (ref CE %.6f)"
                  % (c["sz"], c["lsum"], c["bs"], c["ref_ce"]), "",
                  "| impl | max abs(Δlogit) | argmax agree | CE | ΔCE |", "|---|---:|---:|---:|---:|"]
            for r in c["rows"]:
                L.append("| %s | %.3e | %.6f | %.6f | %+.2e |"
                         % (r["name"], r["max_dlogit"], r["argmax_agree"], r["ce"],
                            r["ce"] - c["ref_ce"]))
            L.append("")
        elif k == "traj":
            L += ["## trajetória sz=%d bs=%d steps=%d attn_dp=%s dropout-geral-0=%s compile=%s"
                  % (c["sz"], c["bs"], c["steps"], c["attn_dropout"],
                     c.get("all_dp0"), c["compile"]), "",
                  "CE@1 %.6f → CE@%d %.6f | max abs(ΔCE) entre baseline e fast = %.2e | wall %.2fs vs %.2fs"
                  % (c["ce_first"], c["steps"], c["ce_last"], c["max_dce"],
                     c["baseline_s"], c["fast_s"]), "",
                  "```", "baseline " + " ".join("%.4f" % v for v in c["ce_baseline"]),
                  "fast     " + " ".join("%.4f" % v for v in c["ce_fast"]), "```", ""]
        elif k == "latent":
            L += ["## lever do latent (512, bs %d, %d rounds, intercalado)"
                  % (c["bs"], c["rounds"]), "",
                  "| variante | LSUM | ms/step | step/s | tok/s |", "|---|---:|---:|---:|---:|"]
            for r in c["rows"]:
                L.append("| %s | %d | %.1f | **%.2f** | %.0f |"
                         % (r["variant"], r["lsum"], r["ms_step"], r["step_s"], r["tok_s"]))
            by = {r["variant"]: r for r in c["rows"]}
            f16, f8 = by.get("fast D16"), by.get("fast D8")
            if f16 and f8:
                L += ["", "lever do latent (fast D8 / fast D16 em step/s) = **%.2f×**"
                      % (f8["step_s"] / f16["step_s"])]
            L.append("")
        elif k == "ladder":
            names = [r["variant"] for r in c["rows"]]
            title = ("par [%s]" % " × ".join(names)) if len(names) == 2 else "escada"
            L += ["## %s sz=%d down=%d LSUM=%d bs=%d (%d rounds, intercalado)"
                  % (title, c["sz"], c["down"], c["lsum"], c["bs"], c["rounds"]), "",
                  "| variante | ms/step | step/s | tok/s | ×baseline |", "|---|---:|---:|---:|---:|"]
            for r in c["rows"]:
                xb = ("**%.2f×**" % r["x_vs_baseline"]) if r.get("x_vs_baseline") else "—"
                L.append("| %s | %.0f | %.2f | %.0f | %s |"
                         % (r["variant"], r["ms_step"], r["step_s"], r["tok_s"], xb))
            L.append("")
        elif k == "step":
            step_rows.append(c)
    if step_rows:
        L += ["## step/s e tok/s (mesma máquina, mesmos pesos, mesmo bs)", "",
              "`ms/step` = **CPU-time** do processo (imune à carga de outros processos); "
              "`wall` = relógio de parede observado.", "",
              "| variante | sz | down | LSUM | bs | ms/step | wall ms | step/s | tok/s | nota |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for c in step_rows:
            note = "compile-err" if c.get("compile_error") else ""
            L.append("| %s | %d | %d | %d | %d | %.1f | %.1f | **%.2f** | %.0f | %s |"
                     % (c["variant"], c["sz"], c["down"], c["lsum"], c["bs"],
                        c["ms_step"], c.get("ms_wall", 0), c["step_s"], c["tok_s"], note))
        L.append("")

    # speedup vs baseline (por sz/down/bs)
    base = {}
    for c in step_rows:
        if c["variant"] == "baseline (ParGen)":
            base[(c["sz"], c["down"], c["bs"])] = c
    if base:
        L += ["### ganho vs baseline (mesmo sz/down/bs)", "",
              "| variante | bs | tok/s | ×tok/s |", "|---|---:|---:|---:|"]
        for c in step_rows:
            b = base.get((c["sz"], c["down"], c["bs"]))
            if b is None or b is c:
                continue
            L.append("| %s | %d | %.0f | **%.2fx** |"
                     % (c["variant"], c["bs"], c["tok_s"], c["tok_s"] / b["tok_s"]))
        L.append("")
    with open(path or OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()