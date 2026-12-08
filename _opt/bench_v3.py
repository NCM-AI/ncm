"""Bench da v3 do TREINO paralelo (mesmo objetivo, execução melhor).

Responde, com números, a duas perguntas:
  1. **Quanto** cada lever da v3 dá no step REAL (bs=bs, 512/D8, d1024/L16/NH16)?
     Medição INTERCALADA (rounds alternados, min por variante) — a GPU do molab é
     compartilhada com o builder de códigos, então wall-clock de uma medida isolada
     não é comparável a outra feita minutos depois.
  2. **A trajetória de CE muda?** v2 × v3 na GPU, mesmos pesos iniciais, mesmos
     batches, N passos — reporta max|ΔCE| (esperado: ruído de bf16 + arredondamento
     dos pesos do LayerNorm, que é a única mudança numérica da v3).

Uso:
    python _opt/bench_v3.py --sz 512 --down 8 --bs 8 --steps 3 --rounds 3
    python _opt/bench_v3.py --only traj --steps 20
Saída: _opt/bench_v3.json + _opt/bench_v3.md (incremental).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import par_train_fast as P                                        # noqa: E402
from infer_opt import cfg_for                                     # noqa: E402

OUT_JSON = os.path.join(HERE, "bench_v3.json")
OUT_MD = os.path.join(HERE, "bench_v3.md")

# escada da v3: cada linha acumula UM lever de implementação
LADDER = [
    ("v2 (eager bf16)", dict(amp="bf16", fused=True)),
    ("+ ln_bf16", dict(amp="bf16", fused=True, ln_bf16=True)),
    ("+ zero_dropout", dict(amp="bf16", fused=True, ln_bf16=True, zero_dropout=True)),
    ("+ graph (v3)", dict(amp="bf16", fused=True, ln_bf16=True, zero_dropout=True,
                          graph=True)),
]


def _sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn, n, dev):
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / n


def _build(a, device):
    if a.down:
        os.environ["HIRES_DOWN"] = str(a.down)
    cf = cfg_for(a.sz)
    net = P.build_net(cf, a.dw or None, a.nl or None, a.nh or None, device)
    seq = P.random_codes(a.nv, cf["lsum"], "cpu", seed=1)
    return cf, net, seq


def _set_dropout(net, p):
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p


def cell_step(a, device):
    """Escada intercalada + varredura de batch."""
    cf, net, seq = _build(a, device)
    net.train()
    bs = a.bs
    p0 = 0.1
    npar = sum(p.numel() for p in net.parameters())

    trs = []
    for name, ov in LADDER:
        _set_dropout(net, 0.1)                     # estado limpo antes de construir
        tr = P.ParTrainer(net, cf, seq, device, P.FastCfg(**ov), lr=1e-4, bs=bs,
                          log_every=0, seed=1)
        if ov.get("zero_dropout"):
            _set_dropout(net, 0.0)
        trs.append((name, tr, ov.get("zero_dropout", False), ov.get("graph", False)))
        tr.step()                                  # warmup/JIT
    _set_dropout(net, 0.1)

    best = {name: 1e9 for name, _, _, _ in trs}
    for r in range(a.rounds):
        order = trs if r % 2 == 0 else list(reversed(trs))
        for name, tr, zd, _g in order:
            _set_dropout(net, 0.0 if zd else p0)
            dt = _time(tr.step, a.steps, device)
            best[name] = min(best[name], dt)

    base = best[trs[0][0]]
    rows = [{"variant": name, "cfg": ov,
             "ms_update": round(best[name] * 1e3, 1),
             "upd_s": round(1 / best[name], 3),
             "tok_s": round(bs * cf["lsum"] / best[name]),
             "x_vs_v2": round(base / best[name], 3)}
            for name, ov in LADDER]
    out = {"kind": "ladder", "device": device, "sz": cf["sz"], "down": cf["down"],
           "lsum": cf["lsum"], "bs": bs, "rounds": a.rounds, "steps": a.steps,
           "params_m": round(npar / 1e6, 3), "rows": rows,
           "graph_error": trs[-1][1].graph_error, "ln_bf16": True}
    print(json.dumps(out["rows"], indent=1), flush=True)

    # varredura de batch da v3 (o bs maior é o outro lever de throughput)
    sweep = []
    for b in a.sweep:
        try:
            _set_dropout(net, 0.0)
            tr = P.ParTrainer(net, cf, seq, device, P.FastCfg(**LADDER[-1][1]), lr=1e-4,
                              bs=b, log_every=0, seed=1)
            tr.step()
            dt = _time(tr.step, max(2, a.steps - 1), device)
            sweep.append({"bs": b, "ms_update": round(dt * 1e3, 1),
                          "upd_s": round(1 / dt, 3),
                          "tok_s": round(b * cf["lsum"] / dt),
                          "x_vs_v2": round(base / dt, 3),
                          "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)})
            print("  v3 bs=%d  %.0f tok/s (%.2fx)" % (b, sweep[-1]["tok_s"],
                                                     base / dt), flush=True)
            del tr
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:                                    # noqa: BLE001
            sweep.append({"bs": b, "error": str(e)[:120]})
            print("  v3 bs=%d FAIL %s" % (b, str(e)[:110]), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    return out, sweep


def cell_traj(a, device):
    """Mesma trajetória? v2 × v3, mesmos pesos/batches, N passos (GPU bf16)."""
    cf, net, seq = _build(a, device)
    sd0 = {k: v.detach().clone() for k, v in net.state_dict().items()}
    bs, steps = a.bs, a.steps
    g = torch.Generator().manual_seed(11)
    batches = [torch.randint(0, seq.shape[0], (bs,), generator=g) for _ in range(steps)]

    def run(cfg, zd):
        net.load_state_dict(sd0)
        _set_dropout(net, 0.0 if zd else 0.0)      # dropout 0 nos DOIS: só matemática
        tr = P.ParTrainer(net, cf, seq, device, cfg, lr=a.lr, bs=bs, log_every=0, seed=5)
        _set_dropout(net, 0.0)
        ces = []
        for b in batches:
            tr._fixed = b
            ces.append(tr.step())
        return ces

    v2 = run(P.FastCfg(amp="bf16", fused=True, zero_dropout=True), True)
    v3 = run(P.FastCfg(amp="bf16", fused=True, ln_bf16=True, zero_dropout=True), True)
    d = [abs(x - y) for x, y in zip(v2, v3)]

    # o graph calcula a MESMA loss para o MESMO batch?
    graph_dloss, graph_err = None, None
    try:
        cfg_g = P.FastCfg(amp="bf16", fused=True, ln_bf16=True, zero_dropout=True, graph=True)
        trg = P.ParTrainer(net, cf, seq, device, cfg_g, lr=a.lr, bs=bs, log_every=0, seed=5)
        graph_err = trg.graph_error
        if trg._g is not None:
            b = batches[0]
            trg.opt.zero_grad(set_to_none=False)
            trg._static.copy_(seq[b])
            trg._g.replay()
            lg = float(trg._gloss.detach())
            with torch.no_grad():
                le = float(trg.fast.loss(seq[b].to(device)).detach())
            graph_dloss = abs(lg - le)
            print("  graph: loss %.6f vs eager %.6f  |d| %.2e" % (lg, le, graph_dloss),
                  flush=True)
        del trg
    except Exception as e:                                        # noqa: BLE001
        graph_err = str(e)[:150]
    out = {"kind": "traj", "device": device, "sz": cf["sz"], "lsum": cf["lsum"],
           "bs": bs, "steps": steps, "ce_v2": [round(v, 5) for v in v2],
           "ce_v3": [round(v, 5) for v in v3], "max_dce": max(d),
           "ce_first": v2[0], "ce_last_v2": v2[-1], "ce_last_v3": v3[-1],
           "graph_dloss": graph_dloss, "graph_error": graph_err}
    print("  traj: CE %.5f -> v2 %.5f / v3 %.5f | max|dCE| %.2e"
          % (v2[0], v2[-1], v3[-1], max(d)), flush=True)
    return out


def write_md(rep, path):
    L = ["# bench v3 — treino paralelo (prefix-LM)", "",
         "- device `%s` | torch `%s` | %s" % (rep["meta"]["device"], rep["meta"]["torch"],
                                              rep["meta"]["time"]), ""]
    for c in rep["cells"]:
        if c["kind"] == "ladder":
            L += ["## escada (sz=%d down=%d LSUM=%d bs=%d, %d rounds intercalados)"
                  % (c["sz"], c["down"], c["lsum"], c["bs"], c["rounds"]), "",
                  "| variante | ms/update | upd/s | tok/s | ×v2 |", "|---|---:|---:|---:|---:|"]
            for r in c["rows"]:
                L.append("| %s | %.0f | %.2f | %d | **%.2fx** |"
                         % (r["variant"], r["ms_update"], r["upd_s"], r["tok_s"],
                            r["x_vs_v2"]))
            if c.get("graph_error"):
                L += ["", "graph: `%s`" % c["graph_error"]]
            L.append("")
            if c.get("sweep"):
                L += ["| bs (v3) | ms/update | upd/s | tok/s | ×v2(bs=%d) | pico GB |"
                      % c["bs"], "|---:|---:|---:|---:|---:|---:|"]
                for s in c["sweep"]:
                    if "error" in s:
                        L.append("| %d | — | — | — | — | %s |"
                                 % (s["bs"], s["error"][:60]))
                    else:
                        L.append("| %d | %.0f | %.2f | %d | **%.2fx** | %.1f |"
                                 % (s["bs"], s["ms_update"], s["upd_s"], s["tok_s"],
                                    s["x_vs_v2"], s["peak_gb"]))
                L.append("")
        elif c["kind"] == "traj":
            L += ["## trajetória (bs=%d, %d passos, mesmos batches/pesos)" % (c["bs"], c["steps"]),
                  "", "CE@1 %.5f | final v2 %.5f | final v3 %.5f | **max|ΔCE| %.2e**"
                  % (c["ce_first"], c["ce_last_v2"], c["ce_last_v3"], c["max_dce"]), ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sz", type=int, default=512)
    ap.add_argument("--down", type=int, default=8)
    ap.add_argument("--dw", type=int, default=1024)
    ap.add_argument("--nl", type=int, default=16)
    ap.add_argument("--nh", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--nv", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--sweep", default="8,16")
    ap.add_argument("--only", default="step,traj")
    ap.add_argument("--graph", action="store_true", help="traj com graph")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    a.sweep = [int(x) for x in str(a.sweep).split(",") if x.strip()]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    rep = {"meta": {"device": device, "torch": torch.__version__,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}, "cells": []}
    only = set(x.strip() for x in a.only.split(",") if x.strip())

    def flush():
        p = a.out or OUT_JSON
        with open(p, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        write_md(rep, (p[:-5] + ".md") if p.endswith(".json") else OUT_MD)

    if "step" in only:
        out, sweep = cell_step(a, device)
        out["sweep"] = sweep
        rep["cells"].append(out)
        flush()
    if "traj" in only:
        rep["cells"].append(cell_traj(a, device))
        flush()
    print("-> %s" % (a.out or OUT_JSON), flush=True)


if __name__ == "__main__":
    main()
