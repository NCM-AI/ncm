"""Mede o lever do latent (D16 × D8 em 512) em processos SEPARADOS.

Um processo por variante (8 GB de RAM: o D8 não cabe com dois modelos). O efeito é
~7×, muito acima do ruído de ±10% desta máquina, então não precisa intercalar.

    python _opt/_bench_latent.py            # roda e escreve _opt/bench_par_latent.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_par_train as B                                          # noqa: E402

FAST = dict(B.FAST_CFG, amp="none")          # CPU: bf16 é 30× mais lento
CELLS = [
    {"kind": "step", "sz": 512, "down": 16, "bs": 1, "steps": 2, "nv": 32,
     "variant": "baseline (ParGen) D16", "threads": 2},
    {"kind": "step", "sz": 512, "down": 16, "bs": 1, "steps": 2, "nv": 32,
     "variant": "fast D16", "cfg": FAST, "threads": 2},
    {"kind": "step", "sz": 512, "down": 8, "bs": 1, "steps": 1, "nv": 8,
     "variant": "fast D8", "cfg": FAST, "threads": 2},
    {"kind": "step", "sz": 512, "down": 8, "bs": 1, "steps": 1, "nv": 8,
     "variant": "baseline (ParGen) D8", "threads": 2},
]

if __name__ == "__main__":
    out = {"meta": {"torch": __import__("torch").__version__, "device": "cpu"},
           "cells": []}
    for c in CELLS:
        print("[cell] %s" % c["variant"], flush=True)
        d = B.run_isolated(c, timeout=3600)
        out["cells"].append(d)
        with open(os.path.join(HERE, "bench_par_latent.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print("   -> %s" % ({k: d.get(k) for k in ("ms_step", "step_s", "tok_s", "error")}),
              flush=True)
    print("LATENT_DONE", flush=True)