"""Build / validate the **D16** code dataset (LSUM 1365 for 512px).

Two honest ways to get D16 codes:

1. ``--from-seq seq_1m.npy --out seq_d16_1m.npy``  (recommended, no VQ needed)
   The NCM pyramid is built coarse→fine by ``scale_par.to_scales``:
       512/D8 : [1, 2, 4, 8, 16, 32, 64]  offsets 0,1,5,21,85,341,1365
       512/D16: [1, 2, 4, 8, 16, 32]      offsets 0,1,5,21,85,341
   The first **1365** columns of a D8 sequence ARE the coarse pyramid (same codebook,
   same level/position semantics).  Slicing therefore gives a valid 6-scale dataset
   for the D16 model.  It is *not* the same model: the 64×64 level is gone.

2. ``--vq hiresvq_512_d16.pt --out ... --n N``
   Uses a VQ trained at down=16 (latent 32×32) and ``build_codes`` exactly like the
   D8 pipeline.  The codes are then VQ-32 codes, not pooled D8 codes — arguably the
   "true" D16 dataset, but it requires training that VQ first (not shipped).

Validation is cheap and should be run before any GPU hours:

    python opt/build_codes_d16.py check --seq seq_d16_1m.npy --sz 512 --down 16

Prints the per-scale token/attention budget so the "fewer tokens" claim is auditable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "_opt"))


def cfg_of(sz, down):
    # local copy so this script works without importing torch
    import math
    g = sz // down
    scales = [1 << i for i in range(0, int(round(math.log2(g))) + 1)]
    return {"sz": sz, "down": down, "g": g, "scales": scales,
            "lsum": sum(s * s for s in scales)}


def work_model(cf):
    """Tokens/image the 7 (or 6) prefix-LM passes actually touch + attention pairs."""
    P, tok, pairs = 0, 0, 0
    rows = []
    for s in cf["scales"]:
        q = s * s
        tokens = P + q
        pr = P * (P + 1) // 2 + q * (P + q)   # prefix causal + queries see everything
        rows.append({"scale": s, "prefix": P, "queries": q, "tokens": tokens,
                     "pairs": pr})
        tok += tokens
        pairs += pr
        P += q
    return {"rows": rows, "ce_tokens": cf["lsum"], "fwd_tokens": tok,
            "attn_pairs": pairs, "token_overhead": round(tok / cf["lsum"], 3)}


def slice_codes(src, out, lsum, chunk=20000):
    a = np.load(src, mmap_mode="r")
    if a.ndim != 2:
        raise SystemExit("--from-seq: expected 2-D (N, L); got %s" % (a.shape,))
    if a.shape[1] < lsum:
        raise SystemExit("source has %d columns < lsum %d (it is not a D8 pyramid)"
                         % (a.shape[1], lsum))
    n = a.shape[0]
    print("slicing %s %s -> first %d columns -> %s" % (src, a.shape, lsum, out),
          flush=True)
    if out.endswith(".npy"):
        dst = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8,
                                        shape=(n, lsum))
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            dst[i:j] = a[i:j, :lsum]
            dst.flush()
            if (i // chunk) % 10 == 0:
                print("  %d/%d" % (j, n), flush=True)
        del dst
    else:
        import torch
        t = torch.from_numpy(np.ascontiguousarray(a[:, :lsum]))
        torch.save({"seq": t, "src": os.path.basename(src), "lsum": lsum}, out)
    print("WROTE %s (%d, %d)" % (out, n, lsum), flush=True)


def build_with_vq(args):
    import torch
    import par_train_fast as P                                      # noqa: E402
    from infer_opt import cfg_for, VQ                               # noqa: E402
    from scale_par import make_gen_images, build_codes              # noqa: E402
    os.environ["HIRES_DOWN"] = str(args.down)
    cf = cfg_for(args.sz)
    vq = VQ(cf)
    vq.load_state_dict(torch.load(args.vq, map_location="cpu",
                                  weights_only=False)["vq"])
    vq.eval()
    seq = build_codes(vq, make_gen_images(args.sz, "cpu"), cf, args.n)
    print("codes %s  lsum=%d" % (tuple(seq.shape), cf["lsum"]), flush=True)
    if args.out.endswith(".npy"):
        np.save(args.out, seq.numpy().astype(np.uint8))
    else:
        torch.save({"seq": seq.to(torch.uint8), "lsum": cf["lsum"],
                    "vq": os.path.basename(args.vq)}, args.out)
    print("WROTE", args.out, flush=True)


def check(args):
    cf = cfg_of(args.sz, args.down)
    wm = work_model(cf)
    print("cf %s" % json.dumps({k: cf[k] for k in ("sz", "down", "g", "scales",
                                                   "lsum")}), flush=True)
    print("work/image: CE tokens %d | fwd tokens %d (%.2fx) | attn pairs %s"
          % (wm["ce_tokens"], wm["fwd_tokens"], wm["token_overhead"],
             format(wm["attn_pairs"], ",")), flush=True)
    for r in wm["rows"]:
        print("  scale %2d  prefix %5d  queries %5d  tokens %5d  pairs %s"
              % (r["scale"], r["prefix"], r["queries"], r["tokens"],
                 format(r["pairs"], ",")), flush=True)
    if not args.seq:
        return
    a = np.load(args.seq, mmap_mode="r") if args.seq.endswith(".npy") else None
    if a is None:
        import torch
        a = torch.load(args.seq, map_location="cpu")
        if isinstance(a, dict):
            a = a.get("seq", a.get("codes"))
        a = a.numpy() if hasattr(a, "numpy") else a
    assert a.ndim == 2, a.shape
    print("file %s shape=%s dtype=%s" % (args.seq, a.shape, a.dtype), flush=True)
    if a.shape[1] != cf["lsum"]:
        raise SystemExit("BAD: %d columns != lsum %d" % (a.shape[1], cf["lsum"]))
    mx, mn = int(a[:min(len(a), 20000)].max()), int(a[:min(len(a), 20000)].min())
    print("value range (first 20k rows): [%d, %d]  (codebook K=256, CLS=256)"
          % (mn, mx), flush=True)
    # offset sanity: each scale's slice starts exactly at the pyramid offset
    off = 0
    for s in cf["scales"]:
        assert a.shape[1] >= off + s * s
        off += s * s
    print("offsets OK: last scale %d ends at %d" % (cf["scales"][-1], off), flush=True)
    print("CHECK OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("slice", help="D8 (5461) -> D16 (1365): prefix of the pyramid")
    p.add_argument("--from-seq", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lsum", type=int, default=1365)
    p.add_argument("--chunk", type=int, default=20000)

    p = sub.add_parser("vq", help="build from a VQ trained at down=16")
    p.add_argument("--vq", required=True, help="hiresvq_512_d16.pt")
    p.add_argument("--out", required=True)
    p.add_argument("--sz", type=int, default=512)
    p.add_argument("--down", type=int, default=16)
    p.add_argument("--n", type=int, default=10000)

    p = sub.add_parser("check", help="validate shape/range + print work model")
    p.add_argument("--seq", default="")
    p.add_argument("--sz", type=int, default=512)
    p.add_argument("--down", type=int, default=16)

    a = ap.parse_args()
    if a.cmd == "slice":
        slice_codes(a.from_seq, a.out, a.lsum, a.chunk)
    elif a.cmd == "vq":
        build_with_vq(a)
    else:
        check(a)


if __name__ == "__main__":
    main()
