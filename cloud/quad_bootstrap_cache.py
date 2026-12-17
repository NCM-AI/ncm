"""Bootstrap do cache memmap no workspace (rodar no compute CPU = GRATIS).

Cria em `<out>/`:
  general: codes_general.npy uint8[N,5461], toks_general.npy fp16[N,16,512],
           toks_s_general.npy fp16[N,16,512]  (dataset novo: all-text/general, 584.766)
  old:     codes_old.npy, toks_old.npy        (dataset antigo: land-text/aligned, 125.708)

Le a HF cache (baixa 1x se preciso) e escreve com open_memmap (RAM baixa).
Uso (no terminal do compute CPU):
  HF_TOKEN=... python -u cloud/quad_bootstrap_cache.py --which general --out cache
  HF_TOKEN=... python -u cloud/quad_bootstrap_cache.py --which old --out cache --old-prefixes aligned
"""
import argparse
import json
import os
import time

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

TOK = os.environ["HF_TOKEN"]
GENERAL_REPO = "jyrrj/ncm-codes-all-text"
OLD_REPO = "jyrrj/ncm-codes-land-text"


def log(*a):
    print(*a, flush=True)


def list_parts(api, repo, prefixes, want_short):
    files = api.list_repo_files(repo, repo_type="dataset")
    prefs = [p.strip().rstrip("/") + "/" for p in prefixes if p.strip()]
    codes = sorted(n for n in files if n.endswith("_codes.npy") and "/part_" in n
                   and any(n.startswith(p) for p in prefs))
    toks = set(n for n in files if n.endswith("_tokens.npy"))
    out = []
    for c in codes:
        t = c.replace("_codes.npy", "_tokens.npy")
        if t not in toks:
            continue
        s = c.replace("_codes.npy", "_tokens_s.npy")
        if want_short and s not in files:
            continue
        out.append((c, t, s if want_short else None))
    log("repo", repo, "prefixes", prefixes, "parts", len(out), "(de", len(codes), "codes)")
    return out


def build(tag, repo, parts, out_dir, want_short):
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor

    def dl(p):
        return hf_hub_download(repo, p, repo_type="dataset", token=TOK)

    paths = []
    with ThreadPoolExecutor(8) as ex:
        # baixa em streaming (mantem ordem): codes+tokens(+short) de cada part
        def one(part):
            c, t, s = part
            cc = hf_hub_download(repo, c, repo_type="dataset", token=TOK)
            tt = hf_hub_download(repo, t, repo_type="dataset", token=TOK)
            ss = hf_hub_download(repo, s, repo_type="dataset", token=TOK) if want_short else None
            return cc, tt, ss
        for i, res in enumerate(ex.map(one, parts)):
            paths.append(res)
            if (i + 1) % 25 == 0 or i + 1 == len(parts):
                log("download %s %d/%d %.0fs" % (tag, i + 1, len(parts), time.time() - t0))
    sizes = [np.load(c, mmap_mode="r").shape[0] for c, _, _ in paths]
    total = int(sum(sizes))
    log("TOTAL rows", tag, total, "%.0fs" % (time.time() - t0))
    os.makedirs(out_dir, exist_ok=True)
    from numpy.lib.format import open_memmap

    cpath = os.path.join(out_dir, "codes_%s.npy" % tag)
    tpath = os.path.join(out_dir, "toks_%s.npy" % tag)
    spath = os.path.join(out_dir, "toks_s_%s.npy" % tag)
    C = open_memmap(cpath, mode="w+", dtype=np.uint8, shape=(total, 5461))
    T = open_memmap(tpath, mode="w+", dtype=np.float16, shape=(total, 16, 512))
    S = open_memmap(spath, mode="w+", dtype=np.float16, shape=(total, 16, 512)) if want_short else None
    off = 0
    for i, (c, t, s) in enumerate(paths):
        m = sizes[i]
        C[off:off + m] = np.load(c, mmap_mode="r")
        T[off:off + m] = np.load(t, mmap_mode="r")
        if want_short:
            S[off:off + m] = np.load(s, mmap_mode="r")
        off += m
        if (i + 1) % 50 == 0 or i + 1 == len(paths):
            C.flush(); T.flush()
            if S is not None:
                S.flush()
            log("write %s %d/%d rows %d %.0fs" % (tag, i + 1, len(paths), off, time.time() - t0))
    C.flush(); T.flush()
    del C, T
    if S is not None:
        S.flush(); del S
    meta = {"tag": tag, "repo": repo, "rows": total, "parts": len(parts),
            "short": want_short, "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    open(os.path.join(out_dir, "meta_%s.json" % tag), "w").write(json.dumps(meta, indent=1))
    log("CACHE_READY", tag, "rows", total, "%.0fs" % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="general", choices=["general", "old", "both"])
    ap.add_argument("--out", default="cache")
    ap.add_argument("--old-prefixes", default="aligned")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    api = HfApi(token=TOK)
    if a.which in ("general", "both"):
        if not a.force and os.path.exists(os.path.join(a.out, "meta_general.json")):
            log("CACHE_EXISTS general")
        else:
            parts = list_parts(api, GENERAL_REPO, ["general"], True)
            build("general", GENERAL_REPO, parts, a.out, True)
    if a.which in ("old", "both"):
        if not a.force and os.path.exists(os.path.join(a.out, "meta_old.json")):
            log("CACHE_EXISTS old")
        else:
            parts = list_parts(api, OLD_REPO, a.old_prefixes.split(","), False)
            build("old", OLD_REPO, parts, a.out, False)
    log("BOOTSTRAP_DONE")


if __name__ == "__main__":
    main()
