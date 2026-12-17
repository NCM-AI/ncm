"""Bootstrap do cache memmap no workspace (rodar no compute CPU = GRATIS).

Streaming: baixa cada parte -> escreve no memmap -> APAGA o blob do cache HF
(disco de 100 GB: p/ ~1,5M imgs o cache final ~57 GB; baixar tudo antes estouraria).

Cria em `<out>/`:
  general: codes_general.npy uint8[N,5461], toks_general.npy fp16[N,16,512],
           toks_s_general.npy fp16[N,16,512]  (dataset novo: all-text/general)
  old:     codes_old.npy, toks_old.npy        (dataset antigo: land-text/aligned)

Uso (no terminal do compute CPU):
  HF_TOKEN=... python -u cloud/quad_bootstrap_cache.py --which general --out cache
  HF_TOKEN=... python -u cloud/quad_bootstrap_cache.py --which old --out cache --old-prefixes aligned
"""
import argparse
import json
import os
import re
import time

import numpy as np
import requests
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


def remote_rows(repo, path, tok):
    """Le so o cabecalho .npy (Range) p/ saber o numero de linhas sem baixar o arquivo."""
    url = "https://huggingface.co/datasets/%s/resolve/main/%s" % (repo, path)
    hdr = {"Authorization": "Bearer " + tok}
    try:
        r = requests.get(url, headers={**hdr, "Range": "bytes=0-511"}, timeout=60, allow_redirects=False)
        if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
            loc = r.headers["location"]
            if loc.startswith("/"):
                loc = "https://huggingface.co" + loc
            r = requests.get(loc, headers={"Range": "bytes=0-511"}, timeout=60)
        txt = r.content[:800].decode("latin1", errors="ignore")
        m = re.search(r"'shape':\s*\((\d+),", txt)
        if not m:
            m = re.search(r'"shape":\s*\[?(\d+),', txt)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    p = hf_hub_download(repo, path, repo_type="dataset", token=tok)
    n = int(np.load(p, mmap_mode="r").shape[0])
    drop_cached(p)
    return n


def drop_cached(p):
    if not p:
        return
    try:
        real = os.path.realpath(p)
    except Exception:
        real = p
    for f in {p, real}:
        try:
            if os.path.exists(f) or os.path.islink(f):
                os.remove(f)
        except Exception:
            pass


def build(tag, repo, parts, out_dir, want_short):
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    from numpy.lib.format import open_memmap

    # 1) total de linhas (so cabecalhos remotos)
    sizes = [0] * len(parts)
    with ThreadPoolExecutor(16) as ex:
        futs = {i: ex.submit(remote_rows, repo, parts[i][0], TOK) for i in range(len(parts))}
        for i, f in futs.items():
            sizes[i] = f.result()
    total = int(sum(sizes))
    log("TOTAL rows", tag, total, "parts", len(parts), "%.0fs" % (time.time() - t0))

    os.makedirs(out_dir, exist_ok=True)
    cpath = os.path.join(out_dir, "codes_%s.npy" % tag)
    tpath = os.path.join(out_dir, "toks_%s.npy" % tag)
    spath = os.path.join(out_dir, "toks_s_%s.npy" % tag)
    C = open_memmap(cpath, mode="w+", dtype=np.uint8, shape=(total, 5461))
    T = open_memmap(tpath, mode="w+", dtype=np.float16, shape=(total, 16, 512))
    S = open_memmap(spath, mode="w+", dtype=np.float16, shape=(total, 16, 512)) if want_short else None

    def fetch(part):
        c, t, s = part
        pc = hf_hub_download(repo, c, repo_type="dataset", token=TOK)
        pt = hf_hub_download(repo, t, repo_type="dataset", token=TOK)
        ps = hf_hub_download(repo, s, repo_type="dataset", token=TOK) if want_short else None
        return pc, pt, ps

    # 2) streaming: janela de 6 partes baixadas a frente; escreve e apaga o cache HF
    W = 6
    with ThreadPoolExecutor(W) as ex:
        futs = {}
        for j in range(min(W, len(parts))):
            futs[j] = ex.submit(fetch, parts[j])
        off = 0
        for i in range(len(parts)):
            pc, pt, ps = futs.pop(i).result()
            m = sizes[i]
            C[off:off + m] = np.load(pc, mmap_mode="r")
            T[off:off + m] = np.load(pt, mmap_mode="r")
            if want_short:
                S[off:off + m] = np.load(ps, mmap_mode="r")
            off += m
            drop_cached(pc)
            drop_cached(pt)
            if ps:
                drop_cached(ps)
            j = i + W
            if j < len(parts):
                futs[j] = ex.submit(fetch, parts[j])
            if (i + 1) % 25 == 0 or i + 1 == len(parts):
                C.flush(); T.flush()
                if S is not None:
                    S.flush()
                log("write %s %d/%d rows %d %.0fs" % (tag, i + 1, len(parts), off, time.time() - t0))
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
