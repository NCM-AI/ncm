"""BUILD ALINHADO v3 (fast) - parquet (FLUX-Reason / midjourney) builder.

Drop-in replacement for `exp21g_build_aligned_parquet.py`: same output contract
and filter (score / res>=minres / CLIP>=thr / scene regex / md5 dedup), same
aligned per-image output (codes + labels + text + tokens), same resumability.

ROBUST REWRITE (2026-12-09): the previous version used a 3-stage thread/queue
pipeline (`raw_q`/`dec_q`) plus `datasets.load_dataset(..., streaming=True)`, which
could **deadlock** (all threads idle, GPU 0 %, no error) on some files and on the
`datasets` streaming layer.  This version is **single-threaded and queue-free**:
it downloads the parquet with `hf_hub_download` and reads it with
`pyarrow.parquet.ParquetFile.iter_batches` (no network during iteration, no
queues).  Image decode is parallelised with a plain
`ThreadPoolExecutor.map` (join-per-batch, no cross-thread handoff), so there is
**no possible deadlock**.  A one-file download prefetch overlaps download with
processing.

Filter is applied **caption-first**: a row whose caption fails len/BAD/SCENE is
skipped *before* the image is decoded (a necessary condition of `ok_caption`, so
the accepted set is identical) — this is what makes FLUX affordable.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import requests
import torch
import torch.nn.functional as F
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp21b_build_aligned_full as B  # noqa: E402
import exp21c_build_aligned_fast as C  # noqa: E402

SZ = 512
CLIP_SZ = C.CLIP_SZ


def make_ok(relax):
    if not relax:
        return B.ok_caption

    def f(cap, w, h):
        if not cap or len(cap.split()) < 5:
            return False
        if B.BAD.search(cap):
            return False
        if w and h and w < h:
            return False
        return True
    return f


def pre_ok(cap, relax):
    """Necessary condition of okf()/ok_caption, evaluated without the image."""
    if not cap or len(cap.split()) < 5:
        return False
    if B.BAD.search(cap):
        return False
    if not relax and not B.SCENE.search(cap):
        return False
    return True


def resize_all(im):
    r = im.convert("RGB").resize((SZ, SZ))
    a512 = np.asarray(r, dtype=np.uint8)
    a224 = np.asarray(r.resize((CLIP_SZ, CLIP_SZ), Image.BICUBIC), dtype=np.uint8)
    return a512, a224


def decode_row(b):
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
        w, h = im.size
        a512, a224 = resize_all(im)
        return (a512, a224, w, h)
    except Exception:
        return None


def _img_bytes(v):
    """The HF Image feature serialises to struct{bytes,path} (or plain binary)."""
    if isinstance(v, dict):
        v = v.get("bytes")
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    return None


def run(a):
    tok = os.environ["HF_TOKEN"]
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    half = (not a.no_fp16) and dev == "cuda"
    LOCAL = bool(a.tars_list)
    prof = C.Prof()
    t_start = time.perf_counter()
    okf = make_ok(a.relax_caption)

    api = HfApi(token=tok)
    if not a.out_dir:
        api.create_repo(B.TEXT, repo_type="dataset", exist_ok=True)
    MAN = a.prefix + "/manifest.json"
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        mp = os.path.join(a.out_dir, "manifest.json")
        man = json.load(open(mp)) if os.path.exists(mp) else \
            {"done": [], "n": 0, "next_file": a.start}
    else:
        try:
            man = json.load(open(hf_hub_download(B.TEXT, MAN, repo_type="dataset", token=tok)))
        except Exception:
            man = {"done": [], "n": 0, "next_file": a.start}

    if LOCAL:
        files = [ln.strip() for ln in open(a.tars_list) if ln.strip()]
    else:
        files = sorted(x["path"] for x in requests.get(
            "https://huggingface.co/api/datasets/%s/tree/main/%s" % (a.src, a.subdir),
            headers={"Authorization": "Bearer " + tok}, timeout=60).json()
            if x["path"].endswith(".parquet"))
    if a.max_tars:
        files = files[:a.max_tars]
    start = max(a.start, int(man.get("next_file", a.start)))
    end = a.end if a.end > 0 else len(files)
    print("device=%s half=%s local=%s n=%d start=%d files=%d"
          % (dev, half, LOCAL, man["n"], start, len(files)), flush=True)

    models = C.Models(dev, half, a.batch, False)
    models.warmup()
    vq = C.load_vq(dev, tok, B.PURE)
    if a.vq_fp16 and half:
        vq = vq.half()
    emb = vq.codebook.weight.detach()
    embn = F.normalize(emb, dim=-1)
    prof.d.clear()
    t_pipe = time.perf_counter()
    prof.d["load_s"] = t_pipe - t_start

    import pyarrow.parquet as pq
    dcp = ThreadPoolExecutor(max(1, a.workers))
    dl = ThreadPoolExecutor(1) if not LOCAL else None
    fut = {}

    def _dl(path):
        t = time.perf_counter()
        try:
            p = hf_hub_download(a.src, path, repo_type="dataset", token=tok)
        except Exception as e:
            print("dl err", str(e)[:90], flush=True)
            p = None
        prof.add("download", time.perf_counter() - t)
        return p

    def ensure(j):
        if not LOCAL and j < end and j not in fut:
            fut[j] = dl.submit(_dl, files[j])

    seen = set()
    n = int(man["n"])
    buf = {"codes": [], "labels": [], "text": [], "tokens": []}
    buf_files = 0
    rows_left = [a.max_rows if a.max_rows else 10 ** 12]

    def commit():
        nonlocal buf, buf_files
        if not buf["codes"]:
            return
        codes = np.concatenate(buf["codes"], 0)
        labs = np.concatenate(buf["labels"], 0)
        txts = np.concatenate(buf["text"], 0)
        toks = np.concatenate(buf["tokens"], 0)
        part = a.prefix + "/part_%05d" % len(man["done"])
        man["done"] = list(man["done"]) + [part]
        man["n"] = n
        t = time.perf_counter()
        if a.out_dir:
            tag = part.replace("/", "_")
            for suf, arr in (("codes", codes), ("labels", labs), ("text", txts), ("tokens", toks)):
                np.save(os.path.join(a.out_dir, tag + "_" + suf + ".npy"), arr)
            json.dump(man, open(os.path.join(a.out_dir, "manifest.json"), "w"))
        else:
            T = os.environ.get("ALIGN_TMP", "/tmp")
            os.makedirs(T, exist_ok=True)
            hc, hl, ht, hk, hm = (os.path.join(T, x) for x in
                                  ("hc.npy", "hl.npy", "ht.npy", "hk.npy", "hman.json"))
            np.save(hc, codes); np.save(hl, labs); np.save(ht, txts); np.save(hk, toks)
            open(hm, "w").write(json.dumps(man))
            for attempt in range(30):
                try:
                    api.create_commit(repo_id=B.TEXT, repo_type="dataset", operations=[
                        CommitOperationAdd(part + "_codes.npy", hc),
                        CommitOperationAdd(part + "_labels.npy", hl),
                        CommitOperationAdd(part + "_text.npy", ht),
                        CommitOperationAdd(part + "_tokens.npy", hk),
                        CommitOperationAdd(MAN, hm)],
                        commit_message="aligned pq -> %d" % n)
                    break
                except Exception as e:
                    print("commit retry", str(e)[:90], flush=True)
                    time.sleep(min(120, 10 * (attempt + 1)))
        prof.add("write", time.perf_counter() - t)
        print("COMMIT", part, n, flush=True)
        buf = {"codes": [], "labels": [], "text": [], "tokens": []}
        buf_files = 0

    for fi in range(start, end):
        if n >= a.target or rows_left[0] <= 0:
            break
        ensure(fi)
        ensure(fi + 1)
        pth = files[fi] if LOCAL else fut.pop(fi).result()
        if not LOCAL:
            ensure(fi + 2)
        if pth is None:
            continue
        try:
            pf = pq.ParquetFile(pth)
        except Exception as e:
            print("parquet err", str(e)[:100], flush=True)
            if not LOCAL and not a.keep_tars:
                try:
                    os.remove(pth)
                except Exception:
                    pass
            continue
        names = set(pf.schema_arrow.names)
        capcol = a.cap_col if a.cap_col in names else (
            "caption_entity" if "caption_entity" in names else
            ("caption" if "caption" in names else None))
        use_score = a.score_col if a.score_col in names else None
        imgcol = a.img_col if a.img_col in names else "image"
        cols = [imgcol] + ([capcol] if capcol else []) + ([use_score] if use_score else [])
        t = time.perf_counter()
        cands = []
        ncand = 0
        try:
            for batch in pf.iter_batches(batch_size=256, columns=cols):
                ic = batch.column(0)
                cc = batch.column(1) if capcol else None
                sc = batch.column(len(cols) - 1) if use_score else None
                for i in range(batch.num_rows):
                    if rows_left[0] <= 0:
                        break
                    rows_left[0] -= 1
                    cap = (cc[i].as_py() or "") if cc is not None else ""
                    if not pre_ok(cap, a.relax_caption):
                        continue
                    if sc is not None and a.min_score > 0:
                        try:
                            if float(sc[i].as_py()) < a.min_score:
                                continue
                        except Exception:
                            pass
                    b = _img_bytes(ic[i].as_py())
                    if not b:
                        continue
                    cands.append((b, cap))
                    ncand += 1
        except Exception as e:
            print("read err", str(e)[:100], flush=True)
        prof.add("read", time.perf_counter() - t)

        # ---- decode (parallel) + exact filter + dedup + CLIP + VQ + text ----
        frows = 0
        for j0 in range(0, len(cands), a.batch):
            chunk = cands[j0:j0 + a.batch]
            t = time.perf_counter()
            dec = list(dcp.map(decode_row, [b for b, _ in chunk]))   # aligned; None kept
            prof.add("decode", time.perf_counter() - t)
            keep_idx = [k for k, d in enumerate(dec)
                        if d is not None and d[2] >= a.minres and d[3] >= a.minres
                        and okf(chunk[k][1], d[2], d[3])]
            if not keep_idx:
                continue
            dec = [dec[k] for k in keep_idx]
            caps2 = [chunk[k][1] for k in keep_idx]
            # dedup
            di = []
            for k, (a512, a224, w, h) in enumerate(dec):
                hsh = hashlib.md5(a512.tobytes()).hexdigest()
                if hsh in seen:
                    continue
                seen.add(hsh)
                di.append(k)
            dec = [dec[k] for k in di]
            caps2 = [caps2[k] for k in di]
            if not dec:
                continue
            t = time.perf_counter()
            prob = models.score([d[1] for d in dec])
            prof.add("clip", time.perf_counter() - t)
            kept = [k for k in range(len(dec)) if prob[k] >= a.thr]
            if not kept:
                continue
            vq_src = [dec[k][0] for k in kept]
            kcaps = [caps2[k] for k in kept]
            t = time.perf_counter()
            seq = C.vq_chunk(None, vq, emb, embn, vq_src, a.vq_batch, dev)
            prof.add("vq", time.perf_counter() - t)
            t = time.perf_counter()
            txt, toks = models.text(kcaps)
            prof.add("text", time.perf_counter() - t)
            lab = (torch.from_numpy(txt).to(dev) @ models.pf.t().float()).argmax(1) \
                .cpu().numpy().astype(np.uint8)
            buf["codes"].append(seq)
            buf["labels"].append(lab)
            buf["text"].append(txt.astype(np.float16))
            buf["tokens"].append(toks)
            n += len(kept)
            frows += len(kept)
        # ---- file done ----
        if not LOCAL and not a.keep_tars:
            try:
                os.remove(pth)
            except Exception:
                pass
        man["next_file"] = fi + 1
        prof.bump("files")
        if frows:
            buf_files += 1
        print("%-26s cands=%d kept+%d n=%d (%.0f/min)"
              % (files[fi][-26:], ncand, frows, n, n / max(1e-9, time.time() - t_pipe) * 60),
              flush=True)
        if buf_files >= a.commit_every:
            commit()
    commit()
    man["n"] = n
    if a.out_dir:
        json.dump(man, open(os.path.join(a.out_dir, "manifest.json"), "w"))
    prof.add("wall", time.perf_counter() - t_pipe)
    prof.d["kept"] = n
    prof.d["files_done"] = int(man.get("next_file", start)) - start
    return man, prof.d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="LucasFang/FLUX-Reason-6M")
    ap.add_argument("--subdir", default="Aesthetics-Part01")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--prefix", default="aligned2m/flux_a")
    ap.add_argument("--thr", type=float, default=0.65)
    ap.add_argument("--minres", type=int, default=512)
    ap.add_argument("--img-col", default="image")
    ap.add_argument("--cap-col", default="caption_composition")
    ap.add_argument("--score-col", default="score_composition")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--target", type=int, default=300000)
    ap.add_argument("--commit-every", type=int, default=8)
    # levers / compat
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--vq-batch", type=int, default=128)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--vq-fp16", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--qsize", type=int, default=512)          # accepted, unused
    ap.add_argument("--compile", action="store_true")          # accepted, unused
    ap.add_argument("--gpu-clip-prep", action="store_true")    # accepted, unused
    ap.add_argument("--cheap-clip", action="store_true")       # accepted, unused
    ap.add_argument("--relax-caption", action="store_true")
    # bench hooks
    ap.add_argument("--tars-list", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--max-tars", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--keep-tars", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--prof", action="store_true")
    a = ap.parse_args(argv)
    if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0") == "1":
        try:
            import hf_transfer  # noqa
        except Exception:
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    man, d = run(a)
    if a.prof or os.environ.get("ALIGN_PROF") == "1":
        print("ALIGN_PROF_JSON " + json.dumps(d), flush=True)
    print("FLUX_FAST_DONE", man["n"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
