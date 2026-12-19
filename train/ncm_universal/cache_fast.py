"""Fast/lazy Zillion/HF cache builder (CPU-only, no huggingface_hub needed).

Differences vs quad_bootstrap_cache.py:
  * pure `requests` + `numpy` (pytorch image already has both -> zero pip time);
  * direct HTTP range download straight into the preallocated target memmap
    via pwrite (no temp part files, no second copy, no HF cache cleanup);
  * parallel chunks/connections and parallel parts, with part 0..k prioritised;
  * writes `meta_<tag>.live.json` after every completed prefix part with
    `ready_rows` (rows 0..ready_rows-1 are fully written + fsynced), so a
    trainer can start after the first ~100-300 MB while the rest streams in;
  * final `meta_<tag>.json` is written at the end with the same keys as the
    old builder (backwards compatible).

Usage (CPU sandbox or GPU sandbox, background):
  HF_TOKEN=... python -u cloud/quad_cache_fast.py --which general --out cache
  HF_TOKEN=... python -u cloud/quad_cache_fast.py --which old --out cache --old-prefixes aligned
  # optional: --connections 16 --window 8 --limit-parts 0

Layout matches exp22/load_data:
  codes_<tag>.npy uint8[N,5461], toks_<tag>.npy fp16[N,16,512],
  toks_s_<tag>.npy fp16[N,16,512] (general).
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time

import numpy as np
import requests

GENERAL_REPO = "jyrrj/ncm-codes-all-text"
OLD_REPO = "jyrrj/ncm-codes-land-text"
HF_API = "https://huggingface.co/api/datasets"
HF_RESOLVE = "https://huggingface.co/datasets"


def log(*a):
    print(*a, flush=True)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _tok():
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_hf_token.txt")
    if os.path.exists(p):
        return open(p).read().strip()
    return ""


# ---------------------------------------------------------------------------
# HF listing / metadata over plain HTTP
# ---------------------------------------------------------------------------
def list_repo_tree_http(repo, tok, session=None):
    """All files + sizes in a dataset repo (paginated tree API, pure requests)."""
    s = session or requests.Session()
    headers = {"Authorization": "Bearer " + tok} if tok else {}
    url = "%s/%s/tree/main?recursive=true&limit=1000" % (HF_API, repo)
    out = []
    while url:
        r = s.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        for it in r.json():
            if it.get("type") == "file":
                out.append((it["path"], it.get("size")))
        link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def list_repo_files_http(repo, tok, session=None):
    """All files in a dataset repo (paginated tree API, pure requests)."""
    return [p for p, _ in list_repo_tree_http(repo, tok, session)]


def list_parts(files, prefixes, want_short):
    prefs = [p.strip().rstrip("/") + "/" for p in prefixes if p.strip()]
    codes = sorted(n for n in files if n.endswith("_codes.npy") and "/part_" in n
                   and any(n.startswith(p) for p in prefs))
    toks = set(n for n in files if n.endswith("_tokens.npy"))
    allset = set(files)
    out = []
    for c in codes:
        t = c.replace("_codes.npy", "_tokens.npy")
        if t not in toks:
            continue
        s = c.replace("_codes.npy", "_tokens_s.npy")
        if want_short and s not in allset:
            continue
        out.append((c, t, s if want_short else None))
    return out


def parse_npy_header(head):
    """Return (shape_tuple, dtype_descr, data_offset) from the first bytes."""
    if head[:6] != b"\x93NUMPY":
        raise ValueError("not npy")
    major = head[6]
    if major == 1:
        hlen = int.from_bytes(head[8:10], "little")
        start = 10
    elif major in (2, 3):
        hlen = int.from_bytes(head[8:12], "little")
        start = 12
    else:
        raise ValueError("npy version %d" % major)
    hdr = head[start:start + hlen].decode("latin1")
    m = re.search(r"'shape'\s*:\s*\(([^)]*)\)", hdr) or re.search(r'"shape"\s*:\s*\(([^)]*)\)', hdr)
    if not m:
        m = re.search(r"'shape'\s*:\s*\[([^\]]*)\]", hdr)
    if m:
        dims = tuple(int(x.strip()) for x in m.group(1).split(",") if x.strip())
    else:
        raise ValueError("no shape in npy header: %s" % hdr[:200])
    md = re.search(r"'descr'\s*:\s*'([^']+)'", hdr)
    descr = md.group(1) if md else ""
    return dims, descr, start + hlen


def _td_session():
    th = threading.local()
    if not hasattr(th, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": "ncm-cache-fast/1.0"})
        th.s = s
    return th.s


def resolve_part_file(repo, path, tok):
    """Resolve HF path -> (final direct URL, size, shape, data_offset).

    The initial Range request returns the npy header (first 2 KiB) and follows
    HF's 302 to the CDN signed URL; the returned URL is reused by all chunks.
    """
    url = "%s/%s/resolve/main/%s" % (HF_RESOLVE, repo, path)
    headers = {"Range": "bytes=0-2047"}
    if tok:
        headers["Authorization"] = "Bearer " + tok
    r = _td_session().get(url, headers=headers, timeout=60, allow_redirects=True)
    if r.status_code not in (200, 206):
        raise RuntimeError("resolve %s -> %s %s" % (path, r.status_code, r.text[:120]))
    final_url = r.url
    shape, descr, data_off = parse_npy_header(r.content[:2048])
    size = r.headers.get("X-Linked-Size")
    cr = r.headers.get("Content-Range", "")
    if cr and "/" in cr:
        try:
            size = cr.rsplit("/", 1)[1]
        except Exception:
            pass
    if not size:
        h = _td_session().head(final_url, timeout=60)
        size = h.headers.get("Content-Length")
    size = int(size) if size else None
    return final_url, size, shape, descr, data_off


def remote_rows_http(repo, path, tok):
    """Row count from remote npy header only (Range 2 KiB)."""
    _, _, shape, _, _ = resolve_part_file(repo, path, tok)
    return int(shape[0])


# ---------------------------------------------------------------------------
# Target file helpers
# ---------------------------------------------------------------------------
def create_memmap_file(path, dtype, shape):
    from numpy.lib.format import open_memmap
    m = open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    m.flush()
    del m
    with open(path, "rb") as f:
        head = f.read(2048)
    _, _, off = parse_npy_header(head)
    return off


_PWRITE_LOCK = threading.Lock()


def pwrite_all(fd, data, pos):
    if hasattr(os, "pwrite"):
        view = memoryview(data)
        done = 0
        while done < len(view):
            n = os.pwrite(fd, view[done:], pos + done)
            if n <= 0:
                raise IOError("pwrite failed")
            done += n
    else:  # Windows fallback (only for local unit tests)
        with _PWRITE_LOCK:
            os.lseek(fd, pos, os.SEEK_SET)
            os.write(fd, data)


def write_json_atomic(path, obj):
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def rows_from_file_size(size, row_bytes, name=""):
    """Infer npy row count from file size (header length = size % row_bytes).

    Accepts only sane npy header lengths (64..1024) and positive rows; returns
    (rows, header_len) or None if uncertain.
    """
    if not size or size <= row_bytes:
        return None
    rem = int(size) % int(row_bytes)
    rows = int(size) // int(row_bytes)
    if 64 <= rem <= 1024 and rows > 0:
        return rows, rem
    return None


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
class PartFiles:
    __slots__ = ("part_idx", "rows", "items")

    def __init__(self, part_idx, rows, items):
        self.part_idx = part_idx
        self.rows = rows
        self.items = items  # list of dicts (one per codes/tokens/tokens_s)


def build(tag, repo, parts, out_dir, want_short, tok, connections=16,
          window=8, chunk_mb=8, limit_parts=0, force=False, sizes_map=None):
    t0 = time.time()
    if limit_parts and limit_parts > 0:
        parts = parts[:limit_parts]
    os.makedirs(out_dir, exist_ok=True)
    live_path = os.path.join(out_dir, "meta_%s.live.json" % tag)
    final_path = os.path.join(out_dir, "meta_%s.json" % tag)

    # 1) row counts from repo file sizes (HF tree API already gives sizes)
    #    size = npy_header_len + rows * row_bytes -> rows, header_len inferred;
    #    only if inference fails/mismatches do we fetch 2 KiB headers.
    log("[fast] sizes for %d parts (%s) ..." % (len(parts), repo))
    t_res = time.time()
    sizes_map = sizes_map or {}
    hdr_fallback = {}
    sizes = []
    for i, (c, t, s) in enumerate(parts):
        rows = None
        ok = True
        checks = [(c, 5461), (t, 16384)]
        if want_short:
            checks.append((s, 16384))
        for path, rb in checks:
            sz = sizes_map.get(path)
            info = rows_from_file_size(sz, rb) if sz is not None else None
            if info is None:
                ok = False
                break
            if rows is None:
                rows = info[0]
            elif rows != info[0]:
                ok = False
                break
        if not ok or rows is None:
            # fallback: read remote npy header of codes file
            rows = remote_rows_http(repo, c, tok)
        sizes.append(int(rows))
    total = int(sum(sizes))
    log("[fast] TOTAL rows %d parts %d sizes %.2fs" % (total, len(parts), time.time() - t_res))

    # 2) preallocate target files (headers!)
    cpath = os.path.join(out_dir, "codes_%s.npy" % tag)
    tpath = os.path.join(out_dir, "toks_%s.npy" % tag)
    spath = os.path.join(out_dir, "toks_s_%s.npy" % tag)
    tgt = {
        "c": {"path": cpath, "dtype": np.uint8, "shape": (total, 5461),
              "row_bytes": 5461, "fd": None},
        "t": {"path": tpath, "dtype": np.float16, "shape": (total, 16, 512),
              "row_bytes": 16 * 512 * 2, "fd": None},
    }
    if want_short:
        tgt["s"] = {"path": spath, "dtype": np.float16, "shape": (total, 16, 512),
                    "row_bytes": 16 * 512 * 2, "fd": None}
    for role, d in tgt.items():
        d["data_off"] = create_memmap_file(d["path"], d["dtype"], d["shape"])
        d["fd"] = os.open(d["path"], os.O_RDWR)

    # 3) offsets per part + byte totals
    row_off = []
    acc = 0
    for m in sizes:
        row_off.append(acc)
        acc += m
    roles_needed = ["c", "t"] + (["s"] if want_short else [])
    total_bytes = int(total * sum(tgt[r]["row_bytes"] for r in roles_needed))

    # initial live meta
    meta = {"tag": tag, "repo": repo, "rows": total, "parts": len(parts),
            "short": want_short, "built_at": _now(), "status": "building",
            "ready_rows": 0, "parts_done": 0, "started_at": _now(), "t0": t0,
            "total_bytes": total_bytes}
    write_json_atomic(live_path, meta)

    # 4) resolve part headers/URLs lazily in part order (background pool),
    #    download chunks straight into target memmaps (no temp files).
    hdr_ex = cf.ThreadPoolExecutor(max_workers=12)
    hdr_futs = []
    for i, (c, t, s) in enumerate(parts):
        src = {"c": c, "t": t, "s": s}
        fm = {}
        for role in roles_needed:
            fm[role] = hdr_ex.submit(resolve_part_file, repo, src[role], tok)
        hdr_futs.append(fm)

    chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
    max_retry = 5

    def _fetch_chunk(task):
        fd, dst_off, url, src_path, src_off, start, end = task  # data bytes [start, end)
        want = end - start
        last_err = None
        for attempt in range(max_retry):
            try:
                headers = {"Range": "bytes=%d-%d" % (src_off + start, src_off + end - 1)}
                r = _td_session().get(url, headers=headers, timeout=120, stream=True)
                if r.status_code not in (200, 206):
                    raise RuntimeError("HTTP %s" % r.status_code)
                got = 0
                buf = bytearray()
                for chunk in r.iter_content(1024 * 1024):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) >= 4 * 1024 * 1024:
                        pwrite_all(fd, bytes(buf), dst_off + got)
                        got += len(buf)
                        buf.clear()
                if buf:
                    pwrite_all(fd, bytes(buf), dst_off + got)
                    got += len(buf)
                r.close()
                if got != want:
                    raise RuntimeError("short read %d/%d" % (got, want))
                return want
            except Exception as e:
                last_err = e
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError("chunk failed %s [%d:%d] %s" % (src_path, start, end, last_err))

    ex = cf.ThreadPoolExecutor(max_workers=max(1, connections))
    futures = {}
    next_submit = 0

    def _make_part(pi):
        items = []
        for role in roles_needed:
            final_url, fsize, shape, descr, src_off = hdr_futs[pi][role].result()
            d = tgt[role]
            exp_shape = (sizes[pi],) + tuple(d["shape"][1:])
            if tuple(shape) != exp_shape:
                raise RuntimeError("shape mismatch part %d role %s: %s != %s" % (
                    pi, role, shape, exp_shape))
            data_bytes = sizes[pi] * d["row_bytes"]
            dst_off = d["data_off"] + row_off[pi] * d["row_bytes"]
            if fsize is not None and fsize < src_off + data_bytes:
                raise RuntimeError("remote file too small part %d role %s: %s < %s" % (
                    pi, role, fsize, src_off + data_bytes))
            items.append({"role": role, "src_url": final_url,
                          "src_path": parts[pi][0 if role == "c" else 1 if role == "t" else 2],
                          "src_off": src_off, "dst_fd": d["fd"], "dst_off": dst_off,
                          "bytes": data_bytes})
        return PartFiles(pi, sizes[pi], items)

    def submit_part(pi):
        pf = _make_part(pi)
        futs = []
        for it in pf.items:
            n = it["bytes"]
            pos = 0
            while pos < n:
                end = min(n, pos + chunk_bytes)
                futs.append(ex.submit(_fetch_chunk, (
                    it["dst_fd"], it["dst_off"] + pos, it["src_url"], it["src_path"],
                    it["src_off"], pos, end)))
                pos = end
        futures[pi] = futs

    try:
        while next_submit < len(parts) and next_submit < window:
            submit_part(next_submit)
            next_submit += 1

        first_ready_logged = False
        bytes_acc = 0
        for i in range(len(parts)):
            for f in futures.pop(i):
                f.result()
            # rows now written; fsync before publishing ready_rows
            for d in tgt.values():
                os.fsync(d["fd"])
            done_rows = row_off[i] + sizes[i]
            bytes_acc += sizes[i] * sum(tgt[r]["row_bytes"] for r in roles_needed)
            meta.update({"ready_rows": done_rows, "parts_done": i + 1,
                         "updated": _now(), "ready_seconds": round(time.time() - t0, 2)})
            if not first_ready_logged and done_rows >= min(total, 2048):
                first_ready_logged = True
                meta["first_slice_seconds"] = round(time.time() - t0, 2)
                log("[fast] FIRST_SLICE_READY rows %d/%d parts %d %.1fs" % (
                    done_rows, total, i + 1, time.time() - t0))
            write_json_atomic(live_path, meta)
            if (i + 1) % 10 == 0 or i + 1 == len(parts) or done_rows == total:
                log("[fast] %s %d/%d rows %d/%d %.1fs (%.1f MB/s)" % (
                    tag, i + 1, len(parts), done_rows, total, time.time() - t0,
                    bytes_acc / 1e6 / max(0.1, time.time() - t0)))
            while next_submit < len(parts) and (next_submit - (i + 1)) < window:
                submit_part(next_submit)
                next_submit += 1
    except Exception as e:
        meta.update({"status": "error", "error": str(e)[:300], "updated": _now(),
                     "ready_rows": meta.get("ready_rows", 0)})
        write_json_atomic(live_path, meta)
        raise
    finally:
        ex.shutdown(wait=False)
        hdr_ex.shutdown(wait=False)
        for d in tgt.values():
            try:
                os.close(d["fd"])
            except Exception:
                pass

    # 5) final meta (same schema as quad_bootstrap_cache.py + extra fields)
    meta.update({"status": "done", "ready_rows": total, "parts_done": len(parts),
                 "built_at": _now(), "done_seconds": round(time.time() - t0, 2),
                 "updated": _now()})
    write_json_atomic(final_path, meta)
    write_json_atomic(live_path, meta)
    log("CACHE_READY", tag, "rows", total, "%.1fs" % (time.time() - t0))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="general", choices=["general", "old", "both"])
    ap.add_argument("--out", default="cache")
    ap.add_argument("--old-prefixes", default="aligned")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--connections", type=int, default=16)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--limit-parts", type=int, default=0,
                    help="debug only: build only first N parts")
    a = ap.parse_args()
    tok = _tok()
    if not tok:
        log("[fast] WARN: no HF_TOKEN (public fallback)")
    sess = requests.Session()
    tree_cache = {}
    sizes_cache = {}

    def get_tree(repo):
        if repo not in tree_cache:
            tree = list_repo_tree_http(repo, tok, sess)
            tree_cache[repo] = [p for p, _ in tree]
            sizes_cache[repo] = {p: sz for p, sz in tree if sz is not None}
        return tree_cache[repo]

    if a.which in ("general", "both"):
        fp = os.path.join(a.out, "meta_general.json")
        if not a.force and os.path.exists(fp):
            try:
                m = json.load(open(fp))
                if m.get("status", "done") == "done" and m.get("rows", 0) > 0:
                    log("CACHE_EXISTS general")
                else:
                    raise ValueError
            except Exception:
                raise SystemExit("partial/failed cache meta exists; use --force")
        else:
            files = get_tree(GENERAL_REPO)
            parts = list_parts(files, ["general"], True)
            log("[fast] repo", GENERAL_REPO, "parts", len(parts))
            build("general", GENERAL_REPO, parts, a.out, True, tok,
                  a.connections, a.window, a.chunk_mb, a.limit_parts,
                  a.force, sizes_cache.get(GENERAL_REPO, {}))
    if a.which in ("old", "both"):
        fp = os.path.join(a.out, "meta_old.json")
        if not a.force and os.path.exists(fp):
            try:
                m = json.load(open(fp))
                if m.get("status", "done") == "done" and m.get("rows", 0) > 0:
                    log("CACHE_EXISTS old")
                else:
                    raise ValueError
            except Exception:
                raise SystemExit("partial/failed cache meta exists; use --force")
        else:
            files = get_tree(OLD_REPO)
            parts = list_parts(files, a.old_prefixes.split(","), False)
            log("[fast] repo", OLD_REPO, "parts", len(parts))
            build("old", OLD_REPO, parts, a.out, False, tok,
                  a.connections, a.window, a.chunk_mb, a.limit_parts,
                  a.force, sizes_cache.get(OLD_REPO, {}))
    log("BOOTSTRAP_DONE")


if __name__ == "__main__":
    main()
