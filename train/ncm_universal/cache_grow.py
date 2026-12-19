"""Growing lazy cache: preallocates capacity N rows and appends new HF parts as they appear.

For general dataset that keeps growing (jackyhate builder adds part_00079...):
- allocates codes/toks/toks_s memmaps with `capacity` rows;
- writes all current parts in order; then polls HF tree every --poll-sec and appends any
  new parts; updates meta_<tag>.live.json ready_rows after each part (fsync);
- stops when ready_rows >= --grow-to-rows (or capacity/time), writes final meta and
  live meta status=done with final_rows = written rows.

Usage:
  HF_TOKEN=... python -u cloud/quad_cache_grow.py --out cache --capacity 1560000 \
      --grow-to-rows 1500000 --poll-sec 20
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time

import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from . import cache_fast as Q  # noqa: E402

log = lambda *a: print(*a, flush=True)
now = Q._now


_th = threading.local()


def _sess():
    if not hasattr(_th, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": "ncm-cache-grow/1.0"})
        _th.s = s
    return _th.s


def _fetch_chunk(fd, dst_off, url, src_off, start, end, tok, retries=6):
    want = end - start
    last = None
    for attempt in range(retries):
        try:
            h = {"Range": "bytes=%d-%d" % (src_off + start, src_off + end - 1)}
            if tok:
                h["Authorization"] = "Bearer " + tok
            r = _sess().get(url, headers=h, timeout=180, stream=True)
            if r.status_code not in (200, 206):
                raise RuntimeError("HTTP %s" % r.status_code)
            got = 0
            buf = bytearray()
            for chunk in r.iter_content(1024 * 1024):
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) >= 4 * 1024 * 1024:
                    Q.pwrite_all(fd, bytes(buf), dst_off + got)
                    got += len(buf)
                    buf.clear()
            if buf:
                Q.pwrite_all(fd, bytes(buf), dst_off + got)
                got += len(buf)
            r.close()
            if got != want:
                raise RuntimeError("short read %d/%d" % (got, want))
            return want
        except Exception as e:
            last = e
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("chunk failed [%d:%d] %s" % (start, end, last))


def npy_rows(repo, part, sizes_map, tok):
    checks = [(part[0], 5461), (part[1], 16384), (part[2], 16384)]
    rows = None
    for path, rb in checks:
        info = Q.rows_from_file_size(sizes_map.get(path), rb)
        if info is None:
            rr = Q.remote_rows_http(repo, path, tok)
        else:
            rr = info[0]
        if rows is None:
            rows = rr
        if rr != rows:
            raise RuntimeError("rows mismatch %s: %s vs %s" % (path, rr, rows))
    return int(rows)


def write_part(repo, part, rows, tgt, row_offset, tok, connections=16, chunk_mb=8):
    """Download one part's 3 files into memmaps at row_offset; fsync."""
    roles = list(tgt.keys())
    srcmap = {"c": part[0], "t": part[1], "s": part[2] if len(part) > 2 else None}
    resolved = {}
    with cf.ThreadPoolExecutor(3) as ex:
        futs = {r: ex.submit(Q.resolve_part_file, repo, srcmap[r], tok) for r in roles}
        for r in roles:
            resolved[r] = futs[r].result()
    tasks = []
    for r in roles:
        url, fsize, shape, descr, src_off = resolved[r]
        d = tgt[r]
        if int(shape[0]) != int(rows):
            raise RuntimeError("shape mismatch %s: %s rows=%s" % (srcmap[r], shape, rows))
        nbytes = rows * d["row_bytes"]
        if fsize is not None and fsize < src_off + nbytes:
            raise RuntimeError("file too small %s" % srcmap[r])
        dst = d["data_off"] + row_offset * d["row_bytes"]
        chunk = max(1, chunk_mb) * 1024 * 1024
        pos = 0
        while pos < nbytes:
            end = min(nbytes, pos + chunk)
            tasks.append((d["fd"], dst + pos, url, src_off, pos, end))
            pos = end
    with cf.ThreadPoolExecutor(max_workers=max(1, connections)) as ex:
        futs = [ex.submit(_fetch_chunk, t[0], t[1], t[2], t[3], t[4], t[5], tok) for t in tasks]
        for f in futs:
            f.result()
    for d in tgt.values():
        os.fsync(d["fd"])


def get_parts(repo, tok, sess, prefix, want_short):
    tree = Q.list_repo_tree_http(repo, tok, sess)
    files = [p for p, _ in tree]
    sizes = {p: sz for p, sz in tree if sz is not None}
    parts = Q.list_parts(files, [prefix], want_short)
    return parts, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=Q.GENERAL_REPO)
    ap.add_argument("--prefix", default="general")
    ap.add_argument("--tag", default="general")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--capacity", type=int, default=1560000)
    ap.add_argument("--grow-to-rows", type=int, default=1500000)
    ap.add_argument("--poll-sec", type=float, default=20.0)
    ap.add_argument("--connections", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--max-hours", type=float, default=24.0)
    a = ap.parse_args()
    tok = Q._tok()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    live_path = os.path.join(a.out, "meta_%s.live.json" % a.tag)
    final_path = os.path.join(a.out, "meta_%s.json" % a.tag)
    cap = int(a.capacity)

    # 1) preallocate memmaps (capacity rows) + open fds
    cpath = os.path.join(a.out, "codes_%s.npy" % a.tag)
    tpath = os.path.join(a.out, "toks_%s.npy" % a.tag)
    spath = os.path.join(a.out, "toks_s_%s.npy" % a.tag)
    tgt = {
        "c": {"path": cpath, "dtype": np.uint8, "shape": (cap, 5461), "row_bytes": 5461},
        "t": {"path": tpath, "dtype": np.float16, "shape": (cap, 16, 512), "row_bytes": 16 * 512 * 2},
        "s": {"path": spath, "dtype": np.float16, "shape": (cap, 16, 512), "row_bytes": 16 * 512 * 2},
    }
    for r, d in tgt.items():
        d["data_off"] = Q.create_memmap_file(d["path"], d["dtype"], d["shape"])
        d["fd"] = os.open(d["path"], os.O_RDWR)
    meta = {"tag": a.tag, "repo": a.repo, "rows": cap, "capacity": cap,
            "target_rows": int(a.grow_to_rows), "ready_rows": 0, "parts_done": 0,
            "short": True, "status": "live", "started_at": now(), "t0": t0,
            "updated": now(), "live_grow": True}
    Q.write_json_atomic(live_path, meta)

    sess = requests.Session()
    processed = set()
    rows_written = 0
    parts_done = 0
    overflow = False
    first_logged = False
    poll = max(2.0, float(a.poll_sec))
    try:
        while True:
            if time.time() - t0 > a.max_hours * 3600:
                log("[grow] max-hours reached")
                break
            if rows_written >= a.grow_to_rows:
                break
            parts, sizes = get_parts(a.repo, tok, sess, a.prefix, True)
            todo = [p for p in parts if p[0] not in processed]
            if not todo:
                log("[grow] wait new parts: written=%d target=%d (known parts %d)" % (
                    rows_written, a.grow_to_rows, len(parts)))
                time.sleep(poll)
                continue
            for part in todo:
                try:
                    rows = npy_rows(a.repo, part, sizes, tok)
                except Exception as e:
                    log("[grow] rows err %s: %s" % (part[0], str(e)[:120]))
                    processed.add(part[0])  # skip bad part
                    continue
                if rows_written + rows > cap:
                    log("[grow] CAPACITY %d + %d > %d -> stop" % (rows_written, rows, cap))
                    overflow = True
                    break
                tp = time.time()
                log("[grow] write %s rows=%d at %d/%d ..." % (part[0], rows, rows_written, cap))
                write_part(a.repo, part, rows, tgt, rows_written, tok, a.connections, a.chunk_mb)
                rows_written += rows
                parts_done += 1
                processed.add(part[0])
                meta.update({"ready_rows": rows_written, "parts_done": parts_done,
                             "updated": now(), "ready_seconds": round(time.time() - t0, 2)})
                if not first_logged and rows_written >= 2048:
                    first_logged = True
                    meta["first_slice_seconds"] = round(time.time() - t0, 2)
                    log("[grow] FIRST_SLICE_READY rows %d/%d %.1fs" % (
                        rows_written, a.grow_to_rows, time.time() - t0))
                Q.write_json_atomic(live_path, meta)
                log("[grow] DONE %s rows=+%d total=%d/%d %.1fs" % (
                    part[0].split("/")[-1], rows, rows_written, a.grow_to_rows, time.time() - tp))
                if rows_written >= a.grow_to_rows:
                    break
            if overflow:
                break
            if rows_written >= a.grow_to_rows:
                break
    except Exception as e:
        meta.update({"status": "error", "error": str(e)[:300], "updated": now(),
                     "ready_rows": rows_written})
        Q.write_json_atomic(live_path, meta)
        raise
    finally:
        for d in tgt.values():
            try:
                os.close(d["fd"])
            except Exception:
                pass
    final = dict(meta)
    final.update({"status": "done", "rows": rows_written, "final_rows": rows_written,
                  "ready_rows": rows_written, "parts_done": parts_done,
                  "built_at": now(), "done_seconds": round(time.time() - t0, 2), "updated": now()})
    live_final = dict(meta)
    live_final.update({"status": "done", "rows": cap, "capacity": cap,
                       "final_rows": rows_written, "ready_rows": rows_written,
                       "parts_done": parts_done, "built_at": now(),
                       "done_seconds": round(time.time() - t0, 2), "updated": now()})
    Q.write_json_atomic(final_path, final)
    Q.write_json_atomic(live_path, live_final)
    log("[grow] CACHE_GROW_DONE rows=%d parts=%d %.1fs" % (rows_written, parts_done, time.time() - t0))


if __name__ == "__main__":
    main()
