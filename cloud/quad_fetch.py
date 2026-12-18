"""Fast pure-requests parallel-range HF dataset file downloader.

Usage: HF_TOKEN=... python quad_fetch.py <repo> <path_in_repo> <dest> [--connections 16]
Exit 42 if the file does not exist (404). Writes atomically via .tmp, using
parallel HTTP Range chunks written straight into dest (no python-hub needed).
"""
import concurrent.futures as cf
import os
import sys
import threading
import time

import requests

tok = os.environ.get("HF_TOKEN", "")
if not tok:
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_hf_token.txt")
    if os.path.exists(p):
        tok = open(p).read().strip()
args = [a for a in sys.argv[1:]]
conns = 16
if "--connections" in args:
    i = args.index("--connections")
    conns = int(args[i + 1])
    del args[i:i + 2]
repo, path, dest = args[0], args[1], args[2]
url = "https://huggingface.co/datasets/%s/resolve/main/%s" % (repo, path)
h = {"Authorization": "Bearer " + tok} if tok else {}
t0 = time.time()


def _session():
    th = threading.local()
    if not hasattr(th, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": "ncm-fetch-fast/1.0"})
        th.s = s
    return th.s


def pwrite_all(fd, data, pos):
    if hasattr(os, "pwrite"):
        view = memoryview(data)
        done = 0
        while done < len(view):
            n = os.pwrite(fd, view[done:], pos + done)
            if n <= 0:
                raise IOError("pwrite failed")
            done += n
    else:
        os.lseek(fd, pos, os.SEEK_SET)
        os.write(fd, data)


r = _session().get(url, headers={**h, "Range": "bytes=0-0"}, timeout=120, stream=True,
                   allow_redirects=True)
if r.status_code == 404:
    print("NOT_FOUND", repo, path)
    sys.exit(42)
if r.status_code not in (200, 206):
    print("HTTP", r.status_code, r.text[:200])
    sys.exit(1)
final_url = r.url
cr = r.headers.get("Content-Range", "")
total = int(cr.rsplit("/", 1)[1]) if "/" in cr else None
if total is None:
    cl = r.headers.get("Content-Length")
    total = int(cl) if cl else None
r.close()
if not total:
    print("NO_SIZE")
    sys.exit(1)

chunk = 8 * 1024 * 1024
tasks = []
pos = 0
while pos < total:
    end = min(total, pos + chunk)
    tasks.append((pos, end))
    pos = end


def fetch(task):
    start, end = task
    want = end - start
    last = None
    for attempt in range(5):
        try:
            rr = _session().get(final_url, headers={"Range": "bytes=%d-%d" % (start, end - 1)},
                                timeout=120, stream=True)
            if rr.status_code not in (200, 206):
                raise RuntimeError("HTTP %s" % rr.status_code)
            got = 0
            buf = bytearray()
            for ch in rr.iter_content(1024 * 1024):
                if not ch:
                    continue
                buf.extend(ch)
                if len(buf) >= 4 * 1024 * 1024:
                    pwrite_all(fd_holder[0], bytes(buf), start + got)
                    got += len(buf)
                    buf.clear()
            if buf:
                pwrite_all(fd_holder[0], bytes(buf), start + got)
                got += len(buf)
            rr.close()
            if got != want:
                raise RuntimeError("short %d/%d" % (got, want))
            return want
        except Exception as e:
            last = e
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("chunk %d:%d failed: %s" % (start, end, last))


_FD_LOCK = threading.Lock()
fd_holder = [None]
tmp = dest + ".tmp"
os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
fd_holder[0] = fd
try:
    with cf.ThreadPoolExecutor(max_workers=conns) as ex:
        futs = [ex.submit(fetch, t) for t in tasks]
        got = 0
        for f in futs:
            got += f.result()
    os.fsync(fd)
finally:
    os.close(fd)
os.replace(tmp, dest)
dt = time.time() - t0
print("DOWNLOADED %s %d bytes %.1fs (%.1f MB/s)" % (dest, total, dt, total / 1e6 / max(0.1, dt)))
