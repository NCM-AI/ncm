"""Cache/synthetic data loader with block-sequential shuffled reads and live-meta support."""
import json
import os
import threading
import time

import numpy as np
import torch


def read_meta(cache_dir, tag):
    for fn in ("meta_%s.json" % tag, "meta_%s.live.json" % tag):
        p = os.path.join(cache_dir, fn)
        if os.path.exists(p):
            try:
                return json.load(open(p, encoding="utf-8")), p
            except Exception:
                pass
    return None, None


def load_cache(cache_dir, tag, short_frac=0.0, limit=0):
    cpath = os.path.join(cache_dir, "codes_%s.npy" % tag)
    tpath = os.path.join(cache_dir, "toks_%s.npy" % tag)
    spath = os.path.join(cache_dir, "toks_s_%s.npy" % tag)
    if not (os.path.exists(cpath) and os.path.exists(tpath)):
        raise RuntimeError("cache not found in %s tag=%s (build with cache_grow.py)" % (cache_dir, tag))
    codes = np.load(cpath, mmap_mode="r")
    toks = np.load(tpath, mmap_mode="r")
    toks_s = None
    if short_frac > 0:
        if not os.path.exists(spath):
            raise RuntimeError("short_frac>0 but missing %s" % spath)
        toks_s = np.load(spath, mmap_mode="r")
    if limit and limit > 0:
        codes = codes[:limit]
        toks = toks[:limit]
        if toks_s is not None:
            toks_s = toks_s[:limit]
    meta, meta_path = read_meta(cache_dir, tag)
    return dict(codes=codes, toks=toks, toks_s=toks_s, meta=meta, meta_path=meta_path)


class BatchGen:
    """Sequential blocks of --data-blocks rows, rows shuffled in RAM; rank-strided blocks."""

    def __init__(self, data, bs, short_frac=0.0, text_drop=0.0, data_blocks=2048,
                 seed=0, rank=0, nranks=1, timeout=1200.0, log=print):
        self.codes = data["codes"]
        self.toks = data["toks"]
        self.toks_s = data["toks_s"]
        self.meta = data.get("meta")
        self.meta_path = data.get("meta_path")
        self.bs = int(bs)
        self.short_frac = float(short_frac)
        self.text_drop = float(text_drop)
        self.sz = int(data_blocks) if data_blocks and data_blocks > 0 else 2048
        self.rank = int(rank)
        self.nranks = int(nranks)
        self.g = torch.Generator().manual_seed(int(seed) + 1 + 101 * self.rank)
        self.rng = np.random.default_rng(int(seed) + 7 * self.rank)
        self.cap = len(self.codes)
        self.timeout = float(timeout)
        self.log = log
        self.live = bool(self.meta and self.meta.get("status") == "live")
        self.rows = self._rows_now()[0]
        self.buf = None
        self.ptr = 0
        self.perm = None
        self.pi = 0
        self._refresh()

    def _rows_now(self):
        live_status = None
        if self.meta:
            st = self.meta.get("status")
            if st == "error":
                raise RuntimeError("cache live meta error: %s" % self.meta.get("error"))
            live_status = st
            if st == "done":
                rows = int(self.meta.get("final_rows") or self.meta.get("rows") or self.cap)
                return min(self.cap, rows), min(self.cap, rows)
            if st == "live":
                target = int(self.meta.get("target_rows") or self.meta.get("rows") or self.cap)
                rows = min(self.cap, target)
                ready = min(rows, int(self.meta.get("ready_rows", 0)))
                return rows, ready
            rows = int(self.meta.get("final_rows") or self.meta.get("rows") or self.cap)
            return min(self.cap, rows), min(self.cap, rows)
        return self.cap, self.cap

    def _refresh(self):
        if self.live and self.meta_path and os.path.exists(self.meta_path):
            try:
                self.meta = json.load(open(self.meta_path, encoding="utf-8"))
            except Exception:
                pass
            if self.meta.get("status") == "error":
                raise RuntimeError("cache live meta error: %s" % self.meta.get("error"))
            if self.meta.get("status") == "done":
                self.live = False
        self.rows, self.ready = self._rows_now()

    def _wait_ready(self, need):
        t0 = time.time()
        last = 0.0
        while self.ready < need:
            if time.time() - last > 10:
                self.log("CACHE_WAIT ready %d/%d need %d" % (self.ready, self.rows, need))
                last = time.time()
            if time.time() - t0 > self.timeout:
                raise RuntimeError("timeout waiting cache ready %d/%d" % (self.ready, self.rows))
            time.sleep(0.5)
            self._refresh()

    def _load_block(self):
        self._refresh()
        sz = self.sz
        if self.live:
            need = min(self.rows, sz)
            self._wait_ready(need)
            nfull = max(1, self.ready // sz)
            if self.nranks > 1:
                cnt = max(1, (nfull - self.rank + self.nranks - 1) // self.nranks)
                k = int(self.rng.integers(0, cnt))
                bi = k * self.nranks + self.rank
                if bi >= nfull:
                    bi = self.rank % nfull
            else:
                bi = int(self.rng.integers(0, nfull))
            s = bi * sz
            e = min(self.ready, s + sz)
        else:
            n = self.rows
            nb = (n + sz - 1) // sz
            if self.perm is None:
                if self.nranks > 1:
                    blocks = np.arange(self.rank, nb, self.nranks, dtype=np.int64)
                    if len(blocks) == 0:
                        raise RuntimeError("no blocks for rank %d (nb=%d nranks=%d)" % (self.rank, nb, self.nranks))
                    order = torch.randperm(len(blocks), generator=self.g).numpy()
                    self.perm = blocks[order]
                else:
                    self.perm = torch.randperm(nb, generator=self.g).numpy()
                self.pi = 0
            bi = int(self.perm[self.pi % len(self.perm)])
            self.pi += 1
            s = bi * sz
            e = min(n, s + sz)
        Cb = np.array(self.codes[s:e], dtype=np.uint8)
        Tb = np.array(self.toks[s:e], dtype=np.float16)
        Sb = None
        if self.toks_s is not None and self.short_frac > 0:
            Sb = np.array(self.toks_s[s:e], dtype=np.float16)
        order = torch.randperm(e - s, generator=self.g).numpy()
        self.buf = (Cb[order], Tb[order], Sb[order] if Sb is not None else None)
        self.ptr = 0

    def next_batch(self):
        if self.buf is None or self.ptr + self.bs > len(self.buf[0]):
            self._load_block()
        p = self.ptr
        q = p + self.bs
        cc = self.buf[0][p:q]
        tt = self.buf[1][p:q]
        copied = False
        if self.buf[2] is not None and self.short_frac > 0:
            ms = torch.rand(self.bs, generator=self.g).numpy() < self.short_frac
            if ms.any():
                tt = np.array(tt, dtype=np.float16, copy=True)
                copied = True
                tt[ms] = self.buf[2][p:q][ms]
        if self.text_drop > 0:
            md = torch.rand(self.bs, generator=self.g).numpy() < self.text_drop
            if md.any():
                if not copied:
                    tt = np.array(tt, dtype=np.float16, copy=True)
                tt[md] = 0
        self.ptr = q
        return cc, tt


class SyntheticGen:
    def __init__(self, bs, seed=0):
        self.bs = int(bs)
        self.g = torch.Generator().manual_seed(int(seed))

    def next_batch(self):
        cc = torch.randint(0, 256, (self.bs, 5461), generator=self.g, dtype=torch.uint8).numpy()
        tt = (torch.randn(self.bs, 16, 512, generator=self.g) * 0.1).to(torch.float16).numpy()
        return cc, tt


class Prefetcher:
    def __init__(self, gen, depth=3):
        import queue
        self.q = queue.Queue(maxsize=depth)

        def prod():
            try:
                while True:
                    self.q.put(gen.next_batch())
            except Exception as e:
                self.q.put(e)

        self.th = threading.Thread(target=prod, daemon=True)
        self.th.start()

    def next_batch(self):
        it = self.q.get()
        if isinstance(it, Exception):
            raise it
        return it
