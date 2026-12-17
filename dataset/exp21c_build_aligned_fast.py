"""BUILD ALINHADO v3 (fast) - pipelined tar/WebDataset builder.

Drop-in replacement for `exp21b_build_aligned_full.py`: same output contract
(codes uint8 [N,5461] + labels uint8 [N] + text fp16 [N,512] + tokens fp16
[N,16,512], grouped under `<prefix>/part_XXXXX_*.npy` + per-prefix manifest),
same resumability (manifest `next_tar`), same filter
(scene regex + BAD + aspect + CLIP zero-shot >= thr).

What is different (measured levers, see docs/OPT-ALIGNED-BUILDER-4X.md):
  * overlap: download prefetch -> reader threads (tar + regex) -> decoder
    threads (JPEG decode + 224 preprocess) -> GPU consumer (CLIP fp16 + VQ +
    text), bounded queues so CPU decode runs while the GPU is busy.
  * CLIP/VQ run in **fp16** with a large batch (default 256) instead of the
    production fp32 / 96-image path; optional `--compile` on the CLIP vision
    tower (static batch shapes -> no recompiles).
  * CLIP image preprocessing (BICUBIC resize + normalise) happens in the
    decoder threads, not serially on the GPU thread.
  * `hf_transfer` + parallel download prefetch for the tar fetch.
  * optional cheap image heuristic before CLIP (`--prefilter`).
  * per-stage profiling (`ALIGN_PROF=1` or `--prof`) -> JSON on stdout.

Bench hooks (additive; unset = production path):
  `--tars-list FILE` use local tar paths (one per line) instead of the HF
  listing, `--out-dir DIR` write parts/manifest locally instead of committing,
  `--max-tars N` cap.
"""
import argparse
import io
import json
import mmap
import os
import queue
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import requests
import torch
import torch.nn.functional as F
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp21b_build_aligned_full as B  # noqa: E402

Image.MAX_IMAGE_PIXELS = 12_000_000
SCENE, BAD, POS, NEG = B.SCENE, B.BAD, B.POS, B.NEG
ok_caption = B.ok_caption
SZ, G, D = 512, 64, 64
CLIP_SZ = 224
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = sum(s * s for s in SCALES)
NT = 16
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32).reshape(1, 3, 1, 1)


class Prof:
    def __init__(self):
        self.d = {}
        self.lock = threading.Lock()

    def add(self, k, t):
        with self.lock:
            self.d[k] = self.d.get(k, 0.0) + t

    def bump(self, k, v=1):
        with self.lock:
            self.d[k] = self.d.get(k, 0.0) + v


# --------------------------------------------------------------------------- #
# cheap image heuristic (drop obvious non-photos before CLIP)                   #
# --------------------------------------------------------------------------- #
def cheap_ok(a224):
    """True = keep for CLIP. Drops only obvious documents/screenshots/flat art."""
    s = a224[::8, ::8].reshape(-1, 3).astype(np.int16)
    mx, mn = s.max(1), s.min(1)
    if float(((mx < 22) | (mn > 234)).mean()) > 0.55:      # text / paper
        return False
    q = s >> 4
    if len(np.unique((q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2])) < 12:
        return False                                       # flat graphic
    return True


# --------------------------------------------------------------------------- #
# decode (runs in worker threads)                                               #
# --------------------------------------------------------------------------- #
def decode_one(b, draft_to, need_vq, clip_sz=CLIP_SZ):
    try:
        im = Image.open(io.BytesIO(b))
        if draft_to:
            im.draft("RGB", (draft_to, draft_to))
        im = im.convert("RGB")
        a_clip = np.asarray(im.resize((clip_sz, clip_sz), Image.BICUBIC), dtype=np.uint8)
        a_vq = np.asarray(im.resize((SZ, SZ)), dtype=np.uint8) if need_vq else None
        return a_clip, a_vq
    except Exception:
        return None


def decode512(b):
    try:
        im = Image.open(io.BytesIO(b))
        im.draft("RGB", (SZ * 2, SZ * 2))
        return np.asarray(im.convert("RGB").resize((SZ, SZ)), dtype=np.uint8)
    except Exception:
        return None


IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def scan_tar_fast(path):
    """Index a tar with mmap + raw header walk (no TarInfo objects).

    ~60x faster than `tarfile.getmembers()` on a 15k-member 485 MB tar.
    Returns (file, mmap, [(name, data_offset, size)]). Caller closes both.
    """
    try:
        f = open(path, "rb")
        fs = os.fstat(f.fileno()).st_size
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except Exception:
        try:
            f.close()
        except Exception:
            pass
        return None, None, None
    ents = []
    off = 0
    zero = b"\x00" * 512
    while off + 512 <= fs:
        blk = mm[off:off + 512]
        if blk == zero:
            break
        name = blk[0:100].split(b"\x00", 1)[0]
        if blk[257:262] == b"ustar":
            pre = blk[345:500].split(b"\x00", 1)[0]
            if pre:
                name = pre + b"/" + name
        sf = blk[124:136].split(b"\x00", 1)[0].strip()
        try:
            size = int(sf, 8) if sf else 0
        except ValueError:                       # GNU base-256 size
            size = 0
            if blk[124] & 0x80:
                size = int.from_bytes(blk[124:136], "big") & ((1 << 96) - 1)
        tf = blk[156:157]
        nm = name.decode("utf-8", "ignore")
        if tf not in (b"x", b"g", b"L", b"K") and nm:
            ents.append((nm, off + 512, size))
        nxt = off + 512 + ((size + 511) // 512) * 512
        if nxt <= off:
            break
        off = nxt
    return f, mm, ents


def read_tar_fast(pth, put, tar_mode):
    """Walk the tar and call put(image_bytes, caption) for regex-passing candidates.

    Sequential pairing (image then the next .json/.txt) identical to exp21b.
    """
    nc = 0
    if tar_mode == "fast":
        f, mm, ents = scan_tar_fast(pth)
        if not ents:
            if f is not None:
                f.close()
            return read_tar_fast(pth, put, "stream")
        try:
            pend = None
            for nm, doff, dsz in ents:
                low = nm.lower()
                if low.endswith(IMG_EXT):
                    pend = (doff, dsz)
                elif low.endswith(".json") and pend is not None:
                    cap, w, h = "", 0, 0
                    try:
                        d = json.loads(mm[doff:doff + dsz])
                        cap = (d.get("caption") or d.get("prompt") or d.get("text")
                               or d.get("description") or "")
                        w = int(d.get("width") or 0)
                        h = int(d.get("height") or 0)
                    except Exception:
                        pass
                    if ok_caption(cap, w, h):
                        put(mm[pend[0]:pend[0] + pend[1]], cap)
                        nc += 1
                    pend = None
                elif low.endswith(".txt") and pend is not None:
                    try:
                        cap = mm[doff:doff + dsz].decode("utf-8", "ignore").strip()
                    except Exception:
                        cap = ""
                    if ok_caption(cap, 0, 0):
                        put(mm[pend[0]:pend[0] + pend[1]], cap)
                        nc += 1
                    pend = None
        finally:
            try:
                mm.close()
            except Exception:
                pass
            try:
                f.close()
            except Exception:
                pass
        return nc
    if tar_mode == "seek":
        with tarfile.open(pth) as tar:
            pend = None
            for mem in tar:
                low = mem.name.lower()
                if low.endswith(IMG_EXT):
                    pend = mem
                elif low.endswith(".json") and pend is not None:
                    cap, w, h = "", 0, 0
                    try:
                        d = json.loads(tar.extractfile(mem).read())
                        cap = (d.get("caption") or d.get("prompt") or d.get("text")
                               or d.get("description") or "")
                        w = int(d.get("width") or 0)
                        h = int(d.get("height") or 0)
                    except Exception:
                        pass
                    if ok_caption(cap, w, h):
                        try:
                            put(tar.extractfile(pend).read(), cap)
                            nc += 1
                        except Exception:
                            pass
                    pend = None
                elif low.endswith(".txt") and pend is not None:
                    try:
                        cap = tar.extractfile(mem).read().decode("utf-8", "ignore").strip()
                    except Exception:
                        cap = ""
                    if ok_caption(cap, 0, 0):
                        try:
                            put(tar.extractfile(pend).read(), cap)
                            nc += 1
                        except Exception:
                            pass
                    pend = None
        return nc
    with tarfile.open(pth, "r|") as tar:
        pend = None
        for mem in tar:
            low = mem.name.lower()
            if low.endswith(IMG_EXT):
                try:
                    pend = tar.extractfile(mem).read()
                except Exception:
                    pend = None
            elif low.endswith(".json") and pend is not None:
                cap, w, h = "", 0, 0
                try:
                    d = json.loads(tar.extractfile(mem).read())
                    cap = (d.get("caption") or d.get("prompt") or d.get("text")
                           or d.get("description") or "")
                    w = int(d.get("width") or 0)
                    h = int(d.get("height") or 0)
                except Exception:
                    pass
                if ok_caption(cap, w, h):
                    put(pend, cap)
                    nc += 1
                pend = None
            elif low.endswith(".txt") and pend is not None:
                try:
                    cap = tar.extractfile(mem).read().decode("utf-8", "ignore").strip()
                except Exception:
                    cap = ""
                if ok_caption(cap, 0, 0):
                    put(pend, cap)
                    nc += 1
                pend = None
    return nc


# --------------------------------------------------------------------------- #
# CLIP / VQ wrappers                                                            #
# --------------------------------------------------------------------------- #
class Models:
    def __init__(self, dev, half, batch, compile_vision, clip_id="openai/clip-vit-base-patch32"):
        self.dev, self.half, self.batch = dev, half, batch
        m = CLIPModel.from_pretrained(clip_id).to(dev).eval()
        if half:
            m = m.half()
        self.m = m
        self.p = CLIPProcessor.from_pretrained(clip_id)
        with torch.no_grad():
            t = self.p(text=POS + NEG, return_tensors="pt", padding=True).to(dev)
            self.tf = F.normalize(m.text_projection(m.text_model(**t).pooler_output), dim=-1)
            cp = self.p(text=POS, return_tensors="pt", padding=True).to(dev)
            self.pf = F.normalize(m.text_projection(m.text_model(**cp).pooler_output), dim=-1)
        self.npos = len(POS)
        self.vision = m.vision_model
        self.compiled = False
        if compile_vision and os.name != "nt":
            try:
                self.vision = torch.compile(m.vision_model, mode="default")
                self.compiled = True
                print("clip vision compiled", flush=True)
            except Exception as e:  # pragma: no cover
                print("compile failed:", str(e)[:80], flush=True)
        elif compile_vision:
            print("compile skipped on Windows", flush=True)
        self.mean = torch.tensor(MEAN, device=dev)
        self.std = torch.tensor(STD, device=dev)

    @torch.no_grad()
    def warmup(self):
        dummy = np.full((self.batch, CLIP_SZ, CLIP_SZ, 3), 128, np.uint8)
        try:
            self.score(dummy)
        except Exception as e:
            print("warmup failed (%s) -> eager" % str(e)[:80], flush=True)
            self.vision = self.m.vision_model
            self.compiled = False
            self.score(dummy)

    @torch.no_grad()
    def score(self, arrs, resize=False):
        """arrs: [n,224,224,3] (or [n,512,512,3] when resize) uint8 -> scene prob."""
        n = len(arrs)
        x = torch.from_numpy(np.ascontiguousarray(arrs)).to(self.dev)
        x = x.permute(0, 3, 1, 2).to(torch.float16 if self.half else torch.float32)
        if resize:
            x = F.interpolate(x / 255.0, size=(CLIP_SZ, CLIP_SZ), mode="bicubic",
                              align_corners=False, antialias=True)
            x = x.sub_(self.mean).div_(self.std)
        else:
            x = x.div_(255).sub_(self.mean).div_(self.std)
        pad = (-n) % self.batch if self.compiled else 0   # static shapes only for compile
        if pad:
            x = torch.cat([x, x[-1:].expand(pad, -1, -1, -1)], 0)
        fe = F.normalize(self.m.visual_projection(self.vision(x).pooler_output), dim=-1)
        prob = (100.0 * fe.float() @ self.tf.t().float()).softmax(-1)[:, :self.npos].sum(-1)
        return prob[:n].cpu().numpy()

    @torch.no_grad()
    def text(self, caps):
        tt = self.p(text=caps, return_tensors="pt", padding="max_length",
                    truncation=True, max_length=NT).to(self.dev)
        hs = self.m.text_model(**tt)
        toks = hs.last_hidden_state.float().cpu().numpy().astype(np.float16)
        txt = F.normalize(self.m.text_projection(hs.pooler_output), dim=-1).float().cpu().numpy()
        return txt, toks


def load_vq(dev, tok, repo):
    vq = B.VQ(B.cfg_for(512)).to(dev).eval()
    vq.load_state_dict(torch.load(hf_hub_download(repo, "vq/hiresvq_512.pt", repo_type="dataset",
                                                  token=tok), map_location="cpu",
                                  weights_only=False)["vq"])
    return vq


def _vq_seq(vq, emb, embn, x):
    """encode -> nearest code -> multi-scale requantise (one fusable function)."""
    z = vq.enc(x).permute(0, 2, 3, 1).reshape(-1, D)
    idx = (F.normalize(z, dim=-1) @ F.normalize(vq.codebook.weight, dim=-1).t()).argmax(1)
    return B.to_scales(idx.reshape(x.shape[0], -1), emb, embn)


def vq_chunk(vqfn, vq, emb, embn, vqsrc, vb, dev):
    """Run VQ in chunks of `vb`; pad the tail when compiled (static shapes)."""
    seqs = []
    with torch.no_grad():
        for j0 in range(0, len(vqsrc), vb):
            chunk = vqsrc[j0:j0 + vb]
            m = len(chunk)
            if vqfn is not None and m < vb:
                chunk = chunk + [chunk[-1]] * (vb - m)
            x = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).float().div_(255.0).to(dev)
            if emb.dtype == torch.float16:
                x = x.half()
            if vqfn is not None:
                s = vqfn(vq, emb, embn, x)
            else:
                z = vq.enc(x).permute(0, 2, 3, 1).reshape(-1, D)
                idx = (F.normalize(z, dim=-1)
                       @ F.normalize(vq.codebook.weight, dim=-1).t()).argmax(1)
                s = B.to_scales(idx.reshape(x.shape[0], -1), emb, embn)
            seqs.append(s[:m])
    return torch.cat(seqs, 0).cpu().numpy().astype(np.uint8)


# --------------------------------------------------------------------------- #
# the pipelined run                                                             #
# --------------------------------------------------------------------------- #
def run(a):
    tok = os.environ["HF_TOKEN"]
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    half = (not a.no_fp16) and dev == "cuda"
    LOCAL = bool(a.tars_list)
    prof = Prof()
    t_start = time.perf_counter()

    api = HfApi(token=tok)
    MAN = a.prefix + "/manifest.json"
    if not a.out_dir:
        api.create_repo(B.TEXT, repo_type="dataset", exist_ok=True)
    man = {"done": [], "next_tar": 0, "n": 0}
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        mp = os.path.join(a.out_dir, "manifest.json")
        if os.path.exists(mp):
            man = json.load(open(mp))
    else:
        try:
            man = json.load(open(hf_hub_download(B.TEXT, MAN, repo_type="dataset", token=tok)))
        except Exception:
            pass

    if LOCAL:
        tars = [ln.strip() for ln in open(a.tars_list) if ln.strip()]
    else:
        tars = sorted(x["path"] for x in requests.get(
            "https://huggingface.co/api/datasets/%s/tree/main/%s" % (a.src, a.subdir),
            headers={"Authorization": "Bearer " + tok}, timeout=60).json()
            if x["path"].endswith(".tar"))
    if a.max_tars:
        tars = tars[:a.max_tars]
    start = max(man["next_tar"], a.start)
    end = a.end if a.end > 0 else len(tars)
    print("device=%s half=%s local=%s next_tar=%d n=%d tars=%d"
          % (dev, half, LOCAL, man["next_tar"], man["n"], len(tars)), flush=True)

    models = Models(dev, half, a.batch, a.compile)
    models.warmup()
    vq = load_vq(dev, tok, B.PURE)
    if a.vq_fp16 and half:
        vq = vq.half()
    emb = vq.codebook.weight.detach()
    embn = F.normalize(emb, dim=-1)
    vqfn = None
    if a.vq_compile and dev == "cuda" and os.name != "nt":
        try:
            vqfn = torch.compile(_vq_seq, mode="default")
            dummy = [np.full((SZ, SZ, 3), 128, np.uint8)] * a.vq_batch
            vq_chunk(vqfn, vq, emb, embn, dummy, a.vq_batch, dev)
            print("vq compiled", flush=True)
        except Exception as e:
            print("vq compile failed -> eager:", str(e)[:100], flush=True)
            vqfn = None
    prof.d.clear()          # don't count model load / warm-up in the stage profile

    n_dec = max(1, a.workers)
    clip_in = SZ if a.gpu_clip_prep else CLIP_SZ
    need_vq = (not a.cheap_clip) and (not a.gpu_clip_prep)
    cand_q = queue.Queue(maxsize=a.qsize)
    dec_q = queue.Queue(maxsize=a.qsize)
    stop = threading.Event()

    def _dl(path):
        t = time.perf_counter()
        try:
            p = hf_hub_download(a.src, path, repo_type="dataset", token=tok)
        except Exception as e:
            print("dl err", str(e)[:80], flush=True)
            p = None
        prof.add("download", time.perf_counter() - t)
        return p

    dl = ThreadPoolExecutor(a.prefetch) if not LOCAL else None
    dl_fut, dl_state = {}, {"next": start, "out": 0}
    dl_lock = threading.RLock()

    def pump():
        with dl_lock:
            while dl_state["next"] < end and dl_state["out"] < a.prefetch:
                dl_fut[dl_state["next"]] = dl.submit(_dl, tars[dl_state["next"]])
                dl_state["next"] += 1
                dl_state["out"] += 1

    if not LOCAL:
        pump()

    # ---- reader threads -----------------------------------------------------
    r_state = {"next": start}
    r_lock = threading.Lock()

    def reader():
        while not stop.is_set():
            with r_lock:
                if r_state["next"] >= end:
                    return
                ti = r_state["next"]
                r_state["next"] += 1
            if LOCAL:
                pth = tars[ti]
            else:
                pth = dl_fut[ti].result()
                with dl_lock:
                    dl_state["out"] -= 1
                    pump()
            if pth is None:
                cand_q.put((ti, None, 0))
                continue
            t = time.perf_counter()
            nc = 0
            try:
                nc = read_tar_fast(pth, lambda b, c: cand_q.put((ti, b, c)), a.tar_mode)
            except Exception as e:
                print("tarerr", str(e)[:60], flush=True)
            prof.add("read", time.perf_counter() - t)
            prof.bump("tars")
            cand_q.put((ti, None, nc))
            if not LOCAL and not a.keep_tars:
                try:
                    os.remove(pth)
                except Exception:
                    pass

    def decoder():
        while True:
            item = cand_q.get()
            if item is None:
                dec_q.put(None)
                return
            ti, b, cap = item
            if b is None:
                dec_q.put(("end", ti, cap))
                continue
            t = time.perf_counter()
            r = decode_one(b, a.draft_to, need_vq, clip_in)
            prof.add("decode", time.perf_counter() - t)
            if r is None:
                dec_q.put(("drop", ti, None))
            else:
                dec_q.put(("img", ti, (r[0], r[1], b, cap)))

    # ---- consumer state -----------------------------------------------------
    end_cnt, n_done, end_seen, completed = {}, {}, set(), set()
    per_tar = {}
    st = {"next_ti": start, "parts": list(man["done"]), "n": man["n"],
          "buf": {"codes": [], "labels": [], "text": [], "tokens": []}, "buf_tars": 0,
          "committed": 0}

    def write_commit():
        b = st["buf"]
        if not b["codes"]:
            return
        codes = np.concatenate(b["codes"], 0)
        labs = np.concatenate(b["labels"], 0)
        txts = np.concatenate(b["text"], 0)
        toks = np.concatenate(b["tokens"], 0)
        part = a.prefix + "/part_%05d" % len(st["parts"])
        t = time.perf_counter()
        man["done"] = list(st["parts"]) + [part]
        man["n"] = st["n"]
        man["next_tar"] = st["next_ti"]
        if a.out_dir:
            tag = part.replace("/", "_")
            for suf, arr in (("codes", codes), ("labels", labs), ("text", txts), ("tokens", toks)):
                np.save(os.path.join(a.out_dir, tag + "_" + suf + ".npy"), arr)
            json.dump(man, open(os.path.join(a.out_dir, "manifest.json"), "w"))
        else:
            T = os.environ.get("ALIGN_TMP", "/tmp")
            os.makedirs(T, exist_ok=True)
            ac, al, at, ak, am = (os.path.join(T, x) for x in
                                  ("ac.npy", "al.npy", "at.npy", "ak.npy", "aman.json"))
            np.save(ac, codes)
            np.save(al, labs)
            np.save(at, txts)
            np.save(ak, toks)
            open(am, "w").write(json.dumps(man))
            for attempt in range(40):
                try:
                    api.create_commit(repo_id=B.TEXT, repo_type="dataset", operations=[
                        CommitOperationAdd(part + "_codes.npy", ac),
                        CommitOperationAdd(part + "_labels.npy", al),
                        CommitOperationAdd(part + "_text.npy", at),
                        CommitOperationAdd(part + "_tokens.npy", ak),
                        CommitOperationAdd(MAN, am)],
                        commit_message="aligned -> %d" % st["n"])
                    break
                except Exception as e:
                    print("retry", str(e)[:80], flush=True)
                    time.sleep(min(120, 10 * (attempt + 1)))
        st["parts"].append(part)
        prof.add("write", time.perf_counter() - t)
        print("COMMIT", part, st["n"], flush=True)
        st["buf"] = {"codes": [], "labels": [], "text": [], "tokens": []}
        st["buf_tars"] = 0
        st["committed"] += 1

    def flush():
        while st["next_ti"] in completed:
            ti = st["next_ti"]
            arrs = per_tar.pop(ti, None)
            if arrs and arrs[0] is not None:
                for k, arr in zip(("codes", "labels", "text", "tokens"), arrs):
                    st["buf"][k].append(arr)
                st["buf_tars"] += 1
            completed.discard(ti)
            st["next_ti"] = ti + 1
        if st["buf_tars"] >= a.commit_every:
            write_commit()

    def check(ti):
        if ti in end_seen and n_done.get(ti, 0) >= end_cnt.get(ti, 0):
            completed.add(ti)
            flush()

    # ---- start producers ----------------------------------------------------
    t_pipe = time.perf_counter()
    prof.d["load_s"] = t_pipe - t_start
    readers = [threading.Thread(target=reader, daemon=True) for _ in range(a.readers)]
    for th in readers:
        th.start()
    decs = [threading.Thread(target=decoder, daemon=True) for _ in range(n_dec)]
    for d in decs:
        d.start()

    def joiner():
        for th in readers:
            th.join()
        for _ in range(n_dec):
            cand_q.put(None)

    threading.Thread(target=joiner, daemon=True).start()

    def process_batch(batch):
        arrs = [b[1] for b in batch]
        if a.prefilter:
            t = time.perf_counter()
            keep_h = np.array([cheap_ok(x) for x in arrs], bool)
            prof.add("prefilter", time.perf_counter() - t)
        else:
            keep_h = np.ones(len(arrs), bool)
        if not keep_h.any():
            return
        sel = np.where(keep_h)[0]
        t = time.perf_counter()
        prob = models.score([arrs[i] for i in sel], resize=a.gpu_clip_prep)
        prof.add("clip", time.perf_counter() - t)
        keep = prob >= a.thr
        kept = [int(sel[j]) for j in range(len(sel)) if keep[j]]
        if not kept:
            return
        if a.gpu_clip_prep:
            vq_src = [batch[i][1] for i in kept]            # 512, shared with CLIP
        elif batch[0][2] is not None:
            vq_src = [batch[i][2] for i in kept]             # 512 precomputed
        else:
            vq_src = [decode512(batch[i][3]) for i in kept]  # cheap mode: re-decode
        t = time.perf_counter()
        seq = vq_chunk(vqfn, vq, emb, embn, vq_src, a.vq_batch, dev)
        prof.add("vq", time.perf_counter() - t)
        caps = [batch[i][4] for i in kept]
        t = time.perf_counter()
        txt, toks = models.text(caps)
        prof.add("text", time.perf_counter() - t)
        t = time.perf_counter()
        lab = (torch.from_numpy(txt).to(dev) @ models.pf.t().float()).argmax(1).cpu().numpy().astype(np.uint8)
        prof.add("label", time.perf_counter() - t)
        order = {}
        for j, i in enumerate(kept):
            order.setdefault(batch[i][0], []).append(j)
        for ti, js in order.items():
            slot = per_tar.setdefault(ti, [None, None, None, None])
            chunks = ((seq, 0), (lab, 1), (txt.astype(np.float16), 2), (toks, 3))
            for arr, k in chunks:
                piece = arr[js]
                slot[k] = piece if slot[k] is None else np.concatenate([slot[k], piece], 0)
            st["n"] += len(js)
            prof.bump("kept", len(js))
        if st["n"] >= a.target:
            stop.set()

    batch = []
    n_dec_done = 0

    def finish_batch(batch, n_done, check):
        from collections import Counter
        process_batch(batch)
        cnt = Counter(b[0] for b in batch)
        for bti, c in cnt.items():
            n_done[bti] = n_done.get(bti, 0) + c
        for bti in cnt:
            check(bti)

    while n_dec_done < n_dec:
        try:
            item = dec_q.get(timeout=0.2)
        except queue.Empty:
            if all(not th.is_alive() for th in decs) and dec_q.empty():
                break
            continue
        if item is None:
            n_dec_done += 1
            continue
        kind, ti, payload = item
        if kind == "end":
            end_cnt[ti] = payload
            end_seen.add(ti)
            check(ti)
            continue
        if kind == "drop":
            n_done[ti] = n_done.get(ti, 0) + 1
            check(ti)
            continue
        batch.append((ti, payload[0], payload[1], payload[2], payload[3]))
        if len(batch) >= a.batch:
            finish_batch(batch, n_done, check)
            batch = []
    if batch:
        finish_batch(batch, n_done, check)

    # wind down
    stop.set()
    for _ in range(n_dec):
        try:
            cand_q.put(None, timeout=1.0)
        except queue.Full:
            pass
    for th in decs:
        th.join(timeout=10)
    for th in readers:
        th.join(timeout=10)
    for ti in list(end_seen):
        if ti not in completed and n_done.get(ti, 0) >= end_cnt.get(ti, 0):
            completed.add(ti)
    flush()
    write_commit()
    man["n"] = st["n"]
    man["next_tar"] = st["next_ti"]
    if a.out_dir:
        json.dump(man, open(os.path.join(a.out_dir, "manifest.json"), "w"))
    prof.add("wall", time.perf_counter() - t_pipe)
    prof.d["kept"] = st["n"]
    prof.d["tars_done"] = st["next_ti"] - start
    return man, prof.d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=170000)
    ap.add_argument("--src", default=B.SRC)
    ap.add_argument("--subdir", default="")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--prefix", default="aligned2m/p0")
    ap.add_argument("--thr", type=float, default=B.THR)
    # levers
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--vq-batch", type=int, default=128)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--prefilter", action="store_true")
    ap.add_argument("--vq-fp16", action="store_true")
    ap.add_argument("--vq-compile", action="store_true",
                    help="torch.compile the VQ encode+argmax+requantise")
    ap.add_argument("--cheap-clip", action="store_true",
                    help="CLIP on a 224 draft decode; re-decode kept at 512")
    ap.add_argument("--gpu-clip-prep", action="store_true",
                    help="decode once at 512; resize/normalise for CLIP on the GPU")
    ap.add_argument("--draft-to", type=int, default=1024)
    ap.add_argument("--tar-mode", choices=["fast", "stream", "seek"], default="fast")
    ap.add_argument("--readers", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=6)
    ap.add_argument("--commit-every", type=int, default=8)
    ap.add_argument("--qsize", type=int, default=512)
    # bench hooks
    ap.add_argument("--tars-list", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--max-tars", type=int, default=0)
    ap.add_argument("--keep-tars", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--preset", choices=["none", "fast", "max"], default="none",
                    help="fast = best measured config (fast tar, fp16, VQ fp16, "
                         "GPU CLIP prep, CPU-tuned workers); max = fast + VQ compile")
    a = ap.parse_args(argv)

    if a.preset != "none":
        nc = os.cpu_count() or 4
        a.tar_mode = "fast"
        a.batch = 256
        a.vq_batch = 128
        a.vq_fp16 = True
        a.gpu_clip_prep = True
        a.draft_to = 512
        a.workers = 4 if nc <= 4 else min(16, nc)
        a.readers = 2 if nc <= 4 else 3
        a.prefetch = 6
        if a.preset == "max":
            a.vq_compile = True

    if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0") == "1":
        try:
            import hf_transfer  # noqa
        except Exception:
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    man, d = run(a)
    if a.prof or os.environ.get("ALIGN_PROF") == "1":
        print("ALIGN_PROF_JSON " + json.dumps(d), flush=True)
    print("ALIGNED_FAST_DONE", man["n"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
