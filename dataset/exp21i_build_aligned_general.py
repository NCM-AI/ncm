"""BUILD ALINHADO MULTI-FONTE (2M) — codes + 7-class label + pooled caption + 16 CLIP tokens
in the SAME pass (alignment by construction; never split code/text passes).

Sources (PERMISSIVE only, DATASETS-GRANDES §6):
  tar: pixparse/cc12m-wds (CC-BY), pixparse/cc3m-wds (CC-BY), Spawning/pd12m-full (CDLA),
       jackyhate/text-to-image-2M (MIT), ma-xu/fine-t2i (apache), jyrrj/ncm-image-mix (ours)
  parquet: LucasFang/FLUX-Reason-6M (apache), Photoroom/midjourney-v6-recap (MIT)
Excluded: wit/CC-BY-SA, NC, gated, copyright-uncertain.

Filter (mandatory): scene regex + BAD-word exclusion + 5+ words + aspect (w>=h) +
CLIP zero-shot >= --thr (0.60).  --probe also counts yield at 0.50/0.55/0.65/0.70.

Sharding is STABLE: rank = crc32("repo::path") % nranks, so adding sources/jobs never
reassigns old work.  A global done-set (union of all ranks' state files) prevents
duplicates.  Each rank writes resumable parts:
  aligned2m/part_<rank><seq:04d>_{codes,labels,text,tokens}.npy
  aligned2m/state_r<rank>.json / manifest_r<rank>.json (+ rank0 merges manifest.json)
Commits are batched (>= BATCH_TARS jobs or >= BATCH_IMG images, >= MIN_COMMIT_SEC apart)
to avoid the 134-retry rate-limit lesson.  Files are removed after processing.

  HF_TOKEN=... python -u exp/exp21c_build_aligned_multi.py --rank 0 --nranks 4 --target 2000000
  HF_TOKEN=... python -u exp/exp21c_build_aligned_multi.py --probe 3 --cap-cands 2500
"""
import argparse
import fnmatch
import io
import json
import os
import re
import sys
import tarfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np  # noqa: E402
import requests  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import CLIPModel, CLIPProcessor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
from infer_opt import VQ, cfg_for  # noqa: E402

TOK = os.environ.get("HF_TOKEN", "")
DEV = os.environ.get("ALIGN_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
TEXT = os.environ.get("ALIGNED_REPO", "jyrrj/ncm-codes-land-text")
OUT = os.environ.get("ALIGNED_PREFIX", "aligned2m")
PURE = "jyrrj/ncm-codes-land-pure"
SZ, G = 512, 64
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = sum(s * s for s in SCALES)
NT = 16
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
CHUNK = int(os.environ.get("BUILD_CHUNK", "256"))
OLD_N = 125_708

# Priority order = expected kept/MB.  pd12m (11.6 GB/tar, ~2.4 MB/img) is 20-100x less
# bandwidth-efficient than the rest, so it goes last and is only reached if quota allows.
SOURCES = [
    {"kind": "tar", "repo": "pixparse/cc3m-wds", "glob": "cc3m-train-*.tar",
     "license": "CC-BY-4.0", "skip": 0},
    {"kind": "pq", "repo": "LucasFang/FLUX-Reason-6M",
     "globs": ["Aesthetics-Part01/*.parquet", "Aesthetics-Part02/*.parquet",
               "Imaginative/*.parquet"],
     "img": "image", "cap": "caption_composition", "license": "apache-2.0", "skip": 0},
    {"kind": "tar", "repo": "pixparse/cc12m-wds", "glob": "*.tar",
     "license": "CC-BY-4.0", "skip": 996},
    {"kind": "tar", "repo": "ma-xu/fine-t2i", "glob": "*/train-*.tar",
     "license": "apache-2.0", "skip": 0},
    {"kind": "pq", "repo": "Photoroom/midjourney-v6-recap", "glob": "train_*.parquet",
     "img": "image", "cap": "prompt", "license": "MIT", "skip": 0},
    {"kind": "tar", "repo": "jackyhate/text-to-image-2M", "glob": "data_512_2M/*.tar",
     "license": "MIT", "skip": 0},
    {"kind": "tar", "repo": "jyrrj/ncm-image-mix-1024", "glob": "data/*.tar",
     "license": "ours", "skip": 0},
    {"kind": "tar", "repo": "Spawning/pd12m-full", "glob": "[0-9]*.tar",
     "license": "CDLA-Permissive-2.0", "skip": 0},
]

SCENE = re.compile(
    r"\b(landscapes?|mountains?|mountain range|valley|valleys|lakes?|rivers?|waterfalls?|"
    r"beach(es)?|coast(line)?|oceans?|seas?|seaside|forests?|woodland|woods|deserts?|"
    r"canyons?|cliffs?|islands?|glaciers?|countryside|meadows?|prairies?|tundra|fjords?|"
    r"lagoons?|volcanos?|volcanoes?|scenery|panorama|national park|hills?|hilltop|"
    r"grassland|wilderness|archipelago|peninsula|estuary|marsh|swamp|savanna|jungle)\b", re.I)
BAD = re.compile(
    r"\b(people|person|man|woman|men|women|child|children|kid|kids|baby|girl|boy|"
    r"portrait|selfie|wedding|bride|groom|couple|face|cat|cats|dog|dogs|puppy|kitten|"
    r"animal|horse|bird|fish|food|recipe|meal|dish|interior|bedroom|kitchen|bathroom|"
    r"room|furniture|sofa|bed|car|cars|truck|vehicle|motorcycle|airplane|boat|boats|"
    r"ship|ships|building|buildings|house|houses|city|crowd|text|logo|sign|screenshot|"
    r"cartoon|illustration|painting|drawing|poster|product)\b", re.I)
POS = ["a photo of a natural landscape", "a photo of a mountain", "a photo of a beach",
       "a photo of a forest", "a photo of a lake or river", "a photo of a desert or canyon",
       "a photo of a green field or meadow"]
NEG = ["a photo of a person", "a photo of an animal", "an indoor photo of a room",
       "a drawing or illustration", "a product photo", "a photo of a city street",
       "a photo of food"]
CLASS7 = ["landscape", "mountain", "beach", "forest", "lake", "desert", "field"]


def ok_caption(cap, w=0, h=0):
    # GENERAL: ANY subject with a decent caption + >=512px both sides (no scene/bad filter)
    if not cap or len(cap.split()) < 3:
        return False
    if w and h and (w < 512 or h < 512):
        return False
    return True


def dec_one(b):
    try:
        im = Image.open(io.BytesIO(b))
        im.draft("RGB", (SZ, SZ))          # DCT downscale for JPEG (big win on 1-2 MP)
        im = im.convert("RGB").resize((SZ, SZ))
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def to_scales(idx, emb, embn):
    n = idx.shape[0]
    e = emb[idx.long()].reshape(n, G, G, -1).permute(0, 3, 1, 2)
    out = []
    for s in SCALES:
        if s == G:
            out.append(idx.reshape(n, -1))
            continue
        p = F.adaptive_avg_pool2d(e, s)
        q = F.normalize(p, dim=1).permute(0, 2, 3, 1).reshape(-1, p.shape[1])
        out.append((q @ embn.t()).argmax(1).reshape(n, -1))
    return torch.cat(out, 1)[:, :LSUM]


# ---------------------------------------------------------------- files / jobs
def _list_files(api, repo):
    try:
        return sorted(api.list_repo_files(repo, repo_type="dataset"))
    except Exception:
        out, url = [], "https://huggingface.co/api/datasets/%s/tree/main?recursive=true" % repo
        while url:
            r = requests.get(url, headers={"Authorization": "Bearer " + TOK}, timeout=120)
            for x in r.json():
                if x.get("type") == "file":
                    out.append(x["path"])
            url = r.links.get("next", {}).get("url")
        return sorted(out)


def match(s, f):
    if s.get("glob") and fnmatch.fnmatch(f, s["glob"]):
        return True
    return any(fnmatch.fnmatch(f, g) for g in s.get("globs", []))


def build_jobs(api):
    jobs, meta = [], {}
    for si, s in enumerate(SOURCES):
        fs = [f for f in _list_files(api, s["repo"]) if match(s, f)]
        fs = fs[s.get("skip", 0):]
        meta[si] = s
        jobs += [(si, f) for f in fs]
        print("source[%d] %-32s kind=%s files=%d (skip %d)"
              % (si, s["repo"], s["kind"], len(fs), s.get("skip", 0)), flush=True)
    return jobs, meta


def job_key(s, f):
    return "%s::%s" % (s["repo"], f)


def load_global_done(nranks):
    done = set()
    for r in range(nranks):
        try:
            s = json.load(open(hf_hub_download(TEXT, "%s/state_r%d.json" % (OUT, r),
                                               repo_type="dataset", token=TOK)))
            done |= set(s.get("done", []))
        except Exception:
            pass
    return done


# ---------------------------------------------------------------- readers
def iter_cands_tar(path, cap=None):
    n, pend = 0, None
    with tarfile.open(path, "r|") as tar:
        for mem in tar:
            low = mem.name.lower()
            if low.endswith(IMG_EXT):
                try:
                    pend = tar.extractfile(mem).read()
                except Exception:
                    pend = None
            elif pend is not None and low.endswith((".json", ".txt")):
                cap_txt, w, h = "", 0, 0
                try:
                    data = tar.extractfile(mem).read()
                    if low.endswith(".json"):
                        d = json.loads(data)
                        cap_txt = d.get("caption") or d.get("prompt") or d.get("text") or ""
                        w, h = int(d.get("width") or 0), int(d.get("height") or 0)
                    else:
                        cap_txt = data.decode("utf-8", "ignore").strip()
                except Exception:
                    pass
                if pend is not None:
                    if not (w and h):
                        try:
                            w, h = Image.open(io.BytesIO(pend)).size
                        except Exception:
                            w = h = 0
                    if ok_caption(cap_txt, w, h):
                        yield pend, cap_txt.strip()
                        n += 1
                        if cap and n >= cap:
                            return
                pend = None


def iter_cands_pq(path, src, cap=None):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = [src["img"], src["cap"]]
    n = 0
    for batch in pf.iter_batches(batch_size=256, columns=cols):
        ic, cc = batch.column(0), batch.column(1)
        for i in range(batch.num_rows):
            try:
                iv = ic[i].as_py()
                b = iv.get("bytes") if isinstance(iv, dict) else iv
                c = cc[i].as_py()
            except Exception:
                continue
            if not b or not isinstance(b, (bytes, bytearray)):
                continue
            c = (c or "").strip() if isinstance(c, str) else ""
            try:
                w, h = Image.open(io.BytesIO(b)).size
            except Exception:
                continue
            if ok_caption(c, w, h):
                yield bytes(b), c
                n += 1
                if cap and n >= cap:
                    return


def iter_job(path, src, cap=None):
    if src["kind"] == "tar":
        return iter_cands_tar(path, cap)
    return iter_cands_pq(path, src, cap)


# ---------------------------------------------------------------- models / clip
def load_models():
    vq = VQ(cfg_for(SZ)).to(DEV).eval()
    vq.load_state_dict(torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt",
                                                  repo_type="dataset", token=TOK),
                                  map_location="cpu", weights_only=False)["vq"])
    emb = vq.codebook.weight.detach()
    embn = F.normalize(emb, dim=-1)
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        t = p(text=POS + NEG, return_tensors="pt", padding=True).to(DEV)
        tf = F.normalize(m.text_projection(m.text_model(**t).pooler_output), dim=-1)
        cp = p(text=POS, return_tensors="pt", padding=True).to(DEV)
        pf = F.normalize(m.text_projection(m.text_model(**cp).pooler_output), dim=-1)
    global VQ2, M2
    VQ2 = M2 = None
    if torch.cuda.device_count() >= 2:
        import copy
        VQ2 = copy.deepcopy(vq).to("cuda:1").eval()
        M2 = copy.deepcopy(m).to("cuda:1").eval()
        print("2-GPU: VQ2+M2 em cuda:1", flush=True)
    return vq, emb, embn, m, p, tf, pf


def score_chunk(arrs, caps, m, p, tf=None):
    # GENERAL: CLIP image<->caption cosine (quality/alignment), not landscape zero-shot
    probs = np.zeros(len(arrs), dtype=np.float32)
    for i0 in range(0, len(arrs), 96):
        sub = arrs[i0:i0 + 96]
        subc = caps[i0:i0 + 96]
        with torch.no_grad():
            if M2 is not None and len(sub) > 1:
                h = len(sub) // 2
                fes = []
                for mm, ss, dv in ((m, sub[:h], DEV), (M2, sub[h:], "cuda:1")):
                    if not ss:
                        continue
                    inp2 = p(images=[Image.fromarray(a) for a in ss], return_tensors="pt").to(dv)
                    fes.append(F.normalize(mm.visual_projection(mm.vision_model(**inp2).pooler_output), dim=-1))
                fe = torch.cat(fes, 0).to(DEV)
            else:
                inp = p(images=[Image.fromarray(a) for a in sub], return_tensors="pt").to(DEV)
                fe = F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output), dim=-1)
            te = p(text=subc, return_tensors="pt", padding=True, truncation=True,
                   max_length=77).to(DEV)
            tfe = F.normalize(m.text_projection(m.text_model(**te).pooler_output), dim=-1)
            pr = (fe * tfe).sum(-1)
        probs[i0:i0 + len(sub)] = pr.float().cpu().numpy()
    return probs


# ---------------------------------------------------------------- manifest
def merge_manifest(api, state, nranks):
    ranks = []
    for r in range(nranks):
        try:
            p = hf_hub_download(TEXT, "%s/manifest_r%d.json" % (OUT, r),
                                repo_type="dataset", token=TOK)
            ranks.append(json.load(open(p)))
        except Exception:
            pass
    per, parts, per_src_tars = {}, [], {}
    tot = 0
    for x in ranks:
        tot += x.get("n", 0)
        parts += x.get("parts", [])
        for k, v in x.get("per_source", {}).items():
            d = per.setdefault(k, {"cands": 0, "kept": 0, "tars": 0})
            for kk in d:
                d[kk] += v.get(kk, 0)
        for k in x.get("done", []):
            repo = k.split("::")[0]
            d = per_src_tars.setdefault(repo, {"n": 0, "first": None, "last": None})
            f = k.split("::", 1)[1]
            d["n"] += 1
            if d["first"] is None or f < d["first"]:
                d["first"] = f
            if d["last"] is None or f > d["last"]:
                d["last"] = f
    man = {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nranks": nranks, "threshold": state.get("thr"),
        "new_n": tot, "existing": {"repo": "pixparse/cc12m-wds",
                                   "parts": 250, "n": OLD_N},
        "total_n": tot + OLD_N,
        "per_source": per,
        "processed_tars": per_src_tars,
        "parts": parts,
        "ranks": [{"rank": x.get("rank"), "n": x.get("n"),
                   "done": len(x.get("done", []))} for x in ranks],
    }
    pth = "/tmp/manifest.json"
    open(pth, "w").write(json.dumps(man, indent=1))
    for a in range(20):
        try:
            api.create_commit(repo_id=TEXT, repo_type="dataset",
                              operations=[CommitOperationAdd("%s/manifest.json" % OUT, pth)],
                              commit_message="aligned2m manifest %d" % man["total_n"])
            break
        except Exception as e:
            print("manifest retry", str(e)[:80], flush=True)
            time.sleep(min(90, 8 * (a + 1)))
    return man


# ---------------------------------------------------------------- probe
def probe(api, a):
    vq, emb, embn, m, p, tf, pf = load_models()
    dcp = ThreadPoolExecutor(32)
    thrs = [0.20, 0.25, 0.30, 0.35, 0.40]
    srcs = SOURCES
    if a.probe_repos:
        want = [x.strip() for x in a.probe_repos.split(",") if x.strip()]
        srcs = [s for s in SOURCES if any(w in s["repo"] for w in want)]
    table = {}
    for s in srcs:
        fs = [f for f in _list_files(api, s["repo"]) if match(s, f)][s.get("skip", 0):]
        if a.probe and len(fs) > a.probe:
            idxs = sorted(set(int(round(i * (len(fs) - 1) / max(1, a.probe - 1)))
                              for i in range(a.probe)))
            fs = [fs[i] for i in idxs]
        elif a.probe:
            fs = fs[:a.probe]
        print("  probe %s: %s" % (s["repo"], fs[:4]), flush=True)
        cands = kept = 0
        hist = {t: 0 for t in thrs}
        t0 = time.time()
        for f in fs:
            try:
                pth = hf_hub_download(s["repo"], f, repo_type="dataset", token=TOK)
            except Exception as e:
                print("  skip", f, str(e)[:80], flush=True)
                continue
            try:
                chunk = []
                for item in iter_job(pth, s, cap=a.cap_cands):
                    chunk.append(item)
                    if len(chunk) >= CHUNK:
                        arrs = [x for x in dcp.map(dec_one, [b for b, _ in chunk])
                                if x is not None]
                        pr = score_chunk(arrs, [c for _, c in chunk][:len(arrs)], m, p)
                        cands += len(arrs)
                        for t in thrs:
                            hist[t] += int((pr >= t).sum())
                        kept += int((pr >= a.thr).sum())
                        chunk = []
                if chunk:
                    arrs = [x for x in dcp.map(dec_one, [b for b, _ in chunk])
                            if x is not None]
                    pr = score_chunk(arrs, [c for _, c in chunk][:len(arrs)], m, p)
                    cands += len(arrs)
                    for t in thrs:
                        hist[t] += int((pr >= t).sum())
                    kept += int((pr >= a.thr).sum())
            finally:
                try:
                    os.remove(pth)
                except Exception:
                    pass
        table[s["repo"]] = {"kind": s["kind"], "files": len(fs), "cands": cands,
                            "kept": kept, "hist": hist, "sec": round(time.time() - t0, 1)}
        print("%-32s files=%d cands=%d kept@%.2f=%d (%.1f%%) 55%%=%.1f%% 50%%=%.1f%% %.0fs"
              % (s["repo"], len(fs), cands, a.thr, kept,
                 100.0 * kept / max(1, cands), 100.0 * hist[0.55] / max(1, cands),
                 100.0 * hist[0.50] / max(1, cands), time.time() - t0), flush=True)
    print("PROBE_TABLE " + json.dumps(table), flush=True)


# ---------------------------------------------------------------- build
def build(api, a):
    rank, nranks = a.rank, a.nranks
    quota = max(1, a.target // nranks)
    vq, emb, embn, m, p, tf, pf = load_models()
    dcp = ThreadPoolExecutor(32)
    dl = ThreadPoolExecutor(3)

    state = {"rank": rank, "nranks": nranks, "thr": a.thr, "n": 0, "cands": 0,
             "done": [], "parts": [], "per_source": {}, "next_seq": 0}
    try:
        sp = hf_hub_download(TEXT, "%s/state_r%d.json" % (OUT, rank),
                             repo_type="dataset", token=TOK)
        state = json.load(open(sp))
        state["nranks"] = nranks
    except Exception:
        pass
    if "next_seq" not in state:
        state["next_seq"] = len(state.get("parts", []))
    done = load_global_done(nranks)
    n = int(state.get("n", 0))
    print("rank %d/%d resume n=%d global_done=%d quota=%d thr=%.2f"
          % (rank, nranks, n, len(done), quota, a.thr), flush=True)

    jobs, meta = build_jobs(api)
    own = []
    for si, f in jobs:
        key = job_key(meta[si], f)
        if zlib.crc32(key.encode()) % nranks == rank and key not in done:
            own.append((si, f))
    print("rank %d own jobs=%d / %d" % (rank, len(own), len(jobs)), flush=True)

    pending, batch_tars, n_batch = [], [], 0
    last_commit = [0.0]

    def _src_state(si):
        return state["per_source"].setdefault(
            meta[si]["repo"], {"cands": 0, "kept": 0, "tars": 0})

    def commit(force_empty=False):
        nonlocal pending, batch_tars, n_batch
        if not pending and not force_empty:
            return
        ops, part = [], None
        if pending:
            codes = np.concatenate([x[0] for x in pending], 0)
            labs = np.concatenate([x[1] for x in pending], 0)
            txts = np.concatenate([x[2] for x in pending], 0)
            toks = np.concatenate([x[3] for x in pending], 0)
            txts_s = np.concatenate([x[4] for x in pending], 0)
            toks_s = np.concatenate([x[5] for x in pending], 0)
            caps = np.concatenate([x[6] for x in pending], 0)
            part = "%s/part_%d%04d" % (OUT, rank, int(state["next_seq"]))
            for nm, arr in (("codes", codes), ("labels", labs), ("text", txts),
                            ("tokens", toks), ("text_s", txts_s), ("tokens_s", toks_s),
                            ("captions", caps)):
                np.save("/tmp/a_%s.npy" % nm, arr)
                ops.append(CommitOperationAdd(part + "_%s.npy" % nm, "/tmp/a_%s.npy" % nm))
            srcs = {}
            for k in batch_tars:
                rr = k.split("::")[0]
                srcs[rr] = srcs.get(rr, 0) + 1
            state["parts"].append({"part": part, "n": int(n_batch), "tars": list(batch_tars),
                                   "sources": srcs, "order": len(state["parts"])})
            state["next_seq"] = int(state["next_seq"]) + 1
        state["done"] = list(done) + [k for k in batch_tars if k not in done]
        state["n"] = n
        open("/tmp/astate.json", "w").write(json.dumps(state))
        open("/tmp/aman_r.json", "w").write(json.dumps(state))
        ops += [CommitOperationAdd("%s/state_r%d.json" % (OUT, rank), "/tmp/astate.json"),
                CommitOperationAdd("%s/manifest_r%d.json" % (OUT, rank), "/tmp/aman_r.json")]
        ok = False
        for at in range(20):
            try:
                api.create_commit(repo_id=TEXT, repo_type="dataset", operations=ops,
                                  commit_message="aligned2m r%d -> %d (%s)"
                                  % (rank, n, part or "state"))
                ok = True
                break
            except Exception as e:
                print("commit retry", str(e)[:90], flush=True)
                time.sleep(min(120, 10 * (at + 1)))
        if not ok:
            raise RuntimeError("commit failed")
        for k in batch_tars:
            done.add(k)
        if part:
            print("COMMIT %s n=%d (+%d)" % (part, n, n_batch), flush=True)
        pending, batch_tars, n_batch = [], [], 0
        last_commit[0] = time.time()
        if rank == 0:
            try:
                merge_manifest(api, state, nranks)
            except Exception as e:
                print("merge err", str(e)[:100], flush=True)

    t0 = time.time()
    futs = {}
    for oi in range(min(3, len(own))):
        si, f = own[oi]
        futs[oi] = dl.submit(hf_hub_download, meta[si]["repo"], f, repo_type="dataset",
                             token=TOK)

    def _consume(items, si, st):
        """Filter a generator of (bytes, caption) -> append aligned arrays. Returns kept."""
        nonlocal n, n_batch
        ktot = 0
        chunk = []
        for item in items:
            chunk.append(item)
            if len(chunk) < CHUNK:
                continue
            arrs = [x for x in dcp.map(dec_one, [b for b, _ in chunk]) if x is not None]
            pr = score_chunk(arrs, [c for _, c in chunk][:len(arrs)], m, p)
            st["cands"] += len(arrs); state["cands"] += len(arrs)
            idxk = np.where(pr >= a.thr)[0]
            if len(idxk):
                keep = [arrs[i] for i in idxk]
                kc = [chunk[i][1] for i in idxk]
                x = torch.from_numpy(np.stack(keep)).permute(0, 3, 1, 2).float()
                x = x.div_(255.0).to(DEV)
                with torch.no_grad():
                    if VQ2 is not None and x.shape[0] > 1:
                        h2 = x.shape[0] // 2
                        i0 = vq.encode(x[:h2])[0]
                        i1 = VQ2.encode(x[h2:].to("cuda:1"))[0].to(i0.device)
                        idx = torch.cat([i0, i1], 0).reshape(-1, G, G)
                    else:
                        idx = vq.encode(x)[0].reshape(-1, G, G)
                    seq = to_scales(idx, emb, embn)
                    tt = p(text=kc, return_tensors="pt", padding="max_length",
                           truncation=True, max_length=NT).to(DEV)
                    hs = m.text_model(**tt)
                    toks = hs.last_hidden_state.float().cpu().numpy().astype(np.float16)
                    txt = F.normalize(m.text_projection(hs.pooler_output),
                                      dim=-1).float().cpu().numpy()
                    short = [" ".join(c.split()[:4]) for c in kc]
                    tts = p(text=short, return_tensors="pt", padding="max_length",
                            truncation=True, max_length=NT).to(DEV)
                    hss = m.text_model(**tts)
                    toks_s = hss.last_hidden_state.float().cpu().numpy().astype(np.float16)
                    txt_s = F.normalize(m.text_projection(hss.pooler_output),
                                        dim=-1).float().cpu().numpy()
                lab = (torch.from_numpy(txt).to(DEV) @ pf.t()).argmax(1).cpu().numpy()
                pending.append((seq.cpu().numpy().astype(np.uint8), lab.astype(np.uint8),
                                txt.astype(np.float16), toks,
                                txt_s.astype(np.float16), toks_s, np.array(kc, dtype=object)))
                n += len(idxk); ktot += len(idxk); n_batch += len(idxk); st["kept"] += len(idxk)
            chunk = []
        if chunk:
            arrs = [x for x in dcp.map(dec_one, [b for b, _ in chunk]) if x is not None]
            pr = score_chunk(arrs, [c for _, c in chunk][:len(arrs)], m, p)
            st["cands"] += len(arrs); state["cands"] += len(arrs)
            idxk = np.where(pr >= a.thr)[0]
            if len(idxk):
                keep = [arrs[i] for i in idxk]
                kc = [chunk[i][1] for i in idxk]
                x = torch.from_numpy(np.stack(keep)).permute(0, 3, 1, 2).float()
                x = x.div_(255.0).to(DEV)
                with torch.no_grad():
                    if VQ2 is not None and x.shape[0] > 1:
                        h2 = x.shape[0] // 2
                        i0 = vq.encode(x[:h2])[0]
                        i1 = VQ2.encode(x[h2:].to("cuda:1"))[0].to(i0.device)
                        idx = torch.cat([i0, i1], 0).reshape(-1, G, G)
                    else:
                        idx = vq.encode(x)[0].reshape(-1, G, G)
                    seq = to_scales(idx, emb, embn)
                    tt = p(text=kc, return_tensors="pt", padding="max_length",
                           truncation=True, max_length=NT).to(DEV)
                    hs = m.text_model(**tt)
                    toks = hs.last_hidden_state.float().cpu().numpy().astype(np.float16)
                    txt = F.normalize(m.text_projection(hs.pooler_output),
                                      dim=-1).float().cpu().numpy()
                    short = [" ".join(c.split()[:4]) for c in kc]
                    tts = p(text=short, return_tensors="pt", padding="max_length",
                            truncation=True, max_length=NT).to(DEV)
                    hss = m.text_model(**tts)
                    toks_s = hss.last_hidden_state.float().cpu().numpy().astype(np.float16)
                    txt_s = F.normalize(m.text_projection(hss.pooler_output),
                                        dim=-1).float().cpu().numpy()
                lab = (torch.from_numpy(txt).to(DEV) @ pf.t()).argmax(1).cpu().numpy()
                pending.append((seq.cpu().numpy().astype(np.uint8), lab.astype(np.uint8),
                                txt.astype(np.float16), toks,
                                txt_s.astype(np.float16), toks_s, np.array(kc, dtype=object)))
                n += len(idxk); ktot += len(idxk); n_batch += len(idxk); st["kept"] += len(idxk)
        return ktot

    for oi, (si, f) in enumerate(own):
        if n >= quota:
            print("quota reached", n, ">=", quota, flush=True)
            break
        if a.session_min and (time.time() - t0) / 60.0 >= a.session_min:
            print("session time reached", flush=True)
            break
        if oi + 3 < len(own):
            si2, f2 = own[oi + 3]
            futs[oi + 3] = dl.submit(hf_hub_download, meta[si2]["repo"], f2,
                                     repo_type="dataset", token=TOK)
        key = job_key(meta[si], f)
        if key in done:
            continue
        try:
            pth = futs[oi].result()
        except Exception as e:
            print("dl skip", key, str(e)[:80], flush=True)
            batch_tars.append(key)
            continue
        st = _src_state(si)
        st["tars"] += 1
        tsi = time.time()
        try:
            _consume(iter_job(pth, meta[si]), si, st)
        except Exception as e:
            print("job err", key, str(e)[:120], flush=True)
        finally:
            try:
                os.remove(pth)
            except Exception:
                pass
        batch_tars.append(key)
        el = time.time() - t0
        print("%-28s %-30s kept+=%d n=%d %.0f img/min %.1fs"
              % (meta[si]["repo"].split("/")[-1], f.split("/")[-1][-28:],
                 st["kept"], n, n / max(1e-9, el) * 60, time.time() - tsi), flush=True)
        if (len(batch_tars) >= a.batch_tars or n_batch >= a.batch_img) and \
                (time.time() - last_commit[0]) >= a.min_commit_sec:
            commit()

    commit(force_empty=True)
    print("RANK_DONE", rank, n, json.dumps(state["per_source"]), flush=True)
    if rank == 0:
        merge_manifest(api, state, nranks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--nranks", type=int, default=4)
    ap.add_argument("--target", type=int, default=2_000_000)
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--batch-tars", type=int, default=8)
    ap.add_argument("--batch-img", type=int, default=8192)
    ap.add_argument("--min-commit-sec", type=int, default=90)
    ap.add_argument("--session-min", type=float, default=55.0)
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--probe-repos", default="")
    ap.add_argument("--cap-cands", type=int, default=4000)
    a = ap.parse_args()
    api = HfApi(token=TOK)
    api.create_repo(TEXT, repo_type="dataset", exist_ok=True)
    if a.probe:
        probe(api, a)
    else:
        build(api, a)


if __name__ == "__main__":
    main()
