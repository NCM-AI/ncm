"""BUILD ALINHADO v2 â€” otimizado (prefetch de tar + decode em threads + commit em lote).
ResumÃ­vel: manifest no HF (`aligned/manifest_full.json`, next_tar/done/n).
Cada commit grava CODES+LABELS+TEXT+TOKENS de um lote de tars, na MESMA ordem (alinhado).
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
from infer_opt import VQ, cfg_for  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SRC = "pixparse/cc12m-wds"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
SZ, G, D = 512, 64, 64
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = sum(s * s for s in SCALES)
NT = 16
THR = 0.6
MAN = "aligned/manifest_full.json"
BATCH_TARS = 8
PREFETCH = 6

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


def ok_caption(cap, w=0, h=0):
    if not cap or len(cap.split()) < 5:
        return False
    if BAD.search(cap):
        return False
    if not SCENE.search(cap):
        return False
    if w and h and w < h:
        return False
    return True


def dec_one(args):
    b, c = args
    try:
        return np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((SZ, SZ)),
                          dtype=np.uint8), c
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


def main():
    global SRC, MAN, THR
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=170000)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--prefix", default="aligned2m/p0")
    ap.add_argument("--subdir", default="")
    ap.add_argument("--thr", type=float, default=THR)
    # bench hooks (additive; unset = production path)
    ap.add_argument("--clip-window", type=int, default=96)
    ap.add_argument("--clip-stride", type=int, default=256)
    ap.add_argument("--vq-batch", type=int, default=0,
                    help="chunk the VQ encode (0 = all kept of a tar at once = production)")
    ap.add_argument("--tars-list", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--max-tars", type=int, default=0)
    ap.add_argument("--keep-tars", action="store_true")
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    global DEV
    if a.cpu or os.environ.get("ALIGN_CPU") == "1":
        DEV = "cpu"
    SRC = a.src
    MAN = a.prefix + "/manifest.json"
    THR = a.thr
    LOCAL = bool(a.tars_list)
    PROF = a.prof or os.environ.get("ALIGN_PROF") == "1"
    P = {}

    def _tm(k, t0):
        if PROF:
            P[k] = P.get(k, 0.0) + (time.perf_counter() - t0)

    api = HfApi(token=TOK)
    if not a.out_dir:
        api.create_repo(TEXT, repo_type="dataset", exist_ok=True)
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        mp = os.path.join(a.out_dir, "manifest.json")
        try:
            man = json.load(open(mp)) if os.path.exists(mp) else {"done": [], "next_tar": 0, "n": 0}
        except Exception:
            man = {"done": [], "next_tar": 0, "n": 0}
    else:
        try:
            man = json.load(open(hf_hub_download(TEXT, MAN, repo_type="dataset", token=TOK)))
        except Exception:
            man = {"done": [], "next_tar": 0, "n": 0}
    print("manifest", man["next_tar"], man["n"], flush=True)

    if LOCAL:
        tars = [ln.strip() for ln in open(a.tars_list) if ln.strip()]
    else:
        tars = sorted(x["path"] for x in requests.get(
            "https://huggingface.co/api/datasets/%s/tree/main/%s" % (SRC, a.subdir),
            headers={"Authorization": "Bearer " + TOK}, timeout=60).json()
            if x["path"].endswith(".tar"))
    if a.max_tars:
        tars = tars[:a.max_tars]

    vq = VQ(cfg_for(512)).to(DEV).eval()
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

    dl = ThreadPoolExecutor(PREFETCH)
    dcp = ThreadPoolExecutor(32)
    t0 = time.time()
    n = man["n"]
    start = max(man["next_tar"], a.start)
    end = a.end if a.end > 0 else len(tars)
    futs = {} if LOCAL else {
        ti: dl.submit(hf_hub_download, SRC, tars[ti], repo_type="dataset", token=TOK)
        for ti in range(start, min(start + PREFETCH, end))}
    pending, pending_tars, last_ti = [], 0, start - 1

    def commit():
        nonlocal pending, pending_tars, n, last_ti
        if not pending:
            return
        codes = np.concatenate([x[0] for x in pending], 0)
        labs = np.concatenate([x[1] for x in pending], 0)
        txts = np.concatenate([x[2] for x in pending], 0)
        toks = np.concatenate([x[3] for x in pending], 0)
        part = a.prefix + "/part_%05d" % len(man["done"])
        _tw = time.perf_counter()
        man["done"] = list(man["done"]) + [part]
        man["n"] = n
        man["next_tar"] = last_ti + 1
        if a.out_dir:
            tag = part.replace("/", "_")
            for suf, arr in (("codes", codes), ("labels", labs), ("text", txts), ("tokens", toks)):
                np.save(os.path.join(a.out_dir, tag + "_" + suf + ".npy"), arr)
            open(os.path.join(a.out_dir, "manifest.json"), "w").write(json.dumps(man))
        else:
            np.save("/tmp/ac.npy", codes)
            np.save("/tmp/al.npy", labs)
            np.save("/tmp/at.npy", txts)
            np.save("/tmp/ak.npy", toks)
            open("/tmp/aman.json", "w").write(json.dumps(man))
            for attempt in range(40):
                try:
                    api.create_commit(repo_id=TEXT, repo_type="dataset",
                                      operations=[
                                          CommitOperationAdd(part + "_codes.npy", "/tmp/ac.npy"),
                                          CommitOperationAdd(part + "_labels.npy", "/tmp/al.npy"),
                                          CommitOperationAdd(part + "_text.npy", "/tmp/at.npy"),
                                          CommitOperationAdd(part + "_tokens.npy", "/tmp/ak.npy"),
                                          CommitOperationAdd(MAN, "/tmp/aman.json")],
                                      commit_message="aligned -> %d" % n)
                    print("COMMIT", part, n, flush=True)
                    break
                except Exception as e:
                    print("retry", str(e)[:80], flush=True)
                    time.sleep(min(120, 10 * (attempt + 1)))
        _tm("write", _tw)
        pending, pending_tars = [], 0

    for ti in range(start, end):
        if n >= a.target:
            break
        _td = time.perf_counter()
        pth = tars[ti] if LOCAL else futs[ti].result()
        if not LOCAL and ti + PREFETCH < end:
            futs[ti + PREFETCH] = dl.submit(hf_hub_download, SRC, tars[ti + PREFETCH],
                                            repo_type="dataset", token=TOK)
        _tm("dl_wait", _td)
        _tr = time.perf_counter()
        cands = []
        with tarfile.open(pth, "r|") as tar:
            pend = None
            for mem in tar:
                low = mem.name.lower()
                if low.endswith((".jpg", ".jpeg", ".png", ".webp")):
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
                        cands.append((pend, cap))
                    pend = None
                elif low.endswith(".txt") and pend is not None:
                    try:
                        cap = tar.extractfile(mem).read().decode("utf-8", "ignore").strip()
                    except Exception:
                        cap = ""
                    if ok_caption(cap, 0, 0):
                        cands.append((pend, cap))
                    pend = None
        _tm("read", _tr)
        imgs, caps = [], []
        _tc = time.perf_counter()
        for i0 in range(0, len(cands), a.clip_stride):
            arr = [x for x in dcp.map(dec_one, cands[i0:i0 + a.clip_window]) if x is not None]
            if not arr:
                continue
            with torch.no_grad():
                inp = p(images=[Image.fromarray(x) for x, _ in arr], return_tensors="pt").to(DEV)
                fe = F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output), dim=-1)
                prob = (100.0 * fe @ tf.t()).softmax(-1)[:, :len(POS)].sum(-1)
            keep = (prob >= THR).cpu().numpy()
            for j, (x, c) in enumerate(arr):
                if keep[j]:
                    imgs.append(x)
                    caps.append(c)
        _tm("clip", _tc)
        if not a.keep_tars:
            try:
                os.remove(pth)
            except Exception:
                pass
        last_ti = ti
        if imgs:
            _tv = time.perf_counter()
            vb = a.vq_batch or len(imgs)
            seqs, labs, txts, tokss = [], [], [], []
            for j0 in range(0, len(imgs), vb):
                x = torch.from_numpy(np.stack(imgs[j0:j0 + vb])).permute(0, 3, 1, 2)
                x = x.float().div_(255.0).to(DEV)
                with torch.no_grad():
                    idx = vq.encode(x)[0].reshape(-1, G, G)
                    seq = to_scales(idx, emb, embn)
                    tt = p(text=caps[j0:j0 + vb], return_tensors="pt", padding="max_length",
                           truncation=True, max_length=NT).to(DEV)
                    hs = m.text_model(**tt)
                    toks = hs.last_hidden_state.float().cpu().numpy().astype(np.float16)
                    txt = F.normalize(m.text_projection(hs.pooler_output), dim=-1).float().cpu().numpy()
                lab = (torch.from_numpy(txt).to(DEV) @ pf.t()).argmax(1).cpu().numpy().astype(np.uint8)
                seqs.append(seq.cpu().numpy().astype(np.uint8))
                labs.append(lab)
                txts.append(txt.astype(np.float16))
                tokss.append(toks)
            pending.append((np.concatenate(seqs, 0), np.concatenate(labs, 0),
                            np.concatenate(txts, 0), np.concatenate(tokss, 0)))
            n += len(imgs)
            pending_tars += 1
            _tm("vq_text", _tv)
        if pending_tars >= BATCH_TARS:
            commit()
        print("%-26s n=%d (%.0f/min)" % (tars[ti][-26:], n, n / max(1e-9, time.time() - t0) * 60),
              flush=True)
    commit()
    if PROF:
        P["kept"] = n
        P["wall"] = time.time() - t0
        print("ALIGN_PROF_JSON " + json.dumps(P), flush=True)
    print("ALIGNED_FULL_DONE", n, flush=True)


if __name__ == "__main__":
    main()

