"""Builder ALINHADO para parquet (FLUX-Reason): imagem -> 512 -> VQ codes + caption tokens.
Filtro de maxima qualidade: score>=min_score, res>=minres, CLIP>=thr, regex de cena, dedup."""
import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import requests
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp21b_build_aligned_full as B  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
TEXT = "jyrrj/ncm-codes-land-text"
SZ, G, D, NT, LSUM = 512, 64, 64, 16, 5461


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="LucasFang/FLUX-Reason-6M")
    ap.add_argument("--subdir", default="Aesthetics-Part01")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--prefix", default="aligned2m/flux_a")
    ap.add_argument("--thr", type=float, default=0.65)
    ap.add_argument("--minres", type=int, default=512)
    ap.add_argument("--cap-col", default="caption_composition")
    ap.add_argument("--score-col", default="score_composition")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--target", type=int, default=300000)
    ap.add_argument("--commit-every", type=int, default=2000)
    a = ap.parse_args()

    api = HfApi(token=TOK)
    api.create_repo(TEXT, repo_type="dataset", exist_ok=True)
    MAN = a.prefix + "/manifest.json"
    try:
        man = json.load(open(hf_hub_download(TEXT, MAN, repo_type="dataset", token=TOK)))
    except Exception:
        man = {"done": [], "n": 0, "next_file": a.start}
    n = man["n"]
    start = max(a.start, man.get("next_file", a.start))
    print("manifest n", n, "start", start, flush=True)

    files = sorted(x["path"] for x in requests.get(
        "https://huggingface.co/api/datasets/%s/tree/main/%s" % (a.src, a.subdir),
        headers={"Authorization": "Bearer " + TOK}, timeout=60).json()
        if x["path"].endswith(".parquet"))
    end = a.end if a.end > 0 else len(files)
    print("files", len(files), "range", start, end, flush=True)

    vq = B.VQ(B.cfg_for(512)).to(DEV).eval()
    vq.load_state_dict(torch.load(hf_hub_download(B.PURE, "vq/hiresvq_512.pt",
                                                  repo_type="dataset", token=TOK),
                                  map_location="cpu", weights_only=False)["vq"])
    emb = vq.codebook.weight.detach()
    embn = F.normalize(emb, dim=-1)
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        t = p(text=B.POS + B.NEG, return_tensors="pt", padding=True).to(DEV)
        tf = F.normalize(m.text_projection(m.text_model(**t).pooler_output), dim=-1)
        cp = p(text=B.POS, return_tensors="pt", padding=True).to(DEV)
        pf = F.normalize(m.text_projection(m.text_model(**cp).pooler_output), dim=-1)

    pending, seen = [], set()
    t0 = time.time()

    def commit():
        nonlocal pending, n
        if not pending:
            return
        codes = np.concatenate([x[0] for x in pending], 0)
        labs = np.concatenate([x[1] for x in pending], 0)
        txts = np.concatenate([x[2] for x in pending], 0)
        toks = np.concatenate([x[3] for x in pending], 0)
        part = a.prefix + "/part_%05d" % len(man["done"])
        np.save("/tmp/ac.npy", codes)
        np.save("/tmp/al.npy", labs)
        np.save("/tmp/at.npy", txts)
        np.save("/tmp/ak.npy", toks)
        man["done"] = list(man["done"]) + [part]
        man["n"] = n
        open("/tmp/aman.json", "w").write(json.dumps(man))
        for attempt in range(30):
            try:
                api.create_commit(repo_id=TEXT, repo_type="dataset", operations=[
                    CommitOperationAdd(part + "_codes.npy", "/tmp/ac.npy"),
                    CommitOperationAdd(part + "_labels.npy", "/tmp/al.npy"),
                    CommitOperationAdd(part + "_text.npy", "/tmp/at.npy"),
                    CommitOperationAdd(part + "_tokens.npy", "/tmp/ak.npy"),
                    CommitOperationAdd(MAN, "/tmp/aman.json")],
                    commit_message="aligned flux -> %d" % n)
                print("COMMIT", part, n, flush=True)
                break
            except Exception as e:
                print("retry", str(e)[:80], flush=True)
                time.sleep(20)
        pending = []

    for fi in range(start, end):
        if n >= a.target:
            break
        try:
            pth = hf_hub_download(a.src, files[fi], repo_type="dataset", token=TOK)
        except Exception as e:
            print("dl err", str(e)[:80], flush=True)
            continue
        try:
            ds = load_dataset("parquet", data_files=pth, split="train", streaming=True)
        except Exception as e:
            print("parquet err", str(e)[:100], flush=True)
            os.remove(pth)
            continue
        batch = []
        for ex in ds:
            if n >= a.target:
                break
            im = ex.get("image")
            cap = ex.get(a.cap_col) or ex.get("caption_entity") or ex.get("caption") or ""
            sc = ex.get(a.score_col)
            if im is None or not cap:
                continue
            if sc is not None:
                try:
                    if float(sc) < a.min_score:
                        continue
                except Exception:
                    pass
            if im.width < a.minres or im.height < a.minres:
                continue
            if not B.ok_caption(cap, im.width, im.height):
                continue
            r = im.convert("RGB").resize((SZ, SZ))
            h = hashlib.md5(np.asarray(r).tobytes()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            batch.append((r, cap))
            if len(batch) >= 256:
                res = _process(batch, vq, emb, embn, m, p, tf, pf)
                if res:
                    pending.append(res)
                batch = []
        if batch:
            res = _process(batch, vq, emb, embn, m, p, tf, pf)
            if res:
                pending.append(res)
        try:
            os.remove(pth)
        except Exception:
            pass
        man["next_file"] = fi + 1
        man["n"] = n
        if len(pending) >= a.commit_every or (fi - start) % 8 == 7:
            commit()
        print("%-24s n=%d (%.0f/min)" % (files[fi][-24:], n,
                                         n / max(1e-9, time.time() - t0) * 60), flush=True)
    commit()
    print("FLUX_DONE", n, flush=True)


def _process(batch, vq, emb, embn, m, p, tf, pf):
    imgs = [x[0] for x in batch]
    caps = [x[1] for x in batch]
    with torch.no_grad():
        inp = p(images=imgs, return_tensors="pt").to(DEV)
        fe = F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output), dim=-1)
        prob = (100.0 * fe @ tf.t()).softmax(-1)[:, :len(B.POS)].sum(-1)
    keep = (prob >= B.THR).cpu().numpy()
    sel = [i for i in range(len(batch)) if keep[i]]
    if not sel:
        return None
    x = torch.from_numpy(np.stack([np.asarray(imgs[i]) for i in sel])).permute(0, 3, 1, 2)
    x = x.float().div_(255.0).to(DEV)
    with torch.no_grad():
        idx = vq.encode(x)[0].reshape(-1, G, G)
        seq = B.to_scales(idx, emb, embn).cpu().numpy().astype(np.uint8)
        tt = p(text=[caps[i] for i in sel], return_tensors="pt", padding="max_length",
               truncation=True, max_length=NT).to(DEV)
        hs = m.text_model(**tt)
        toks = hs.last_hidden_state.float().cpu().numpy().astype(np.float16)
        txt = F.normalize(m.text_projection(hs.pooler_output), dim=-1).float().cpu().numpy()
    lab = (torch.from_numpy(txt).to(DEV) @ pf.t()).argmax(1).cpu().numpy().astype(np.uint8)
    return (seq, lab, txt.astype(np.float16), toks)


if __name__ == "__main__":
    main()
