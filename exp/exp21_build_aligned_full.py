"""BUILD ALINHADO COMPLETO (170k): para CADA imagem mantida, na MESMA iteração,
grava códigos (5461), rótulo de cena, pooled do caption e os 16 tokens do caption.
Resumível: 1 shard por tar + manifest no HF -> morte do sandbox não perde progresso.

Saída no HF jyrrj/ncm-codes-land-text:
  aligned/codes_XXXXX.npy  (n,5461) uint8
  aligned/labels_XXXXX.npy (n,) uint8
  aligned/text_XXXXX.npy   (n,512) float16
  aligned/tokens_XXXXX.npy (n,16,512) float16
  aligned/manifest_full.json
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile
import time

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=170000)
    a = ap.parse_args()

    api = HfApi(token=TOK)
    api.create_repo(TEXT, repo_type="dataset", exist_ok=True)
    try:
        man = json.load(open(hf_hub_download(TEXT, MAN, repo_type="dataset", token=TOK)))
    except Exception:
        man = {"done": [], "next_tar": 0, "n": 0}
    print("manifest", man["next_tar"], man["n"], flush=True)

    tars = sorted(x["path"] for x in requests.get(
        "https://huggingface.co/api/datasets/%s/tree/main" % SRC,
        headers={"Authorization": "Bearer " + TOK}, timeout=60).json()
        if x["path"].endswith(".tar"))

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

    t0 = time.time()
    n = man["n"]
    for ti in range(man["next_tar"], len(tars)):
        if n >= a.target:
            break
        pth = hf_hub_download(SRC, tars[ti], repo_type="dataset", token=TOK)
        cands = []
        with tarfile.open(pth, "r|") as tar:
            pending = None
            for mem in tar:
                low = mem.name.lower()
                if low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                    try:
                        pending = tar.extractfile(mem).read()
                    except Exception:
                        pending = None
                elif low.endswith(".json") and pending is not None:
                    cap, w, h = "", 0, 0
                    try:
                        d = json.loads(tar.extractfile(mem).read())
                        cap = d.get("caption", "") or ""
                        w = int(d.get("width") or 0)
                        h = int(d.get("height") or 0)
                    except Exception:
                        pass
                    if ok_caption(cap, w, h):
                        cands.append((pending, cap))
                    pending = None
        imgs, caps = [], []
        for i0 in range(0, len(cands), 96):
            arr = []
            for b, c in cands[i0:i0 + 96]:
                try:
                    arr.append((np.asarray(Image.open(io.BytesIO(b)).convert("RGB")
                                          .resize((SZ, SZ)), dtype=np.uint8), c))
                except Exception:
                    pass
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
        try:
            os.remove(pth)
        except Exception:
            pass
        if imgs:
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div_(255.0).to(DEV)
            with torch.no_grad():
                idx = vq.encode(x)[0].reshape(-1, G, G)
                seq = to_scales(idx, emb, embn)
                tt = p(text=caps, return_tensors="pt", padding="max_length", truncation=True,
                       max_length=NT).to(DEV)
                hs = m.text_model(**tt)
                toks = hs.last_hidden_state.float().cpu().numpy().astype(np.float16)
                txt = F.normalize(m.text_projection(hs.pooler_output), dim=-1).float().cpu().numpy()
            lab = (torch.from_numpy(txt).to(DEV) @ pf.t()).argmax(1).cpu().numpy().astype(np.uint8)
            part = "aligned/part_%05d" % len(man["done"])
            np.save("/tmp/ac.npy", seq.cpu().numpy().astype(np.uint8))
            np.save("/tmp/al.npy", lab)
            np.save("/tmp/at.npy", txt.astype(np.float16))
            np.save("/tmp/ak.npy", toks)
            n += len(imgs)
            man["done"] = list(man["done"]) + [part]
            man["n"] = n
            man["next_tar"] = ti + 1
            open("/tmp/aman.json", "w").write(json.dumps(man))
            for attempt in range(30):
                try:
                    api.create_commit(repo_id=TEXT, repo_type="dataset",
                                      operations=[
                                          CommitOperationAdd(part + "_codes.npy", "/tmp/ac.npy"),
                                          CommitOperationAdd(part + "_labels.npy", "/tmp/al.npy"),
                                          CommitOperationAdd(part + "_text.npy", "/tmp/at.npy"),
                                          CommitOperationAdd(part + "_tokens.npy", "/tmp/ak.npy"),
                                          CommitOperationAdd(MAN, "/tmp/aman.json")],
                                      commit_message="aligned %d -> %d" % (ti, n))
                    break
                except Exception as e:
                    print("retry", str(e)[:70], flush=True)
                    time.sleep(20)
        else:
            man["next_tar"] = ti + 1
            open("/tmp/aman.json", "w").write(json.dumps(man))
            try:
                api.upload_file(path_or_fileobj="/tmp/aman.json", path_in_repo=MAN,
                                repo_id=TEXT, repo_type="dataset")
            except Exception:
                pass
        print("%-28s n=%d (%.0f/min)" % (tars[ti][-28:], n, n / max(1e-9, time.time() - t0) * 60),
              flush=True)
    print("ALIGNED_FULL_DONE", n, flush=True)


if __name__ == "__main__":
    main()
