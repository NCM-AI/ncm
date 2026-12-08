"""Monta o dataset do CODEC: imagens reais filtradas (mesmo filtro) + rótulo de cena.
Salva /marimo/codec_data.npy (N,512,512,3 uint8) e /marimo/codec_labels.npy (N uint8).
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SRC = "pixparse/cc12m-wds"
THR = 0.6
SZ = 512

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=14000)
    a = ap.parse_args()
    N = a.n

    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        t = p(text=POS + NEG, return_tensors="pt", padding=True).to(DEV)
        tf = F.normalize(m.text_projection(m.text_model(**t).pooler_output), dim=-1)
        cp = p(text=POS, return_tensors="pt", padding=True).to(DEV)
        pf = F.normalize(m.text_projection(m.text_model(**cp).pooler_output), dim=-1)

    import requests
    r = requests.get("https://huggingface.co/api/datasets/%s/tree/main" % SRC,
                     headers={"Authorization": "Bearer " + TOK}, timeout=60)
    tars = sorted(x["path"] for x in r.json() if x["path"].endswith(".tar"))
    print("tars", len(tars), flush=True)

    data = np.lib.format.open_memmap("/marimo/codec_data.npy", mode="w+",
                                     dtype=np.uint8, shape=(N, SZ, SZ, 3))
    labels = np.zeros(N, np.uint8)
    n = 0
    t0 = time.time()
    for f in tars:
        if n >= N:
            break
        pth = hf_hub_download(SRC, f, repo_type="dataset", token=TOK)
        cands = []
        with tarfile.open(pth, "r|") as t:
            pending = None
            for mem in t:
                low = mem.name.lower()
                if low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                    try:
                        pending = t.extractfile(mem).read()
                    except Exception:
                        pending = None
                elif low.endswith(".json") and pending is not None:
                    cap, w, h = "", 0, 0
                    try:
                        d = json.loads(t.extractfile(mem).read())
                        cap = d.get("caption", "") or ""
                        w = int(d.get("width") or 0)
                        h = int(d.get("height") or 0)
                    except Exception:
                        pass
                    if ok_caption(cap, w, h):
                        cands.append((pending, cap))
                    pending = None
        if cands:
            imgs = []
            for b, _ in cands:
                try:
                    imgs.append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")
                                           .resize((SZ, SZ)), dtype=np.uint8))
                except Exception:
                    imgs.append(None)
            ok = np.array([x is not None for x in imgs])
            with torch.no_grad():
                for i0 in range(0, len(cands), 128):
                    sel = [j for j in range(i0, min(i0 + 128, len(cands))) if ok[j]]
                    if not sel:
                        continue
                    arr = [Image.fromarray(imgs[j]) for j in sel]
                    inp = p(images=arr, return_tensors="pt").to(DEV)
                    fe = F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output),
                                     dim=-1)
                    prob = (100.0 * fe @ tf.t()).softmax(-1)[:, :len(POS)].sum(-1)
                    keep = (prob >= THR).cpu().numpy()
                    sel2 = [sel[j] for j in range(len(sel)) if keep[j]]
                    if not sel2:
                        continue
                    caps = [cands[j][1] for j in sel2]
                    ct = p(text=caps, return_tensors="pt", padding=True, truncation=True).to(DEV)
                    cf = F.normalize(m.text_projection(m.text_model(**ct).pooler_output),
                                     dim=-1)
                    lab = (cf @ pf.t()).argmax(1).cpu().numpy()
                    for j, lb in zip(sel2, lab):
                        if n >= N:
                            break
                        data[n] = imgs[j]
                        labels[n] = lb
                        n += 1
        data.flush()
        try:
            os.remove(pth)
        except Exception:
            pass
        print("%-30s n=%d (%.0f/min)" % (f[-30:], n, n / max(1e-9, time.time() - t0) * 60),
              flush=True)
    np.save("/marimo/codec_labels.npy", labels[:n])
    print("CODEC_DATA_DONE", n, np.bincount(labels[:n], minlength=7).tolist(), flush=True)


if __name__ == "__main__":
    main()
