"""QUALIDADE DOS RÓTULOS (CPU, leve): o caption de uma imagem aponta para a MESMA
cena que a imagem? Compara argmax(CLIP imagem) vs argmax(CLIP caption) nas MESMAS imagens.

- Se concordância ~0.22 -> os RÓTULOS (captions) são o gargalo, não o codec.
- Se concordância alta (~0.6) -> os rótulos são bons e o CODEC é que apaga a classe.

Amostra imagens reais do tar 0 (mesmo dataset/filtro ok_caption). Não precisa de GPU.
"""
import argparse
import io
import json
import os
import re
import tarfile

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

TOK = os.environ.get("HF_TOKEN", "")
SRC = "pixparse/cc12m-wds"
NAMES = ["landscape", "mountain", "beach", "forest", "lake", "desert", "field"]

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
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--tar", default="cc12m-train-0000.tar")
    a = ap.parse_args()

    pth = hf_hub_download(SRC, a.tar, repo_type="dataset", token=TOK)
    print("tar", os.path.getsize(pth) // 1_000_000, "MB", flush=True)
    rows = []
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
                    rows.append((pending, cap))
                pending = None
                if len(rows) >= a.n * 4:
                    break
    print("ok_caption candidatos", len(rows), flush=True)

    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    class_pooled = None

    imgs, caps = [], []
    for b, cap in rows:
        if len(imgs) >= a.n:
            break
        try:
            im = Image.open(io.BytesIO(b)).convert("RGB").resize((512, 512))
        except Exception:
            continue
        imgs.append(im)
        caps.append(cap)
    print("usando", len(imgs), flush=True)

    def run_clip(im_list):
        out = []
        with torch.no_grad():
            for i in range(0, len(im_list), a.bs):
                inp = p(images=im_list[i:i + a.bs], return_tensors="pt")
                out.append(F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output),
                                       dim=-1))
        return torch.cat(out, 0)

    def run_text(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), a.bs):
                inp = p(text=texts[i:i + a.bs], return_tensors="pt", padding=True,
                        truncation=True)
                out.append(F.normalize(m.text_projection(m.text_model(**inp).pooler_output),
                                       dim=-1))
        return torch.cat(out, 0)

    pf = run_text(POS)
    fi = run_clip(imgs)
    fc = run_text(caps)
    sim_i = fi @ pf.t()
    sim_c = fc @ pf.t()
    pred_i = sim_i.argmax(1)
    pred_c = sim_c.argmax(1)

    agree = float((pred_i == pred_c).float().mean())
    # margem do caption (top1 - top2): se pequena, rótulo é ambíguo
    top2 = sim_c.topk(2, dim=1).values
    margin = (top2[:, 0] - top2[:, 1])
    print("--- N=%d, acaso %.3f ---" % (len(imgs), 1.0 / 7), flush=True)
    print("AGREEMENT imagem vs caption-label  %.3f" % agree, flush=True)
    print("margem caption  mediana %.4f  frac<0.05 %.3f" % (
        float(margin.median()), float((margin < 0.05).float().mean())), flush=True)
    print("dist imagem  ", torch.bincount(pred_i, minlength=7).tolist(), flush=True)
    print("dist caption ", torch.bincount(pred_c, minlength=7).tolist(), flush=True)
    for k in range(7):
        mk = pred_c == k
        if int(mk.sum()) > 0:
            print("  %-10s n=%3d imagem concorda %.3f" % (
                NAMES[k], int(mk.sum()), float((pred_i[mk] == k).float().mean())), flush=True)
    print("EXP11_OK", flush=True)


if __name__ == "__main__":
    main()
