"""EXPERIMENTO DECISIVO: separa RUÍDO DE RÓTULO de PERDA DO CODEC.

Baixa cc12m-train-0000.tar, reproduz o filtro EXATO do builder (ok_caption + CLIP)
-> primeiras imagens = shard 0 (alinhamento exato).
Na MESMA amostra mede, com CLIP zero-shot entre as 7 cenas:
  A) agreement(original, rótulo caption)  -> qualidade do rótulo
  B) agreement(reconstruída, rótulo)      -> o que já vimos (~0.22)
  C) agreement(original, reconstruída)    -> fidelidade de CLASSE do codec
  D) stored label == rótulo recalculado do caption -> sanidade do alinhamento
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp7_sample as S  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SRC = "pixparse/cc12m-wds"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
NAMES = S.NAMES
NC = 7
THR = 0.6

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


def feats_of(m, p, imgs, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            inp = p(images=imgs[i:i + bs], return_tensors="pt").to(DEV)
            out.append(F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output), dim=-1))
    return torch.cat(out, 0)


@torch.no_grad()
def decode_codes(cb, dec, codes, bs=8):
    out = []
    for i in range(0, len(codes), bs):
        z = cb(torch.from_numpy(codes[i:i + bs][:, -4096:]).long().to(DEV))
        z = z.reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
        out.append(dec(z.float()).clamp(0, 1))
    return torch.cat(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=220)
    ap.add_argument("--tar", default="cc12m-train-0000.tar")
    a = ap.parse_args()

    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        t = p(text=POS + NEG, return_tensors="pt", padding=True).to(DEV)
        tf = F.normalize(m.text_projection(m.text_model(**t).pooler_output), dim=-1)
    class_pooled = torch.from_numpy(
        np.load(hf_hub_download(TEXT, "class_pooled.npy", repo_type="dataset", token=TOK))
        .astype(np.float32)).to(DEV)

    pth = hf_hub_download(SRC, a.tar, repo_type="dataset", token=TOK)
    print("tar", pth, os.path.getsize(pth) // 1_000_000, "MB", flush=True)
    kept = []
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
                    kept.append((pending, cap))
                pending = None
    print("ok_caption kept", len(kept), flush=True)

    keepmask = np.zeros(len(kept), bool)
    for i0 in range(0, len(kept), 128):
        arr = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((512, 512)))
               for b, _ in kept[i0:i0 + 128]]
        with torch.no_grad():
            inp = p(images=[Image.fromarray(x) for x in arr], return_tensors="pt").to(DEV)
            f = F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output), dim=-1)
            prob = (100.0 * f @ tf.t()).softmax(-1)[:, :len(POS)].sum(-1)
        keepmask[i0:i0 + 128] = (prob >= THR).cpu().numpy()
    fin = [kept[i] for i in range(len(kept)) if keepmask[i]]
    print("CLIP-kept final", len(fin), flush=True)

    codes = np.load(hf_hub_download(PURE, "shards/part_00000.u8.npy",
                                    repo_type="dataset", token=TOK))
    labels = np.load(hf_hub_download(TEXT, "class.npy", repo_type="dataset", token=TOK))
    n = min(len(fin), len(codes))
    rs = np.random.RandomState(1)
    idx = rs.choice(n, min(a.n, n), replace=False)

    # VQ decoder
    vq = torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt", repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)["vq"]
    cb = nn.Embedding(256, 64).to(DEV)
    cb.load_state_dict({"weight": vq["codebook.weight"]})
    sdd = torch.load(hf_hub_download(PURE, "vq/hiresvq_512_perc.pt", repo_type="dataset", token=TOK),
                     map_location="cpu", weights_only=False)
    dec = S.Dec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(DEV).eval()
    dec.load_state_dict(sdd["dec"])

    oimgs = [Image.open(io.BytesIO(fin[i][0])).convert("RGB").resize((512, 512)) for i in idx]
    dimgs = [Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))
             for x in decode_codes(cb, dec, codes[idx])]
    fo = feats_of(m, p, oimgs)
    fd = feats_of(m, p, dimgs)

    pred_o = (fo @ class_pooled.t()).argmax(1).cpu()
    pred_d = (fd @ class_pooled.t()).argmax(1).cpu()
    lab = torch.from_numpy(labels[idx].astype(np.int64))
    caps = [fin[i][1] for i in idx]
    with torch.no_grad():
        tt = p(text=caps, return_tensors="pt", padding=True, truncation=True).to(DEV)
        cf = F.normalize(m.text_projection(m.text_model(**tt).pooler_output), dim=-1)
    clab = (cf @ class_pooled.t()).argmax(1).cpu()

    print("--- N=%d, chance %.3f ---" % (len(idx), 1.0 / NC), flush=True)
    print("D) stored label == caption recomputed  %.3f" % float((clab == lab).float().mean()), flush=True)
    print("A) ORIGINAL  vs rótulo caption         %.3f" % float((pred_o == lab).float().mean()), flush=True)
    print("B) RECONSTR vs rótulo caption          %.3f" % float((pred_d == lab).float().mean()), flush=True)
    print("C) ORIGINAL  vs RECONSTR (classe)      %.3f" % float((pred_o == pred_d).float().mean()), flush=True)
    print("   cos(orig,reconstr) médio             %.4f" % float((fo * fd).sum(-1).mean()), flush=True)
    print("dist original", torch.bincount(pred_o, minlength=NC).tolist(), flush=True)
    print("dist reconstr", torch.bincount(pred_d, minlength=NC).tolist(), flush=True)
    print("dist rótulo  ", torch.bincount(lab, minlength=NC).tolist(), flush=True)
    for k in range(NC):
        mk = lab == k
        if int(mk.sum()) > 0:
            print("  %-10s n=%3d orig %.3f reconstr %.3f" % (
                NAMES[k], int(mk.sum()),
                float((pred_o[mk] == k).float().mean()),
                float((pred_d[mk] == k).float().mean())), flush=True)
    print("EXP10_OK", flush=True)


if __name__ == "__main__":
    main()
