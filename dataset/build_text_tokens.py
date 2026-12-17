"""TOKENS do CLIP (16×512) alinhados aos shards de códigos — para CROSS-ATTENTION.

Re-streama os mesmos tars, aplica o MESMO filtro (caption + CLIP image), e grava,
para cada imagem mantida, a sequência de 16 tokens do CLIP text model (16,512, fp16),
na MESMA ordem dos shards de códigos (10k/shard) -> alinhamento exato.
Saída: jyrrj/ncm-codes-land-text/tokens/part_XXXXX.npy
"""
import io
import json
import os
import re
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SRC = "pixparse/cc12m-wds"
PURE = "jyrrj/ncm-codes-land-pure"
OUT = "jyrrj/ncm-codes-land-text"
SHARD = 10000
TARGET = int(os.environ.get("TARGET", "170000"))
NT = 16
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


m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
POS = ["a photo of a natural landscape", "a photo of a mountain", "a photo of a beach",
       "a photo of a forest", "a photo of a lake or river", "a photo of a desert or canyon",
       "a photo of a green field or meadow"]
NEG = ["a photo of a person", "a photo of an animal", "an indoor photo of a room",
       "a drawing or illustration", "a product photo", "a photo of a city street",
       "a photo of food"]
with torch.no_grad():
    t = p(text=POS + NEG, return_tensors="pt", padding=True).to(DEV)
    tf = F.normalize(m.text_projection(m.text_model(**t).pooler_output), dim=-1)


def img_keep(arr):
    imgs = [Image.fromarray(a) for a in arr]
    with torch.no_grad():
        inp = p(images=imgs, return_tensors="pt").to(DEV)
        f = F.normalize(m.visual_projection(m.vision_model(**inp).pooler_output), dim=-1)
        prob = (100.0 * f @ tf.t()).softmax(-1)[:, :len(POS)].sum(-1)
    return (prob >= THR).cpu().numpy()


def txt_tokens(caps):
    with torch.no_grad():
        t = p(text=caps, return_tensors="pt", padding="max_length",
              truncation=True, max_length=NT).to(DEV)
        hs = m.text_model(**t).last_hidden_state          # B, NT, 512
    return hs.float().cpu().numpy().astype(np.float16)


api = HfApi(token=TOK)
api.create_repo(OUT, repo_type="dataset", exist_ok=True, private=False)
man = json.load(open(hf_hub_download(PURE, "manifest.json", repo_type="dataset", token=TOK)))
ntar = int(man.get("pos", {}).get("cc12m", 0))
print("tars:", ntar, flush=True)
shards = sorted(f for f in (x.rfilename for x in api.dataset_info(SRC).siblings)
                if f.endswith(".tar"))[:ntar]

buf = []
n = 0
part = 0
t0 = time.time()


def flush():
    global buf, part
    if not buf:
        return
    arr = np.stack(buf)                                   # N,16,512 fp16
    path = "/tmp/toks_%05d.npy" % part
    np.save(path, arr)
    name = "tokens/part_%05d.npy" % part
    for attempt in range(120):
        try:
            api.create_commit(repo_id=OUT, repo_type="dataset",
                              operations=[CommitOperationAdd(name, path)],
                              commit_message="token shard %d (%d)" % (part, len(arr)))
            print("UP", name, arr.shape, flush=True)
            break
        except Exception as e:
            print("retry", str(e)[:70], flush=True)
            time.sleep(30)
    buf = []
    part += 1


for f in shards:
    pth = hf_hub_download(SRC, f, repo_type="dataset", token=TOK)
    pending = None
    kept = []
    with tarfile.open(pth, "r|") as t:
        for mem in t:
            low = mem.name.lower()
            if low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                try:
                    pending = (mem.name.rsplit(".", 1)[0], t.extractfile(mem).read())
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
                    try:
                        im = Image.open(io.BytesIO(pending[1])).convert("RGB").resize((512, 512))
                        kept.append((np.asarray(im), cap))
                    except Exception:
                        pass
                pending = None
    if kept:
        arr = np.stack([k[0] for k in kept])
        keep = img_keep(arr)
        caps = [kept[i][1] for i in range(len(kept)) if keep[i]]
        if caps:
            for i0 in range(0, len(caps), 256):
                chunk = txt_tokens(caps[i0:i0 + 256])
                for e in chunk:
                    buf.append(e)
                    n += 1
                    if len(buf) >= SHARD:
                        flush()
                        if n >= TARGET:
                            break
                if n >= TARGET:
                    break
    try:
        os.remove(pth)
    except Exception:
        pass
    print("%-36s total %d (%.0f/min)" % (f[-36:], n, n / max(1e-9, time.time() - t0) * 60),
          flush=True)
    if n >= TARGET:
        break

flush()
print("TEXT_TOKENS_DONE", n, "shards", part, flush=True)
