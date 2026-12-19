"""MÉTRICA DECISIVA: top-1 entre as 7 classes de cena.
- REAL-DECODED: códigos reais -> decode -> argmax(7 classes) vs rótulo verdadeiro = TETO.
- GERADO: modelo classe -> argmax vs classe pedida = ADERÊNCIA.
- Acaso = 1/7 = 0.143.
"""
import argparse
import os
import sys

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
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
NAMES = S.NAMES
NC = 7


def clip_feats(clip, cp, imgs, bs=8):
    feats = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = imgs[i:i + bs]
            inp = cp(images=[Image.fromarray((im.permute(1, 2, 0).cpu().numpy() * 255)
                                             .astype("uint8")) for im in x],
                     return_tensors="pt").to(DEV)
            feats.append(F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output),
                                     dim=-1))
    return torch.cat(feats, 0)


@torch.no_grad()
def decode_codes(cb, dec, codes, bs=8):
    out = []
    for i in range(0, len(codes), bs):
        z = cb(torch.from_numpy(codes[i:i + bs][:, -4096:]).long().to(DEV))
        z = z.reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
        out.append(dec(z.float()).clamp(0, 1))
    return torch.cat(out, 0)


def report(tag, pred, true):
    acc = float((pred == true).float().mean())
    print("%s top1 %.3f (chance %.3f)" % (tag, acc, 1.0 / NC), flush=True)
    for k in range(NC):
        m = true == k
        if int(m.sum()) > 0:
            print("  %-10s n=%3d acc %.3f" % (NAMES[k], int(m.sum()),
                                              float((pred[m] == k).float().mean())), flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nreal", type=int, default=350)
    ap.add_argument("--ngen", type=int, default=21)
    ap.add_argument("--shard", type=int, default=16)
    a = ap.parse_args()

    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    class_pooled = torch.from_numpy(
        np.load(hf_hub_download(TEXT, "class_pooled.npy", repo_type="dataset", token=TOK))
        .astype(np.float32)).to(DEV)

    vq = torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt", repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)["vq"]
    cb = nn.Embedding(256, 64).to(DEV)
    cb.load_state_dict({"weight": vq["codebook.weight"]})
    sdd = torch.load(hf_hub_download(PURE, "vq/hiresvq_512_perc.pt", repo_type="dataset", token=TOK),
                     map_location="cpu", weights_only=False)
    dec = S.Dec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(DEV).eval()
    dec.load_state_dict(sdd["dec"])

    # ---- REAL-DECODED (teto) ----
    codes = np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % a.shard,
                                    repo_type="dataset", token=TOK))
    labels = np.load(hf_hub_download(TEXT, "class.npy", repo_type="dataset", token=TOK))
    off = a.shard * 10000
    rs = np.random.RandomState(0)
    idx = rs.choice(len(codes), a.nreal, replace=False)
    imgs = decode_codes(cb, dec, codes[idx])
    f = clip_feats(clip, cp, imgs)
    sims = f @ class_pooled.t()
    true = torch.from_numpy(labels[off + idx].astype(np.int64))
    real_acc = report("REAL-DECODED", sims.argmax(1).cpu(), true)

    # ---- GERADO (aderência) ----
    net, step = S.load_model("hirespar_512_class.pt")
    print("ckpt step", step, flush=True)
    gs, gt = [], []
    for k in range(NC):
        te = class_pooled[k:k + 1].repeat(a.ngen, 1)
        gc = S.gen(net, te, temp=0.7)
        gc = gc.cpu().numpy()
        imgs = decode_codes(cb, dec, gc)
        f = clip_feats(clip, cp, imgs)
        sims = f @ class_pooled.t()
        gs.append(sims.argmax(1).cpu())
        gt.append(torch.full((a.ngen,), k, dtype=torch.long))
    gen_acc = report("GERADO", torch.cat(gs), torch.cat(gt))
    print("SUMMARY real_decoded %.3f  generated %.3f  chance 0.143" % (real_acc, gen_acc),
          flush=True)


if __name__ == "__main__":
    main()
