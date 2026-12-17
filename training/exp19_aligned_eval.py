"""Avaliação FIM-A-FIM (decodifica e mede CLIP top-1) para um ckpt de classe.
Mede: (1) imagens REAIS decodificadas (teto) e (2) GERADAS por classe.
Uso: --ckpt <arquivo local> --label <nome>
"""
import argparse
import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
import exp7_sample as S  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
NAMES = S.NAMES
NC = 7


@torch.no_grad()
def decode_codes(cb, dec, codes, bs=8):
    out = []
    for i in range(0, len(codes), bs):
        z = cb(torch.from_numpy(codes[i:i + bs][:, -4096:]).long().to(DEV))
        z = z.reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
        out.append(dec(z.float()).clamp(0, 1))
    return torch.cat(out, 0)


def to_pil(x):
    return Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))


def clip_top1(clip, cp, imgs, cpool):
    feats = []
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            inp = cp(images=imgs[i:i + 16], return_tensors="pt").to(DEV)
            feats.append(F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output),
                                     dim=-1))
    f = torch.cat(feats, 0)
    return (f @ cpool.t()).argmax(1).cpu(), f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", default="ckpt")
    ap.add_argument("--nreal", type=int, default=300)
    ap.add_argument("--ngen", type=int, default=20)
    a = ap.parse_args()

    al = np.load("/marimo/aligned_codes.npy")
    y = np.load("/marimo/codec_labels.npy")
    nval = 2000
    va = np.arange(len(y) - nval, len(y))
    rs = np.random.RandomState(0)
    ridx = rs.choice(va, a.nreal, replace=False)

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
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # (1) real decodificado (teto fim-a-fim)
    real_imgs = [to_pil(x) for x in decode_codes(cb, dec, al[ridx])]
    pred_r, _ = clip_top1(clip, cp, real_imgs, class_pooled)
    real_acc = float((pred_r == torch.from_numpy(y[ridx].astype(np.int64))).float().mean())
    print("%s REAL decodificado top1 %.3f" % (a.label, real_acc), flush=True)

    # (2) gerado
    net, step = S.load_model(a.ckpt)
    print("%s ckpt step %s" % (a.label, step), flush=True)
    rows, accs = [], []
    for k in range(NC):
        with torch.no_grad():
            gt = S.gen(net, class_pooled[k:k + 1].repeat(a.ngen, 1), temp=0.7)
            imgs = [to_pil(x) for x in decode_codes(cb, dec, gt.cpu().numpy())]
        pred, _ = clip_top1(clip, cp, imgs, class_pooled)
        acc = float((pred == k).float().mean())
        accs.append(acc)
        print("  %-10s gerado top1 %.3f" % (NAMES[k], acc), flush=True)
        rows.append(imgs)
    gen_acc = float(sum(accs) / len(accs))
    print("%s GERADO top1 medio %.3f (chance %.3f, real %.3f)" % (
        a.label, gen_acc, 1.0 / NC, real_acc), flush=True)

    W, H = 256, 256
    g = Image.new("RGB", (W * a.ngen, (H + 18) * NC), (255, 255, 255))
    d = ImageDraw.Draw(g)
    for k in range(NC):
        for c, im in enumerate(rows[k]):
            g.paste(im.resize((W, H)), (c * W, k * (H + 18)))
        d.text((3, k * (H + 18) + H + 2), "%s  gen %.2f" % (NAMES[k], accs[k]), fill=(0, 0, 0))
    out = "/marimo/eval_%s.png" % a.label
    g.save(out)
    HfApi(token=TOK).upload_file(path_or_fileobj=out, path_in_repo="samples/" + os.path.basename(out),
                                 repo_id=PURE, repo_type="dataset")
    print("SAVED", out, flush=True)


if __name__ == "__main__":
    main()
