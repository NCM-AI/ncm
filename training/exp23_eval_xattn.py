"""Avalia o CROSS-ATTN alinhado: gera por CLASSE usando os 16 tokens da classe,
decodifica e mede CLIP top-1 (fim-a-fim). Também mede o real decodificado (teto).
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
import exp6_sample as E6  # noqa: E402
import exp7_sample as S   # noqa: E402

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


def clip_pred(clip, cp, imgs, cpool):
    feats = []
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            inp = cp(images=imgs[i:i + 16], return_tensors="pt").to(DEV)
            feats.append(F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output),
                                     dim=-1))
    return (torch.cat(feats, 0) @ cpool.t()).argmax(1).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/marimo/ckpt_xattn.pt")
    ap.add_argument("--ngen", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--nreal", type=int, default=240)
    a = ap.parse_args()

    class_pooled = torch.from_numpy(
        np.load(hf_hub_download(TEXT, "class_pooled.npy", repo_type="dataset", token=TOK))
        .astype(np.float32)).to(DEV)
    class_tokens = torch.from_numpy(
        np.load(hf_hub_download(TEXT, "class_tokens.npy", repo_type="dataset", token=TOK))
        .astype(np.float32)).to(DEV)          # 7,16,512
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

    net, tc, step = E6.load_model(a.ckpt)
    print("ckpt step", step, flush=True)

    # teto: imagens reais decodificadas (usa aligned_14k se existir)
    real_acc = None
    try:
        al = np.load("/marimo/aligned_codes.npy")
        lab = np.load("/marimo/codec_labels.npy")
        ridx = np.random.RandomState(0).choice(len(al) - 2000, a.nreal, replace=False)
        imgs = [to_pil(x) for x in decode_codes(cb, dec, al[ridx])]
        pred = clip_pred(clip, cp, imgs, class_pooled)
        real_acc = float((pred == torch.from_numpy(lab[ridx].astype(np.int64))).float().mean())
        print("REAL decodificado top1 %.3f" % real_acc, flush=True)
    except Exception as e:
        print("sem real:", str(e)[:80], flush=True)

    rows, accs = [], []
    for k in range(NC):
        te = class_tokens[k:k + 1].repeat(a.ngen, 1, 1)
        gt = E6.gen(net, tc, te, a.temp)
        imgs = [to_pil(x) for x in decode_codes(cb, dec, gt.cpu().numpy())]
        pred = clip_pred(clip, cp, imgs, class_pooled)
        acc = float((pred == k).float().mean())
        accs.append(acc)
        print("  %-10s top1 %.3f" % (NAMES[k], acc), flush=True)
        rows.append(imgs)
    mean = float(sum(accs) / len(accs))
    print("XATTN GERADO top1 medio %.3f (chance %.3f)" % (mean, 1.0 / NC), flush=True)

    g = Image.new("RGB", (256 * a.ngen, (256 + 18) * NC), (255, 255, 255))
    d = ImageDraw.Draw(g)
    for k in range(NC):
        for c, im in enumerate(rows[k]):
            g.paste(im.resize((256, 256)), (c * 256, k * (256 + 18)))
        d.text((3, k * (256 + 18) + 256 + 2), "%s  %.2f" % (NAMES[k], accs[k]), fill=(0, 0, 0))
    d.text((3, 2), "xattn aligned step %s mean %.3f" % (step, mean), fill=(200, 0, 0))
    out = "/marimo/xattn_eval.png"
    g.save(out)
    tag = os.path.splitext(os.path.basename(a.ckpt))[0]     # nao sobrescrever outro ckpt
    HfApi(token=TOK).upload_file(path_or_fileobj=out, path_in_repo="samples/%s.png" % tag,
                                 repo_id=PURE, repo_type="dataset")
    print("SAVED", out, flush=True)


if __name__ == "__main__":
    main()
