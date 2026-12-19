"""Compara DECODERS nos MESMOS códigos reais: perc (atual) vs strong (GAN/mais steps).
Métrica honesta: top-1 entre 7 cenas vs rótulo caption + cosine. Salva painel lado a lado.
Se strong subir o teto -> troca o decoder SEM retreinar o modelo de texto.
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


def clip_feats(clip, cp, imgs, bs=16):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            inp = cp(images=imgs[i:i + bs], return_tensors="pt").to(DEV)
            out.append(F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output),
                                   dim=-1))
    return torch.cat(out, 0)


def load_dec(path):
    sdd = torch.load(path, map_location="cpu", weights_only=False)
    dec = S.Dec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(DEV).eval()
    dec.load_state_dict(sdd["dec"])
    return dec, sdd.get("step")


def to_pil(x):
    return Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--shard", type=int, default=16)
    ap.add_argument("--out", default="dec_compare.png")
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

    codes = np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % a.shard,
                                    repo_type="dataset", token=TOK))
    labels = np.load(hf_hub_download(TEXT, "class.npy", repo_type="dataset", token=TOK))
    off = a.shard * 10000
    rs = np.random.RandomState(0)
    idx = rs.choice(len(codes), a.n, replace=False)
    lab = torch.from_numpy(labels[off + idx].astype(np.int64))

    results = {}
    panels = {}
    for name, path in [
        ("perc", "vq/hiresvq_512_perc.pt"),
        ("strong", "vq/hiresvq_512_strong.pt"),
    ]:
        dec, dstep = load_dec(hf_hub_download(PURE, path, repo_type="dataset", token=TOK))
        imgs_t = decode_codes(cb, dec, codes[idx])
        feats = clip_feats(clip, cp, [to_pil(x) for x in imgs_t])
        sims = feats @ class_pooled.t()
        pred = sims.argmax(1).cpu()
        acc = float((pred == lab).float().mean())
        cos = float((feats * class_pooled[lab]).sum(-1).mean())
        results[name] = (acc, cos, int(dstep or 0))
        print("%-7s top1 %.3f cos %.4f (dec step %s)" % (name, acc, cos, dstep), flush=True)
        for k in range(NC):
            mk = lab == k
            if int(mk.sum()) > 0:
                print("   %-10s n=%3d acc %.3f" % (NAMES[k], int(mk.sum()),
                                                  float((pred[mk] == k).float().mean())),
                      flush=True)
        panels[name] = [to_pil(x) for x in imgs_t[:8]]
        del dec, imgs_t, feats
        torch.cuda.empty_cache()

    print("chance %.3f" % (1.0 / NC), flush=True)
    g = Image.new("RGB", (512 * 8, 512 * 2 + 40), (255, 255, 255))
    d = ImageDraw.Draw(g)
    for r, name in enumerate(["perc", "strong"]):
        for c, im in enumerate(panels[name]):
            g.paste(im, (c * 512, r * (512 + 20) + 20))
        acc, cos, ds = results[name]
        d.text((4, r * (512 + 20) + 4), "%s  top1 %.3f  cos %.4f  (dec %d)" % (name, acc, cos, ds),
               fill=(0, 0, 0))
    g.save(a.out)
    HfApi(token=TOK).upload_file(path_or_fileobj=a.out, path_in_repo="samples/" + a.out,
                                 repo_id=PURE, repo_type="dataset")
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
