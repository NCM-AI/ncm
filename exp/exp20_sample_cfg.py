"""Gera com CLASSIFIER-FREE GUIDANCE (escala s) e mede CLIP top-1 fim-a-fim.
Precisa de ckpt treinado com conditioning dropout (pdrop>0). Testa s=1,2,3.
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
import exp7_sample as S                      # noqa: E402
from par_train_fast import encode_prefix_lm  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
NAMES = S.NAMES
NC = 7
K = S.K
SCALES = S.SCALES
OFFS = S.OFFS


@torch.no_grad()
def gen_cfg(net, text, temp=0.7, scale=1.0):
    B = text.shape[0]
    base = (net.tok.weight[K] + net.pos.weight[0])[None]     # (1,d)
    cond = (base + net.text_proj(text))[:, None, :]          # (B,1,d)
    uncond = base[:, None, :].expand(B, 1, -1)               # (B,1,d)
    cls = torch.cat([cond, uncond], 0)                       # (2B,1,d)
    h = net.ln(encode_prefix_lm(net, cls, 1))
    lg = net.head(h)[:, 0]
    c, u = lg[:B], lg[B:]
    lg = (u + scale * (c - u)) / temp
    codes = [torch.multinomial(torch.softmax(lg.float(), -1), 1).reshape(B, 1)]
    prefix = cls
    for si in range(1, len(SCALES)):
        off, Ls = OFFS[si], SCALES[si] ** 2
        prev_off, prev = OFFS[si - 1], SCALES[si - 1]
        ce = (net.tok(codes[-1]) + net.lev(net.lev_table[prev_off:off])[None]
              + net.pos(net.pos_ids[prev_off + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce.repeat(2, 1, 1)], 1)
        up = F.interpolate(codes[-1].reshape(B, prev, prev).float()[:, None],
                           size=(SCALES[si], SCALES[si]), mode="nearest")[:, 0].reshape(B, -1).long()
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
        P = prefix.shape[1]
        h = net.ln(encode_prefix_lm(net, torch.cat([prefix, q.repeat(2, 1, 1)], 1), P))
        lg = net.head(h)[:, P:]
        c, u = lg[:B], lg[B:]
        lg = (u + scale * (c - u)) / temp
        codes.append(torch.multinomial(torch.softmax(lg.reshape(-1, K).float(), -1), 1)
                     .reshape(B, Ls))
    return torch.cat(codes, 1)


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
    ap.add_argument("--ckpt", default="/marimo/ckpt_aligned.pt")
    ap.add_argument("--ngen", type=int, default=16)
    ap.add_argument("--scales", default="1.0,2.0,3.0")
    ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()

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

    net, step = S.load_model(a.ckpt)
    print("ckpt step", step, flush=True)
    rows_best, best = None, -1
    for sc in [float(x) for x in a.scales.split(",")]:
        accs, rows = [], []
        for k in range(NC):
            gt = gen_cfg(net, class_pooled[k:k + 1].repeat(a.ngen, 1), a.temp, sc)
            imgs = [to_pil(x) for x in decode_codes(cb, dec, gt.cpu().numpy())]
            pred = clip_pred(clip, cp, imgs, class_pooled)
            accs.append(float((pred == k).float().mean()))
            rows.append(imgs)
        mean = float(sum(accs) / len(accs))
        print("CFG scale %.1f  top1 medio %.3f  por classe %s" % (
            sc, mean, ["%.2f" % x for x in accs]), flush=True)
        if mean > best:
            best, rows_best, best_sc, best_accs = mean, rows, sc, accs

    g = Image.new("RGB", (256 * a.ngen, (256 + 18) * NC), (255, 255, 255))
    d = ImageDraw.Draw(g)
    for k in range(NC):
        for c, im in enumerate(rows_best[k]):
            g.paste(im.resize((256, 256)), (c * 256, k * (256 + 18)))
        d.text((3, k * (256 + 18) + 256 + 2), "%s  gen %.2f" % (NAMES[k], best_accs[k]),
               fill=(0, 0, 0))
    d.text((3, 2), "cfgsample step %s scale %.1f mean %.3f" % (step, best_sc, best),
           fill=(200, 0, 0))
    out = "/marimo/cfg_sample.png"
    g.save(out)
    HfApi(token=TOK).upload_file(path_or_fileobj=out, path_in_repo="samples/cfg_sample.png",
                                 repo_id=PURE, repo_type="dataset")
    print("SAVED", out, "BEST", best_sc, best, flush=True)


if __name__ == "__main__":
    main()
