"""Gera com PROMPT (texto) + CLIP-score, usando hirespar_512_text.pt."""
import argparse
import json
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
sys.path.insert(0, ROOT)
from infer_opt import K_HIRES, TX, cfg_for                     # noqa: E402
from par_train_fast import encode_prefix_lm                    # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s
PURE = "jyrrj/ncm-codes-land-pure"


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b1 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))
        self.b2 = nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.b2(self.b1(x))


class Dec(nn.Module):
    def __init__(self, ch=160, nres=2):
        super().__init__()
        self.inp = nn.Conv2d(64, ch, 3, 1, 1)
        self.rin = nn.Sequential(*[ResBlock(ch) for _ in range(nres)])
        ups = []
        for _ in range(3):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, 1, 1),
                    nn.GroupNorm(8, ch), nn.GELU(), ResBlock(ch)]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, z):
        return self.out(self.ups(self.rin(self.inp(z))))


def load_model(ckpt):
    net = TX(K, SCALES, LSUM, d=1024, nl=16, nh=16)
    net.text_proj = nn.Linear(512, 1024)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["tx"], strict=False)
    net.to(DEV).eval()
    return net, sd.get("step")


@torch.no_grad()
def gen(net, text, temp=0.7):
    B = text.shape[0]
    base = (net.tok.weight[K] + net.pos.weight[0])[None]
    cls = (base + net.text_proj(text))[:, None, :]
    codes = [None] * len(SCALES)
    h = net.ln(encode_prefix_lm(net, cls, 1))
    lg = net.head(h)[:, 0] / temp
    codes[0] = torch.multinomial(torch.softmax(lg.float(), -1), 1).reshape(B, 1)
    prefix = cls
    for si in range(1, len(SCALES)):
        off = OFFS[si]
        Ls = SCALES[si] ** 2
        prev_off = OFFS[si - 1]
        prev = SCALES[si - 1]
        ce = (net.tok(codes[si - 1]) + net.lev(net.lev_table[prev_off:off])[None]
              + net.pos(net.pos_ids[prev_off + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce], 1)
        up = F.interpolate(codes[si - 1].reshape(B, prev, prev).float()[:, None],
                           size=(SCALES[si], SCALES[si]), mode="nearest")[:, 0].reshape(B, -1).long()
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None])
        P = prefix.shape[1]
        h = net.ln(encode_prefix_lm(net, torch.cat([prefix, q], 1), P))
        lg = net.head(h)[:, P:] / temp
        codes[si] = torch.multinomial(torch.softmax(lg.reshape(-1, K).float(), -1),
                                      1).reshape(B, Ls)
    return torch.cat(codes, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="hirespar_512_text.pt")
    ap.add_argument("--ns", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--out", default="text_gen.png")
    a = ap.parse_args()

    net, step = load_model(a.ckpt)
    print("ckpt step", step, flush=True)
    vq = torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt", repo_type="dataset", token=TOK),
                    map_location="cpu", weights_only=False)["vq"]
    cb = nn.Embedding(256, 64).to(DEV)
    cb.load_state_dict({"weight": vq["codebook.weight"]})
    sdd = torch.load(hf_hub_download(PURE, "vq/hiresvq_512_perc.pt", repo_type="dataset", token=TOK),
                     map_location="cpu", weights_only=False)
    dec = Dec(sdd.get("dec_ch", 160), sdd.get("dec_nres", 2)).to(DEV).eval()
    dec.load_state_dict(sdd["dec"])
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    prompts = ["a beach at sunset", "snowy mountains under a blue sky",
               "a forest lake", "a desert canyon", "green hills and a river",
               "a rocky coast with turquoise water"]
    with torch.no_grad():
        t = clip_p(text=prompts, return_tensors="pt", padding=True).to(DEV)
        tf = F.normalize(clip.text_projection(clip.text_model(**t).pooler_output), dim=-1)
    imgs = []
    scores = []
    for i, pr in enumerate(prompts):
        with torch.no_grad():
            t = clip_p(text=[pr], return_tensors="pt", padding=True).to(DEV)
            te = F.normalize(clip.text_projection(clip.text_model(**t).pooler_output), dim=-1)
            rep = te.repeat(a.ns, 1)
            codes = gen(net, rep, a.temp)
            z = cb(codes[:, -4096:]).reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
            out = dec(z.float()).clamp(0, 1)
            inp = clip_p(images=[Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))
                                 for x in out], return_tensors="pt").to(DEV)
            imf = F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output), dim=-1)
            sc = (imf @ te.t()).squeeze(-1).mean().item()
        scores.append(sc)
        print("%-40s CLIP %.3f" % (pr, sc), flush=True)
        for x in out:
            imgs.append((pr, Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))))
    cols = a.ns
    rows = len(prompts)
    g = Image.new("RGB", (512 * cols, 512 * rows + 24 * rows), (255, 255, 255))
    d = ImageDraw.Draw(g)
    for r in range(rows):
        for c in range(cols):
            pr, im = imgs[r * cols + c]
            g.paste(im, (c * 512, r * (512 + 24)))
        d.text((4, r * (512 + 24) + 512 + 4), "%s  (CLIP %.3f)" % (pr, scores[r]), fill=(0, 0, 0))
    g.save(a.out)
    print("SAVED", a.out, "mean CLIP %.3f" % (sum(scores) / len(scores)), flush=True)
    HfApi(token=TOK).upload_file(path_or_fileobj=a.out, path_in_repo="samples/" + os.path.basename(a.out),
                                 repo_id=PURE, repo_type="dataset")
    print("UPLOADED", flush=True)


if __name__ == "__main__":
    main()
