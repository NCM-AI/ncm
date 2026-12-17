"""Gera com PROMPT usando o modelo CROSS-ATTENTION (tokens CLIP) + CLIP-score."""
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
sys.path.insert(0, ROOT)
from infer_opt import K_HIRES, TX, cfg_for                     # noqa: E402
from par_train_fast import _ln, _sdpa                          # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = os.environ.get("NCM_DEV", "cuda")
SCALES = [1, 2, 4, 8, 16, 32, 64]
LSUM = 5461
K = K_HIRES
NT = 16
OFFS = []
_o = 0
for _s in SCALES:
    OFFS.append(_o)
    _o += _s * _s
PURE = "jyrrj/ncm-codes-land-pure"


class XAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True, dropout=0.0)

    def forward(self, x, kv):
        return x + self.ca(self.norm(x), kv, kv, need_weights=False)[0]


class TextCond(nn.Module):
    def __init__(self, d=1024, nh=16, nl=16, nt=NT):
        super().__init__()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Parameter(torch.zeros(nt, d))
        self.xa = nn.ModuleList([XAttn(d, nh) for _ in range(nl)])

    def kv(self, tok):
        return self.proj(tok.float()) + self.pos[None]


def encode_prefix_xattn(net, x, P, kv, xa):
    B, L, d = x.shape
    layers = net.blocks.layers
    nh = layers[0].self_attn.num_heads
    hd = d // nh
    bf16 = x.dtype in (torch.bfloat16, torch.float16)
    for i, layer in enumerate(layers):
        n = _ln(layer.norm1, x, bf16)
        qkv = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, -1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        y = _sdpa(q, k, v, P)
        x = x + layer.self_attn.out_proj(y.transpose(1, 2).reshape(B, L, d))
        x = xa[i](x, kv)
        h = layer.linear2(layer.activation(layer.linear1(_ln(layer.norm2, x, bf16))))
        x = x + h
    return x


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
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    # tamanho vem do proprio ckpt (400M salva d/nl/nh/tc_nl); default = 207M
    d = int(sd.get("d", 1024))
    nl = int(sd.get("nl", 16))
    nh = int(sd.get("nh", 16))
    # tc_nl: se o ckpt nao traz, infere pelo MAIOR indice de `xa.<i>` (nao pelo
    # numero de chaves: contar chaves da' um a menos e perde o ultimo bloco).
    _idx = [int(k.split(".")[1]) for k in sd["textcond"] if k.startswith("xa.")]
    tcnl = int(sd.get("tc_nl") or (max(_idx) + 1))
    net = TX(K, SCALES, LSUM, d=d, nl=nl, nh=nh)
    r = net.load_state_dict(sd["tx"], strict=False)
    if r.unexpected_keys:
        raise RuntimeError("ckpt com chaves inesperadas em tx: %s" % r.unexpected_keys[:4])
    net.to(DEV).eval()
    tc = TextCond(d=d, nh=nh, nl=tcnl).to(DEV)
    r = tc.load_state_dict(sd["textcond"], strict=False)
    if r.unexpected_keys or r.missing_keys:
        raise RuntimeError("TextCond incompativel (tc_nl=%d): missing=%s unexpected=%s"
                           % (tcnl, r.missing_keys[:4], r.unexpected_keys[:4]))
    tc.eval()
    return net, tc, sd.get("step")


@torch.no_grad()
def gen(net, tc, tok, temp=0.7):
    kv = tc.kv(tok)
    B = tok.shape[0]
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(B, 1, -1)
    h = encode_prefix_xattn(net, cls, 1, kv, tc.xa)
    lg = net.head(net.ln(h))[:, 0] / temp
    codes = [None] * len(SCALES)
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
        h = encode_prefix_xattn(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        lg = net.head(net.ln(h))[:, P:] / temp
        codes[si] = torch.multinomial(torch.softmax(lg.reshape(-1, K).float(), -1),
                                      1).reshape(B, Ls)
    return torch.cat(codes, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="hirespar_512_xattn.pt")
    ap.add_argument("--ns", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--out", default="xattn_gen.png")
    a = ap.parse_args()
    net, tc, step = load_model(a.ckpt)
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
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    prompts = ["a beach at sunset", "snowy mountains under a blue sky",
               "a forest lake", "a desert canyon", "green hills and a river",
               "a rocky coast with turquoise water"]
    rows = []
    scores = []
    for pr in prompts:
        with torch.no_grad():
            tt = cp(text=[pr], return_tensors="pt", padding="max_length", truncation=True,
                     max_length=NT).to(DEV)
            tok = clip.text_model(**tt).last_hidden_state
            pooled = F.normalize(clip.text_projection(clip.text_model(**tt).pooler_output), dim=-1)
            codes = gen(net, tc, tok.repeat(a.ns, 1, 1), a.temp)
            z = cb(codes[:, -4096:]).reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
            out = dec(z.float()).clamp(0, 1)
            inp = cp(images=[Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))
                             for x in out], return_tensors="pt").to(DEV)
            imf = F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output), dim=-1)
            sc = (imf @ pooled.t()).squeeze(-1).mean().item()
        scores.append(sc)
        print("%-40s CLIP %.3f" % (pr, sc), flush=True)
        for x in out:
            rows.append((pr, Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))))
    g = Image.new("RGB", (512 * a.ns, 512 * len(prompts) + 24 * len(prompts)), (255, 255, 255))
    d = ImageDraw.Draw(g)
    for r in range(len(prompts)):
        for c in range(a.ns):
            pr, im = rows[r * a.ns + c]
            g.paste(im, (c * 512, r * (512 + 24)))
        d.text((4, r * (512 + 24) + 512 + 4), "%s  (CLIP %.3f)" % (prompts[r], scores[r]), fill=(0, 0, 0))
    g.save(a.out)
    print("SAVED", a.out, "mean CLIP %.3f" % (sum(scores) / len(scores)), flush=True)
    HfApi(token=TOK).upload_file(path_or_fileobj=a.out, path_in_repo="samples/" + os.path.basename(a.out),
                                 repo_id=PURE, repo_type="dataset")


if __name__ == "__main__":
    main()
