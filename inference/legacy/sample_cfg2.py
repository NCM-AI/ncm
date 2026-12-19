"""CFG (classifier-free guidance) para o xattn: cond vs null(zeros), com top-k.
Gera grid de escalas de CFG para 1 prompt."""
import argparse
import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from transformers import CLIPModel, CLIPProcessor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "_opt"))
sys.path.insert(0, HERE)
import exp6_sample as S  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = os.environ.get("NCM_DEV", "cuda")
PURE = "jyrrj/ncm-codes-land-pure"
K, SCALES, OFFS = S.K, S.SCALES, S.OFFS


def _pick(lg, topk, gen):
    if topk and topk < lg.shape[-1]:
        v, idx = torch.topk(lg, topk, dim=-1)
        s = torch.multinomial(torch.softmax(v.float(), -1), 1, generator=gen)
        return idx.gather(-1, s)
    return torch.multinomial(torch.softmax(lg.float(), -1), 1, generator=gen)


@torch.no_grad()
def gen_cfg(net, tc, tok, temp, topk, scale, seed):
    B = tok.shape[0]
    null = torch.zeros_like(tok)
    kv = tc.kv(torch.cat([tok, null], 0))          # (2B,16,d)
    g = torch.Generator(device=DEV).manual_seed(seed)
    cls = (net.tok.weight[K] + net.pos.weight[0]).view(1, 1, -1).expand(2 * B, 1, -1)
    h = S.encode_prefix_xattn(net, cls, 1, kv, tc.xa)
    lg = net.head(net.ln(h))[:, 0]
    c, u = lg[:B], lg[B:]
    lg = (u + scale * (c - u)) / temp
    codes = [_pick(lg, topk, g).reshape(B, 1)]
    prefix = cls
    for si in range(1, len(SCALES)):
        off, Ls = OFFS[si], SCALES[si] ** 2
        po, prev = OFFS[si - 1], SCALES[si - 1]
        ce = (net.tok(codes[-1]) + net.lev(net.lev_table[po:off])[None]
              + net.pos(net.pos_ids[po + 1:off + 1])[None])
        prefix = torch.cat([prefix, ce.repeat(2, 1, 1)], 1)
        up = F.interpolate(codes[-1].reshape(B, prev, prev).float()[:, None],
                           size=(SCALES[si], SCALES[si]), mode="nearest")[:, 0].reshape(B, -1).long()
        q = (net.tok(up) + net.lev(net.lev_table[off:off + Ls])[None]
             + net.pos(net.pos_ids[off + 1:off + 1 + Ls])[None]).repeat(2, 1, 1)
        P = prefix.shape[1]
        h = S.encode_prefix_xattn(net, torch.cat([prefix, q], 1), P, kv, tc.xa)
        lg = net.head(net.ln(h))[:, P:].reshape(2 * B * Ls, K)
        c, u = lg[:B * Ls], lg[B * Ls:]
        lg = (u + scale * (c - u)) / temp
        codes.append(_pick(lg, topk, g).reshape(B, Ls))
    return torch.cat(codes, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="a forest lake at sunset")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--scales", default="1.0,2.0,4.0")
    ap.add_argument("--out", default="/tmp/cfg.png")
    a = ap.parse_args()
    torch.manual_seed(0)
    net, tc, step = S.load_model(a.ckpt)
    print("step", step, flush=True)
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
    tt = cp(text=[a.prompt], return_tensors="pt", padding="max_length", truncation=True,
             max_length=S.NT).to(DEV)
    ttext = clip.text_model(**tt).last_hidden_state
    rows = []
    for sc in [float(x) for x in a.scales.split(",")]:
        codes = gen_cfg(net, tc, ttext, a.temp, a.topk, sc, seed=1)
        z = cb(codes[:, -4096:]).reshape(1, 64, 64, 64).permute(0, 3, 1, 2)
        out = dec(z.float()).clamp(0, 1)[0]
        im = Image.fromarray((out.detach().permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))
        rows.append((sc, im))
        print("cfg", sc, "ok", flush=True)
    W = 340
    gr = Image.new("RGB", (W * len(rows), W + 22), (255, 255, 255))
    d = ImageDraw.Draw(gr)
    for i, (sc, im) in enumerate(rows):
        gr.paste(im.resize((W, W)), (i * W, 0))
        d.text((i * W + 4, W + 4), "cfg %.1f" % sc, fill=(0, 0, 0))
    gr.save(a.out)
    print("SAVED", a.out, flush=True)
    HfApi(token=TOK).upload_file(path_or_fileobj=a.out, path_in_repo="samples/" + os.path.basename(a.out),
                                 repo_id=PURE, repo_type="dataset")
    print("UPLOADED", flush=True)


if __name__ == "__main__":
    main()
