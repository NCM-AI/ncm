"""TESTE DE ALINHAMENTO: os text embeddings salvos correspondem às MESMAS imagens?
Decodifica códigos reais do shard 16, compara CLIP(imagem) com o caption salvo:
  - par VERDADEIRO vs par EMBARALHADO. Se true ~ shuffled -> DESALINHADO.
Também recompõe o rótulo do caption salvo e compara com class.npy.
"""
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
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
from infer_opt import VQ, cfg_for  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
SHARD = 16
N = 320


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


def main():
    codes = np.load(hf_hub_download(PURE, "shards/part_%05d.u8.npy" % SHARD,
                                    repo_type="dataset", token=TOK))
    labels = np.load(hf_hub_download(TEXT, "class.npy", repo_type="dataset", token=TOK))
    cap = torch.from_numpy(np.load(hf_hub_download(TEXT, "text/part_%05d.npy" % SHARD,
                                                   repo_type="dataset", token=TOK))
                           .astype(np.float32)).to(DEV)
    cpool = torch.from_numpy(np.load(hf_hub_download(TEXT, "class_pooled.npy",
                                                     repo_type="dataset", token=TOK))
                             .astype(np.float32)).to(DEV)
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

    rs = np.random.RandomState(0)
    idx = rs.choice(len(codes), N, replace=False)
    imgs = []
    with torch.no_grad():
        for i in range(0, N, 16):
            z = cb(torch.from_numpy(codes[idx[i:i + 16]][:, -4096:]).long().to(DEV))
            z = z.reshape(-1, 64, 64, 64).permute(0, 3, 1, 2)
            imgs.append(dec(z.float()).clamp(0, 1))
    imgs = torch.cat(imgs, 0)
    feats = []
    with torch.no_grad():
        for i in range(0, N, 16):
            x = imgs[i:i + 16]
            inp = cp(images=[Image.fromarray((im.permute(1, 2, 0).cpu().numpy() * 255)
                                             .astype("uint8")) for im in x],
                     return_tensors="pt").to(DEV)
            feats.append(F.normalize(clip.visual_projection(clip.vision_model(**inp).pooler_output),
                                     dim=-1))
    f = torch.cat(feats, 0)

    c = cap[idx]
    true_cos = (f * c).sum(-1)
    perm = torch.randperm(N, device=DEV)
    shuf_cos = (f * c[perm]).sum(-1)
    print("cos(true caption)  %.4f" % float(true_cos.mean()), flush=True)
    print("cos(shuffled)      %.4f" % float(shuf_cos.mean()), flush=True)
    print("ALINHADO?" , "SIM" if float(true_cos.mean()) > float(shuf_cos.mean()) + 0.02 else "NAO",
          flush=True)

    # class.npy é consistente com os text embeddings salvos?
    lab_cap = (c @ cpool.t()).argmax(1).cpu()
    lab_saved = torch.from_numpy(labels[SHARD * 10000 + idx].astype(np.int64))
    print("class.npy == label do caption salvo: %.3f" % float((lab_cap == lab_saved).float().mean()),
          flush=True)

    # acerto de classe: imagem vs caption (top-1)
    pred_img = (f @ cpool.t()).argmax(1).cpu()
    print("imagem(decod) top1 vs caption label: %.3f" % float((pred_img == lab_cap).float().mean()),
          flush=True)
    print("ALIGN_OK", flush=True)


if __name__ == "__main__":
    main()
