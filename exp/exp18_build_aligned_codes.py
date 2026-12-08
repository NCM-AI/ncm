"""Gera CÓDIGOS ALINHADOS (14k imagens já com rótulos inline) usando o codec antigo.
Mesma lógica do builder (to_scales_np: média de embeddings + re-quantiza).
Salva /marimo/aligned_codes.npy (N,5461) e sobe ao HF para durar.
"""
import os
import sys

os.environ.setdefault("HIRES_DOWN", "8")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "_opt"))
sys.path.insert(0, HERE)
from infer_opt import K_HIRES, VQ, cfg_for  # noqa: E402

TOK = os.environ["HF_TOKEN"]
DEV = "cuda"
PURE = "jyrrj/ncm-codes-land-pure"
TEXT = "jyrrj/ncm-codes-land-text"
SCALES = [1, 2, 4, 8, 16, 32, 64]
G = 64
LSUM = sum(s * s for s in SCALES)
D = 64


def main():
    data = np.load("/marimo/codec_data.npy", mmap_mode="r")
    labels = np.load("/marimo/codec_labels.npy")
    N = len(labels)
    vq = VQ(cfg_for(512)).to(DEV).eval()
    vq.load_state_dict(torch.load(hf_hub_download(PURE, "vq/hiresvq_512.pt",
                                                  repo_type="dataset", token=TOK),
                                  map_location="cpu", weights_only=False)["vq"])
    emb = vq.codebook.weight.detach()
    embn = F.normalize(emb, dim=-1)

    codes = np.zeros((N, LSUM), np.uint8)
    for i in range(0, N, 64):
        x = torch.from_numpy(np.asarray(data[i:i + 64])).to(DEV).float().div_(255.0)
        x = x.permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            idx = vq.encode(x)[0].reshape(-1, G, G)
            n = idx.shape[0]
            e = emb[idx.long()].reshape(n, G, G, -1).permute(0, 3, 1, 2)
            out = []
            for s in SCALES:
                if s == G:
                    out.append(idx.reshape(n, -1))
                    continue
                p = F.adaptive_avg_pool2d(e, s)
                q = F.normalize(p, dim=1).permute(0, 2, 3, 1).reshape(-1, p.shape[1])
                out.append((q @ embn.t()).argmax(1).reshape(n, -1))
            seq = torch.cat(out, 1)[:, :LSUM]
            codes[i:i + 64] = seq.cpu().numpy().astype(np.uint8)
        if (i // 64) % 20 == 0:
            print("encoded", i + len(x), "/", N, flush=True)
    np.save("/marimo/aligned_codes.npy", codes)
    print("SAVED aligned_codes", codes.shape, "labels", np.bincount(labels, minlength=7).tolist(),
          flush=True)
    api = HfApi(token=TOK)
    api.upload_file(path_or_fileobj="/marimo/aligned_codes.npy",
                    path_in_repo="aligned/codes_14k.npy", repo_id=TEXT, repo_type="dataset")
    api.upload_file(path_or_fileobj="/marimo/codec_labels.npy",
                    path_in_repo="aligned/labels_14k.npy", repo_id=TEXT, repo_type="dataset")
    print("ALIGNED_CODES_OK", flush=True)


if __name__ == "__main__":
    main()
