"""Build the VQ decoder input latent z from one real dataset code row.

`demo_codes_sample.npy` is row 0 of the NCM real split code shard
(`data/real/shards/part_00000.u8.npy`, uint8 codes of length 5461 = all 7
scales; the decoder uses the last 4096 = scale64 codes).  Lookup uses the
`hiresvq_512.pt` codebook (256 x 64) from HF `jyrrj/ncm-codes-land-pure`.

Output: npu/models/demo_dec_z.npy [1,64,64,64] float32, fed to dec512.onnx.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = os.environ.get("HF_TOKEN")
REPO = "jyrrj/ncm-codes-land-pure"

codes = np.load(os.path.join(HERE, "demo_codes_sample.npy"))[-4096:].astype(np.int64)
p = hf_hub_download(REPO, "vq/hiresvq_512.pt", repo_type="dataset", token=TOK,
                    local_dir=os.path.join(HERE, "weights"))
vq = torch.load(p, map_location="cpu", weights_only=False)["vq"]
W = vq["codebook.weight"].float()  # [256, 64]
z = (W[torch.from_numpy(codes)].reshape(64, 64, 64).permute(2, 0, 1)
     .unsqueeze(0).contiguous().numpy().astype(np.float32))
out = os.path.join(HERE, "models", "demo_dec_z.npy")
os.makedirs(os.path.dirname(out), exist_ok=True)
np.save(out, z)
print("saved", out, z.shape, float(z.min()), float(z.max()))
