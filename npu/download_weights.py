"""Download the NCM checkpoints needed by the NPU port from HF.

Only small artifacts are fetched (small512.pt 114 MB, decoder 12 MB); the
resulting files are ignored by git (see npu/.gitignore).
"""
import os
from huggingface_hub import hf_hub_download

TOK = os.environ.get("HF_TOKEN")
REPO = "jyrrj/ncm-codes-land-pure"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "weights")

FILES = [
    "ckpt/small512.pt",
    "vq/hiresvq_512_perc.pt",
    "vq/hiresvq_512.pt",
]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in FILES:
        p = hf_hub_download(REPO, f, repo_type="dataset", token=TOK, local_dir=OUT)
        print("OK", p, os.path.getsize(p))
