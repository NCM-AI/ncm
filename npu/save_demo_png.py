"""Save the NPU-decoded demo output (ncm_demo_dec_s24_outputs.npz) to PNG."""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(HERE, "results", "ncm_demo_dec_s24_outputs.npz")
d = np.load(p)
k = list(d.keys())[0]
img = np.clip(d[k][0], 0.0, 1.0).transpose(1, 2, 0)
arr = (img * 255.0 + 0.5).astype(np.uint8)
out = os.path.join(HERE, "demo_npu_decoder_512.png")
Image.fromarray(arr).save(out)
print("saved", out, arr.shape, "mean", arr.mean(), "min", arr.min(), "max", arr.max())
