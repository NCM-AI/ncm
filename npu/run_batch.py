"""Run compile + profiled inference for the remaining NCM NPU pieces sequentially.

Usage: python npu/run_batch.py [scale2,scale4,...]
Each entry calls `npu/aihub_job.py`, which saves its profile/summary/parity
under `npu/results/`.  All computation happens on the Qualcomm AI Hub device
(Samsung Galaxy S24 QNN/HTP fp16); this parent process only uploads inputs and
parses the returned outputs.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

SPECS = {
    "scale2": (["--input", f"tok={MODELS}/ncm_scale2_tok.npy",
                "--input", f"x={MODELS}/ncm_scale2_x.npy",
                "--ref", f"{MODELS}/ncm_scale2_out.npy"], "ncm_scale2.onnx"),
    "scale4": (["--input", f"tok={MODELS}/ncm_scale4_tok.npy",
                "--input", f"x={MODELS}/ncm_scale4_x.npy",
                "--ref", f"{MODELS}/ncm_scale4_out.npy"], "ncm_scale4.onnx"),
    "scale8": (["--input", f"tok={MODELS}/ncm_scale8_tok.npy",
                "--input", f"x={MODELS}/ncm_scale8_x.npy",
                "--ref", f"{MODELS}/ncm_scale8_out.npy"], "ncm_scale8.onnx"),
    "scale16": (["--input", f"tok={MODELS}/ncm_scale16_tok.npy",
                 "--input", f"x={MODELS}/ncm_scale16_x.npy",
                 "--ref", f"{MODELS}/ncm_scale16_out.npy"], "ncm_scale16.onnx"),
    "scale32": (["--input", f"tok={MODELS}/ncm_scale32_chunked_tok.npy",
                 "--input", f"x={MODELS}/ncm_scale32_chunked_x.npy",
                 "--ref", f"{MODELS}/ncm_scale32_chunked_out.npy"],
                "ncm_scale32_chunked.onnx"),
    "textcond": (["--input", f"tok={MODELS}/textcond_kv_in.npy",
                  "--ref", f"{MODELS}/textcond_kv_out.npy"], "textcond_kv.onnx"),
    "clip": (["--input", f"input_ids={MODELS}/clip_text_ids.npy",
              "--input", f"attention_mask={MODELS}/clip_text_mask.npy",
              "--ref", f"{MODELS}/clip_text_out.npy"], "clip_text.onnx"),
}


def main():
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(SPECS)
    rc = 0
    for name in names:
        extra, onnx = SPECS[name]
        cmd = [sys.executable, os.path.join(HERE, "aihub_job.py"),
               "--model", os.path.join(MODELS, onnx),
               "--name", f"ncm_{name}_s24",
               "--device", "Samsung Galaxy S24",
               "--max-iters", "20"] + extra
        print("\n=====", name, "=====", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd)
        print(f"===== {name} rc={r.returncode} {time.time()-t0:.0f}s", flush=True)
        if r.returncode != 0:
            rc = 1
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
