"""Compile and profile an ONNX model on a Qualcomm Snapdragon NPU via AI Hub.

Usage:
  python npu/aihub_job.py --model npu/models/dec512.onnx --name ncm_dec512 \
      --input z=npu/models/dec512_in.npy \
      --ref npu/models/dec512_out.npy --device "Samsung Galaxy S24"

What it does:
  1. submit_compile_job(target_runtime=qnn_dlc, compute_unit=npu, htp FLOAT16)
  2. wait; on failure download HUB/device logs and show the real error
  3. submit_inference_job on the compiled model with real inputs + profiling
  4. download profile + output data; compare with the PyTorch reference npy
  5. save raw profile JSON and a small summary JSON under npu/results/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import qai_hub as hub

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def _status_code(job):
    st = job.get_status()
    return str(getattr(st, "code", getattr(st, "name", st)))


def _wait_print(job, label, timeout=1800):
    print(f"[{label}] submitted: {job.url}", flush=True)
    t0 = time.time()
    name = None
    while True:
        name = _status_code(job)
        print(f"[{label}] {time.time()-t0:5.0f}s status={name}", flush=True)
        if name in ("SUCCESS", "FAILED", "CANCELLED", "ERROR", "TIMED_OUT"):
            break
        if time.time() - t0 > timeout:
            print(f"[{label}] timeout waiting", flush=True)
            break
        time.sleep(10)
    if name != "SUCCESS":
        d = os.path.join(RES, "logs", label.replace(":", "_"))
        os.makedirs(d, exist_ok=True)
        try:
            paths = job.download_job_logs(d)
            print(f"[{label}] logs:" + ("" if not paths else " " + " ".join(paths)), flush=True)
            for p in paths:
                try:
                    txt = open(p, "r", encoding="utf-8", errors="replace").read()
                    tail = txt[-4000:]
                    print(f"----- {p} -----\n{tail}", flush=True)
                except Exception as e:
                    print("log read err", e, flush=True)
        except Exception as e:
            print("download logs err", e, flush=True)
        try:
            res = job.get_status()
            print(f"[{label}] job status obj: {res}", flush=True)
        except Exception:
            pass
        raise SystemExit(f"{label} failed: {name}")
    return job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ONNX file")
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="Samsung Galaxy S24")
    ap.add_argument("--input", action="append", required=True,
                    help="name=path.npy (npy shape must include batch dim)")
    ap.add_argument("--ref", default=None, help="reference output .npy (for parity)")
    ap.add_argument("--target-runtime", default="qnn_dlc")
    ap.add_argument("--precision", default="FLOAT16")
    ap.add_argument("--compute-unit", default="npu")
    ap.add_argument("--extra-compile-options", default="")
    ap.add_argument("--max-iters", type=int, default=100)
    ap.add_argument("--skip-inference", action="store_true")
    ap.add_argument("--existing-compile-id", default=None)
    a = ap.parse_args()

    hub.set_verbose(False)
    device = hub.Device(a.device)
    cpath = os.path.join(RES, f"{a.name}_compile.json")

    if a.existing_compile_id:
        cjob = hub.get_job(a.existing_compile_id)
        assert isinstance(cjob, hub.CompileJob)
        print("reusing compile job", cjob.url, flush=True)
    else:
        opts = f"--target_runtime {a.target_runtime} --compute_unit {a.compute_unit}"
        if a.precision and a.target_runtime.startswith("qnn"):
            opts += f" --qnn_options default_graph_htp_precision={a.precision}"
        if a.extra_compile_options:
            opts += " " + a.extra_compile_options
        print("submitting compile:", a.model, "->", a.device, "opts:", opts, flush=True)
        cjob = hub.submit_compile_job(
            model=a.model,
            device=device,
            name=a.name,
            options=opts,
        )
        cpath = os.path.join(RES, f"{a.name}_compile.json")
        json.dump({"compile_job_id": cjob.job_id, "url": cjob.url,
                   "device": a.device, "options": opts, "model": a.model},
                  open(cpath, "w"), indent=2)
        _wait_print(cjob, a.name + ":compile")
    json.dump({"compile_job_id": cjob.job_id, "url": cjob.url,
               "device": a.device, "options": locals().get("opts", "")},
              open(cpath, "w"), indent=2)

    # save target model (DLC/context) for reference
    tgt = cjob.get_target_model()
    try:
        dl = os.path.join(RES, "compiled")
        os.makedirs(dl, exist_ok=True)
        outname = os.path.join(dl, f"{a.name}_{a.target_runtime}.bin")
        print("downloading target model to", outname + "(.dlc/.bin)", flush=True)
        cjob.download_target_model(outname)
    except Exception as e:
        print("target model download err", e, flush=True)

    if a.skip_inference:
        return

    inputs = {}
    refs = {}
    for spec in a.input:
        k, p = spec.split("=", 1)
        arr = np.load(p)
        inputs[k] = [arr]
        refs[k] = arr
    print("inputs:", {k: v[0].shape for k, v in inputs.items()}, flush=True)

    iopts = f"--max_profiler_iterations {a.max_iters}"
    print("submitting inference, opts:", iopts, flush=True)
    ijob = hub.submit_inference_job(
        model=tgt,
        device=device,
        name=a.name + "_infer",
        inputs=inputs,
        profile=True,
        options=iopts,
    )
    json.dump({"inference_job_id": ijob.job_id, "url": ijob.url},
              open(os.path.join(RES, f"{a.name}_inference.json"), "w"), indent=2)
    _wait_print(ijob, a.name + ":infer")

    # profile
    prof = ijob.download_profile()
    ppath = os.path.join(RES, f"{a.name}_profile.json")
    # profile may contain non-JSON types; stringify gently
    with open(ppath, "w") as f:
        json.dump(prof, f, indent=2, default=str)
    print("PROFILE saved", ppath, flush=True)
    print("PROFILE keys", list(prof.keys()) if isinstance(prof, dict) else type(prof), flush=True)
    print("PROFILE", json.dumps(prof, indent=2, default=str)[:5000], flush=True)

    # outputs
    outs = ijob.download_output_data()
    opath = os.path.join(RES, f"{a.name}_outputs.npz")
    npz = {}
    for k, v in outs.items():
        arr = v[0] if isinstance(v, (list, tuple)) else v
        npz[f"out_{k}"] = arr
        print("output", k, getattr(arr, "shape", None), getattr(arr, "dtype", None), flush=True)
    np.savez(opath, **npz)
    if a.ref:
        ref = np.load(a.ref)
        out = npz[f"out_{list(outs.keys())[0]}"]
        if out.shape != ref.shape:
            print("SHAPE MISMATCH", out.shape, ref.shape, flush=True)
        else:
            diff = np.abs(out.astype(np.float64) - ref.astype(np.float64))
            md = float(diff.max())
            mean = float(diff.mean())
            rel = float(diff.max() / (np.abs(ref).max() + 1e-12))
            # cosine similarity
            cos = float((out.ravel() @ ref.ravel()) /
                        (np.linalg.norm(out.ravel()) * np.linalg.norm(ref.ravel()) + 1e-12))
            print(f"PARITY max|d|={md:.4e} mean|d|={mean:.4e} rel={rel:.3e} cos={cos:.6f}", flush=True)
            # for decoder: PSNR on clipped image
            if out.shape[-2:] == (512, 512):
                o = np.clip(out, 0, 1)
                r = np.clip(ref, 0, 1)
                mse = float(np.mean((o - r) ** 2))
                psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
                print(f"DECODER PSNR={psnr:.2f} dB", flush=True)

    summary = {
        "name": a.name, "device": a.device, "model": a.model,
        "compile_job": cjob.job_id, "compile_url": cjob.url,
        "inference_job": ijob.job_id, "inference_url": ijob.url,
        "execution_summary": prof.get("execution_summary", prof) if isinstance(prof, dict) else prof,
        "estimated_inference_time_us": prof.get("execution_summary", {}).get("execution_time")
        if isinstance(prof, dict) and isinstance(prof.get("execution_summary"), dict) else prof.get("estimated_inference_time"),
    }
    json.dump(summary, open(os.path.join(RES, f"{a.name}_summary.json"), "w"),
              indent=2, default=str)


if __name__ == "__main__":
    main()
