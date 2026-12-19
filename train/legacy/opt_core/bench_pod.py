"""Benchmark de inferencia para rodar no POD/GPU (MI300X / RTX 5090) -- NAO local.

Mede, no mesmo hardware e checkpoint:
  * baseline   : `sample()` original (reconstroi o prefixo inteiro -> O(L^3))
  * cached     : KV cache causal + SDPA + inference_mode -> O(L^2)
  * cached+amp : + autocast bf16 (GPU) / fp16
  * cached+comp: + torch.compile(mode='reduce-overhead', shapes estaticas)
  * batch B=N  : throughput com N imagens em paralelo
  * video      : masked diffusion (sample_mdlm) baseline vs SDPA

Uso (no pod, com os pesos baixados do HF):
    python _opt/bench_pod.py                       # 256 e 1024, B=1 e B=8
    python _opt/bench_pod.py --sz 1024 --batch 1 --runs 5
    python _opt/bench_pod.py --verify              # equivalencia numerica na GPU
    python _opt/bench_pod.py --video
    python _opt/bench_pod.py --compile             # A/B do torch.compile
    python _opt/bench_pod.py --local-dir /root/w   # usa pesos ja baixados

Saida: tabela no stdout + `_opt/bench_results.json`.

Requer: torch (CUDA/ROCm), huggingface_hub. Pesos: `migueldbsfnz/ncm-vision`
(repo_type=dataset), token opcional em HF_TOKEN.
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_opt import bench_image, bench_video, verify_equivalence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sz", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--amp", default="bf16", choices=["none", "fp32", "bf16", "fp16"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--video-runs", type=int, default=2)
    ap.add_argument("--video-batch", type=int, default=10)
    ap.add_argument("--kp", type=int, default=32)
    ap.add_argument("--local-dir", default=os.environ.get("NCM_LOCAL_DIR"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "bench_results.json"))
    a = ap.parse_args()

    if a.local_dir:
        os.environ["NCM_LOCAL_DIR"] = a.local_dir

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("!! AVISO: sem GPU; este script e' para o pod. Rode com cuda.", flush=True)
    else:
        print("device=%s  gpu=%s" % (device, torch.cuda.get_device_name(0)), flush=True)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    out = {"device": device, "results": {}}

    if a.verify:
        for sz in a.sz:
            d, agree = verify_equivalence(sz, device, n=64)
            out.setdefault("verify", {})[str(sz)] = {"max_abs_dlogit": d, "argmax_agree": agree}

    for sz in a.sz:
        for b in a.batch:
            key = "sz%d_b%d" % (sz, b)
            print("\n########## %s ##########" % key, flush=True)
            try:
                r = bench_image(sz, b, a.runs, device, temp=1.0, seed=a.seed,
                                do_baseline=True, amp=a.amp, compile_step=a.compile)
                out["results"][key] = r
            except Exception as e:
                print("FAILED %s: %r" % (key, e), flush=True)
                out["results"][key] = {"error": repr(e)}

    if a.video:
        print("\n########## video (MDLM) ##########", flush=True)
        try:
            dt0, dt1 = bench_video(a.video_batch, a.video_runs, a.kp, temp=1.0,
                                   seed=a.seed, device=device, use_bf16=True)
            out["video"] = {"baseline_s": dt0, "fast_s": dt1, "speedup": dt0 / dt1}
        except Exception as e:
            print("video FAILED: %r" % e, flush=True)
            out["video"] = {"error": repr(e)}

    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("\nresultados salvos em %s" % a.out, flush=True)


if __name__ == "__main__":
    main()