# `_opt/` — training-speed optimisation layer (`train_opt.py`, `bench_train.py`)

> **Inference** optimisation lives in `infer_opt.py` / `bench_pod.py` /
> `RELATORIO-INFER-OPT.md`. This report is the **training** counterpart.

Additive, **new** code only. Nothing under `train/`, `models/`, `cloud/` was modified and
nothing is uploaded. It re-implements the three training steps of the image/video
pipeline (VQ-VAE, transformer-over-codes, masked diffusion) with the bottlenecks removed,
and ships an A/B benchmark to measure the gain on the pod.

```
_opt/
  opt_utils.py    AMP + GradScaler, fused AdamW, torch.compile wrapper, mask cache,
                  channels_last, backend/thread setup, median timer
  data_opt.py     vectorised + pre-built data sources (frames_batch, video_batch,
                  procedural images) with a per-sample Python-loop reference
  train_opt.py    the optimised loops + a CLI to run them
  bench_train.py  before/after benchmark for every component (+ ablation, + data micro)
  RELATORIO-TRAIN-OPT.md   this file
```

## Run it

On the pod (GPU), from the repo root:

```bash
# full A/B benchmark with per-switch ablation; writes _opt/BENCH.md + bench_report.json
python _opt/bench_train.py --device cuda --profile gpu --iters 30 --tag mi300x

# run the optimised loops for real; MI300X docs say fp16 is ~30% faster than bf16 there
python _opt/train_opt.py --component all --steps 200 --device cuda --amp fp16

# quick correctness/speed smoke of the optimised loop
python _opt/train_opt.py --component vqv --steps 50 --device cuda
```

`bench_train.py` flags: `--components vq,vqv,tx,mdlmv,mdlmc`, `--batch N` (override),
`--no-compile`, `--no-ablation`, `--no-data`, `--iters`, `--profile gpu|cpu`, `--threads`.

On a laptop borrow the small profile (this is what the local machine can run; it is a
scaled-down shape, not the original one):

```bash
python _opt/bench_train.py --device cpu --profile cpu --iters 15
```

## What changed, and why

| # | Change | Mechanism (why it is faster) | Expected gain (GPU) | Expected gain (CPU) | GPU-only? |
|---|---|---|---|---|---|
| 1 | **Vectorised data gen** (`frames_vec`, `video_vec`) | `frames_batch` loops `for b in range(n)` with per-sample `int()` + slice-assign; `video_batch` calls it `T` times ⇒ 128·16 = 2048 Python iterations/step. Vectorised: flat-index `scatter_`, 1–2 kernels, no Python. | 5–50× on the data part | 10–100× on the data part | no |
| 2 | **Pre-built dataset** (uint8 tensor) | The generator is a deterministic function of `(idx, t)`: build once, then `pre[idx, ts]`. Removes the whole generator from the step; uint8 is 4× smaller than fp32. | 5–50× on the data part | 10–100× on the data part | no |
| 3 | **bf16/fp16 autocast** (+ `GradScaler` for fp16) | Uses tensor cores: matmul/conv run 2–8× faster than fp32. fp16 needs loss scaling (handled in `AMP`); bf16 does not. | 1.8–3× on the model part | 1.0–1.5× (AVX2 has no bf16 units; can even regress) | mostly |
| 4 | **`torch.compile`** | Kernel fusion + fewer launches + no per-op Python. | 1.2–2× | 1.2–2× *if* a C++ toolchain exists | no (but see note) |
| 5 | **Fused AdamW** | One update kernel instead of ~5 elementwise passes; matters when the optimizer is a visible fraction of the step. | 1.05–1.3× | ~1.0–1.1× | mostly |
| 6 | **Larger batch + grad accumulation** | Amortises fixed per-step overhead; raises **throughput** (samples/s), not step/s. | +throughput | +throughput | no |
| 7 | **`channels_last`** | NHWC is the preferred conv layout for cuDNN (GPU) and oneDNN (CPU); the VQ encoder/decoder is 100% conv. | 1.1–1.4× on VQ | 1.3–2× on VQ | no |
| 8 | **Pre-computed causal mask** | `torch.triu(torch.full((T,T),-inf))` rebuilt **every step** (T=342 → 117 k floats; T=1025 → 1 M). Cached once. | small, free | small, free | no |
| 9 | **SDPA `is_causal=True`** | Removes the mask tensor entirely and uses the fused attention kernel instead of `nn.TransformerEncoder`'s explicit-mask path. | 1.1–1.5× on attention | 1.1–1.4× | no |
| 10 | **Pre-computed codes** | `train_mdlm_codes.py` re-runs the frozen encoder every step; the repo's own `prep_codes.py` doc measures **~85 ms/step** saved by caching them (teacher forcing is deterministic). | 1.3–3× on `mdlmc` | 1.3–2× | no |
| 11 | **Fast EMA** (`bincount`+`index_add_`) | Replaces `F.one_hot(idx,K)` + `oh.t() @ zn` — a `(B·G², K)` alloc and a `(K, B·G²)·(B·G², D)` GEMM — with an O(P) `bincount` and an O(P·D) scatter-add. Same numbers, K× fewer FLOPs (image VQ: 32768·512·128 ≈ 2.1 GFLOP and 64 MB alloc → ~4 MFLOP). | 1.2–1.5× on VQ | 1.1–1.4× on VQ | no |
| 12 | **`fast_mask`** (in-place + `masked_fill`) | Removes `rand_like(codes.float())` (an extra fp32 alloc of the whole batch) and `full_like` per step. | small | small | no |
| 13 | **`zero_grad(set_to_none=True)`** | Already present in the originals; kept. | — | — | no |
| 14 | **TF32 + `cudnn.benchmark`** | TF32 tensor cores for the fp32 path; cuDNN autotunes conv algos for the fixed shape. | 1.5–4× on fp32 conv/matmul | n/a | yes |

Combined, the switches multiply. On the GPU the model part (3·4·5·7·9·14) alone is
comfortably ≥3×, and the data part (1·2) is 10–50×; on CPU the win is concentrated in
1, 2, 7, 10, 11 and is **component dependent** — see “Honesty” below.

## Benchmark methodology

* Same batch, same hardware for “before” and “after”; `step/s` is the median over
  `--iters` steps after warm-up (JIT / compile / cuDNN-autotune / allocator warm-up).
* `before` = `OptFlags.baseline()` (every switch off, fp32, mask rebuilt each step,
  one-hot EMA, per-sample data loop) and inherits torch’s defaults for TF32.
* `after` = `OptFlags.optimized()` (every switch on, bf16, SDPA, fused, compile, TF32).
* The **ablation** turns the switches on one at a time (cumulative) so each row’s gain
  is attributable; on CUDA the first extra row is `tf32+cudnn`.
* Throughput is reported as unit/s (`img`, `frame`, `codes-seq`, `video`, `seq`) so a
  larger-batch “after” that has lower step/s but higher unit/s is not misread.

## Honesty / caveats

* These are **re-implementations** of the same steps (same block types, widths, losses,
  straight-through, EMA, MDLM weighting), not imports of `train/*.py` (those pull the
  tokenizer/hydra/HF stack). The comparison is therefore *relative* speedup of the recipe,
  not an absolute claim about the exact original script.
* `torch.compile` needs a C++ toolchain. On the Linux pod it works; on Windows it needs
  MSVC `cl.exe` on `PATH`, otherwise `maybe_compile` logs the reason once and runs eager
  (this was verified on the local box — no compiler ⇒ eager fallback, no crash).
* bf16 autocast on this CPU (AVX2, no AMX/AVX512-bf16) can be **slower** than fp32; the
  CPU profile defaults to bf16 for parity with the pod but you can pass `--amp none`.
* On MI300X the repo’s own notes (`train/amp_utils.py`, `docs/OTIM-MI300X-20.md`) say fp16
  is ~30 % faster than bf16 on the HIP path — try `--amp fp16` there (GradScaler is wired).
* Gradient accumulation (`--accum`) is implemented and correct under AMP but does not
  raise step/s; it is there to reach a large effective batch on small VRAM.

## What to measure on the pod

1. `step/s` before vs after per component (headline; target ≥3×).
2. The ablation table — which switch actually pays on MI300X (expect `amp`, `compile`,
   `fast_ema`, `tf32`, and for `vqv` the data switches to dominate).
3. unit/s at 4× batch with `--accum 4` (throughput, GB/s of data, VRAM headroom).
4. `bpyi`/GPU util: confirm the data switches moved the step from launch/Python-bound to
   compute-bound (`nvidia-smi dmon`/`rocm-smi`).

## Bug fix — 1-D codes crashed the MDLM step

**Symptom (pod):** `RuntimeError: output with shape [4096] doesn't match the broadcast
shape [4096, 4096]` in the `fast_mask` line.

**Root cause.** `VQVAE.encode` returns *flat* indices `(B·G²,)` (the straight-through
trainer consumes them flat), so `encode_codes` cached a **1-D** tensor. In
`MDLMCodesTrainer` both branches then fed a 1-D `codes` in:
* re-encode branch (`precompute_codes=False`, i.e. the baseline): `encode_codes(vq, X[b])`
  with `b` of size 16 and `G²=256` ⇒ flat length **16·256 = 4096**;
* pre-compute branch: `codes_all[b]` on a 1-D `codes_all` ⇒ flat `(16,)`.

Then `torch.rand(codes.shape).lt_(t[:, None])` = `rand([4096]).lt_(([4096,1]))` broadcasts
to `[4096,4096]`, and an *in-place* op cannot have that shape ⇒ the exact error
(`4096 = B·G²` is what pins it to `mdlmc`, not `mdlmv`).

**Fix (at the root + belt-and-suspenders):**
1. `encode_codes` now always returns **2-D `(N, G²)`** (`idx.reshape(b, G²)` per chunk) and
   asserts it. This fixes every consumer at once (`tx` via `to_scales`, `mdlmv` via
   `reshape(-1, L)`, `mdlmc` via `codes_all`/re-encode).
2. New `ensure_codes(codes, batch, L, where)`: reshapes the one legitimate 1-D case
   (contiguous `batch*L` flat codes) and otherwise **raises with the offending shape**
   instead of silently broadcasting. Used in `MDLMTrainer.micro` and both branches of
   `MDLMCodesTrainer.micro`.
3. `MDLMCodesTrainer` now supports both `fast_mask` and the reference masking path (both
   fed by `ensure_codes`), so the ablation can toggle it.
4. Explicit shape asserts added at build time: `mdlmc/codes_all == (N, G²)`,
   `mdlmv/seq_all (*, L)`, `tx/seq_all (N, 341)`, and `vq/_get_x` is 4-D.
