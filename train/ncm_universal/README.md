# NCM Universal Parallel Trainer

Self-contained trainer for the **NCM parallel prefix-LM** (7 scales, never AR) supporting
1B (d1536 nl27 nh16 tc_nl27 = 1.030B, `flops_legacy` = 51.452 TFLOP/sample) and 533M
(d1280 nl20 nh16 tc_nl20) on multiple GPUs with automatic presets, real MFU logging,
optional HF DiLoCo multi-account sync, cache/grow loader, and benchmark/probe modes.

## What is optimized (exact math preserved)

`fastpath.py` implements the exact all-token packed fast path (verified on CPU against
`exp6_text_xattn.loss_fn`: fp32 delta ~5e-7, bf16 delta 1.2e-3 from bf16 residual):
- prefix (CLS + codes scales 1..32, 1366 tokens) processed causal **once**;
- all query scales packed together, **descending** so scale64 (90% of attention pairs)
  uses a contiguous K/V slice (no large `torch.cat` copy);
- `xa.norm` uses native bf16 `_ln` (avoids autocast fp32 promotion and ~4.5 GB activations);
- no redundant full q/k/v `.contiguous()` copies (`contig=0`);
- post-reshape/autocast bf16 friendly residual stream (`bf16_res=1`);
- optional partial gradient checkpointing `--grad-ckpt K` (0 none, 1 all, K>=2 first K layers);
- fused AdamW (`--optim adamw_fused`, faster than bitsandbytes AdamW8bit at >=44GB VRAM);
- **fused Triton clip+AdamW** (`fused_clip_adamw.py`, default when `--fused-clip 1`): computes exact total norm via `_foreach_norm` and multiplies grads by clip coef inside the AdamW kernel registers, removing the separate 8.2GB `_foreach_mul_` pass; GPU parity states bit-identical/params 7.5e-9; saves ~4-5ms/step on A100 400W (full step 1.3645→1.3605s);
- split/cat autograd layout in `_layer_fast` (replaces many full-size slice_backward zero+scatter ops with split/cat backward; CPU parity exact; GPU eager verified; enables further savings);
- optional per-shape cuDNN SDPA for large Q on Hopper (`--sdpa-dispatch cudnn_large`);
- `torch.compile` (`default`, `max-autotune-no-cudagraphs`, or **`triton-gemm`** = GEMM-only Triton autotune with fused GELU epilogue) with protected warmup/fallback;
- no per-step GPU sync in the training loop; logging only every `--log-every`.

## Measured results (19 Dec 2026, synthetic benchmark unless noted)

| GPU | peak bf16 TF (nominal) | config | step/s | samp/s | legacy MFU* | fast3 MFU** | sustained raw GEMM*** |
|---|---:|---|---:|---:|---:|---:|---:|
| **A100 80GB SXM4 (400W)** | 312.0 | **bs5 accum1 gc0 fused-clip max-autotune-no-cudagraphs (cached)** | 0.735 | 3.675 | **60.61%** | **57.59%** | ~270 TF/s scaled; 300W card 240.7 |
| A100 80GB SXM4 (400W) | 312.0 | bs5 max-auto baseline cached reruns (2x) | 0.732-0.734 | 3.664-3.672 | **60.43-60.56%** | **57.42-57.55%** | — |
| A100 80GB SXM4 (400W) | 312.0 | bs5 max-auto single run post-compile | 0.724 | 3.621 | 59.7% | 56.7% | transient clock/cache variance |
| A100 80GB SXM4 (400W) | 312.0 | bs4 accum1 gc0 fused max-autotune-no-cudagraphs | 0.898 | 3.592 | **59.2%** | **56.3%** | — |
| A100 80GB SXM4 (400W) | 312.0 | bs4 accum1 gc0 fused compile default | 0.881 | 3.522 | **58.1%** | **55.2%** | — |
| A100 80GB PCIe (300W) | 312.0 | bs4 accum1 gc0 fused compile default | 0.813 | 3.25 | **53.6%** | **50.9%** | 240.7 TF/s (77% nom) |
| A100 80GB PCIe (300W) | 312.0 | + compile max-autotune-no-cudagraphs | 0.832 | 3.33 | **54.9%** | **52.1%** | 240.7 TF/s |
| A100 80GB PCIe (torch2.16 max-auto) | 312.0 | same with torch 2.16.0+cu132 | 0.835 | 3.34 | **55.1%** | **52.4%** | 240.7 TF/s |
| **RTX 6000 Ada 48GB (300W)** | 181.8 | **bs2 accum2 gc0 fused-clip+split triton-gemm** | 0.622 | 2.486 | **70.29-70.37%** | **66.79-66.86%** | 112.3 TF/s (62% nom) |
| RTX 6000 Ada 48GB (300W) | 181.8 | default compile (ATen GEMM + standalone GELU) | 0.499 | 1.994 | 56.4-56.8% | 53.6-54.0% | — |
| RTX A6000 48GB (200W provider cap; Ampere) | 309.7 | bs2 accum2 gc0 fused-clip+split compile default | 0.349 | 1.397 | **23.2%** | **22.0%** | raw 8192^3 GEMM 68.0 TF/s |
| H100 80GB HBM3 (torch2.8) | 989.4 | bs4 accum1 gc0 fused flash | 1.843 | 7.37 | 38.3% | 36.4% | 714.4 TF/s (72% nom) |
| H100 80GB HBM3 (torch2.8) | 989.4 | + `--sdpa-dispatch cudnn_large` | 2.083 | 8.33 | **43.3%** | **41.2%** | 714.4 TF/s |
| RTX 4090 24GB (prior fast3 bench) | 165.2 | bs2 accum2 gc1 8bit compile default | — | 1.874 | 58.4% | — | not re-measured: Zillion closed; GridShare needs paid top-up/4090 offline |

\* `legacy MFU = 51.452 TFLOP/sample × samp/s / nominal_peak_TF × 100` (historical repo formula).
\** `fast3/fast4 actual FLOPs = 48.891 TFLOP/sample` (prefix once, KV once; 0.9502× legacy).
\*** raw `8192³` bf16 matmul sustained on the same GPU while monitoring clocks/power.

**Honest MFU ceiling (updated after triton-gemm):** RTX 6000 Ada 300W with
`--compile triton-gemm` now reaches **70.37% legacy / 66.86% fast3** (1.6088 s/step,
2.4863 samp/s; fused GELU fwd/bwd inside Triton GEMM templates), exceeding the 65%
nominal target — the earlier raw-GEMM 112.3 TF/s probe understated fused-template
throughput, so that "physically impossible on RTX 6000 Ada" claim is retracted. A100 300W
sustains 240.7 TF/s raw at 300W (1155 MHz) and reaches ~55%/52% with max-autotune; A100
SXM4 400W reaches **60.61% legacy / 57.59% fast3** (bs5 max-autotune + fused clip+AdamW);
H100 80GB raw GEMM 714.4 TF/s and ~43%/41% with cuDNN, realistic FA4 ceiling ~50-55%.
A100/H100 remain power/attention-bound and below 65% absent a much faster attention
kernel or unthrottled hardware.

**T4 16GB is excluded**: sm_75 has no bf16 tensor cores and no Flash/cuDNN SDPA; 1B bf16
training does not fit 14.56 GiB; it is only usable as an fp16 mechanics/parity harness.
**GridShare 4090** was unavailable for tests (1h reservation needs Rs48, balance
Rs24.99); **Zillion** tokens are 401 invalid.

## Usage

```bash
# install deps (torch 2.14.1+cu130 recommended; torch>=2.4 supports the ops used)
pip install numpy requests huggingface_hub==0.26.5 hf_xet
# optional: pip install bitsandbytes  (only for --optim adamw8bit)

# 1) synthetic benchmark (no dataset/cache needed)
python -m train.ncm_universal.train bench --model 1b --synthetic 1 \
  --steps 50 --compile default --optim adamw_fused --bs 4 --accum 1 --grad-ckpt 0 --contig 0 --sdpa flash
# A100 max MFU:  --compile max-autotune-no-cudagraphs --bs 5 (80GB fits ~76GB; compile ~4-7 min; cached)
# H100:          --sdpa-dispatch cudnn_large
# RTX 6000 Ada: --bs 2 --accum 2 --compile triton-gemm (Inductor GEMM-only Triton autotune+fused GELU; 70.3% legacy/66.8% fast3)
# RTX 4090: use --bs 2 --accum 2 (24GB --grad-ckpt 1 --optim adamw8bit)

# 2) build streaming cache (CPU-friendly; pure requests, first slice ready in seconds)
HF_TOKEN=... python -m train.ncm_universal.cache_grow --repo jyrrj/ncm-codes-all-text \
  --prefix general --tag general --out cache --capacity 1540000 --grow-to-rows 1538762

# 3) train (auto preset by GPU; resume from checkpoint)
HF_TOKEN=... python -m train.ncm_universal.train train --model 1b \
  --data-dir cache --cache-tag general --short-frac 0.5 --text-drop 0.1 \
  --steps 384691 --resume-local ckpt.pt --save-dir ckpt --out xattn_1b_general.pt --no-hf 1

# 4) optional DiLoCo over HF (one rank per account; same --diloco-run, rank 0..N-1)
HF_TOKEN=... python -m train.ncm_universal.train train --model 1b ... \
  --diloco-run my_run --diloco-rank 0 --diloco-nranks 4 --diloco-local-steps 1000 --diloco-rounds 10

# 5) CPU parity/unit test
python train/ncm_universal/tests/test_cpu_parity.py
```

Notes:
- `--epochs F` adds `F × rows / (bs×accum)` steps from the current step.
- `--bench` uses block synthetic GPU batches and no checkpoints; training mode default
  `--no-hf 1` saves locally every `--save-every` steps; set `--no-hf 0` to upload to
  `--hf-repo ckpt/<out>` on save.
- `--sdpa-dispatch auto` selects `cudnn_large` on H100, `default` elsewhere.
- 1B presets require `tc_nl >= nl` (enforced). `--grad-ckpt K` partial checkpointing can
  trade small recompute for VRAM on 24/32GB cards.
- No credentials/hosts/secrets are stored in this package; pass `HF_TOKEN` via env.
