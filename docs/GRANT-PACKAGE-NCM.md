# NCM — Grant / Compute Application Package (2026-12) — FULL PROGRAM

> Honest-numbers material for the **whole** NCM program (image + video + text), not just
> the image demo. Measured vs projected is labelled. Repo: https://github.com/NCM-AI/ncm ·
> HF: https://huggingface.co/jyrrj · Technical doc: `docs/KNOWLEDGE-2026-12-07.md`.

## 1. One-paragraph summary
NCM (Non-autoregressive Coarse-to-fine Modeling) is an open research program on **parallel
generation**. Instead of producing one token/pixel/diffusion step at a time, NCM predicts a
**multiscale hierarchy in a few parallel passes** — e.g. a 1024px image in ~6–7 forwards
(1×1→…→G×G) instead of thousands of autoregressive steps or 20–50 diffusion steps. We have
built and measured the mechanism across **image, video and text**, with open code, datasets,
benchmarks and honest negative results. The missing piece is compute to prove **quality at
scale**. We request GPU/TPU capacity for a staged scale-up.

## 2. The thesis (one sentence)
Sequential depth is the cost center of generative AI; replacing `O(N)` serial steps with
`O(#scales)` parallel passes can cut inference cost by orders of magnitude — **if** quality
survives at scale. NCM is the open test of that thesis.

## 3. What is already built and open
- **Image**: multiscale residual VQ tokenizer + parallel prefix-LM (`ParGen`), 256/512/1024px;
  fused/SDPA/inference paths; strong residual decoder (L1≈0.05); 512px landscape model
  (155k steps) + aligned 125.7k dataset (codes + caption tokens).
- **Video**: 3D latent variant of the same recipe.
- **Text**: masked discrete-diffusion LM (124.8M, GPT-2-size) trained on 2.26B FineWeb-Edu
  tokens; skills SFT (JSON/tool calling); lost-in-the-middle analysis.
- **Engineering**: checkpoint/resume on preemption; CUDA graphs + bf16; `torch.compile`;
  **JAX/TPU port** (numeric parity ~1e-5); **ROCm/MI300X** path (2.16–2.57× vs RTX measured).
- **Benchmarks/economics**: reproducible scripts (`evaluation/econ_scale.py`) and a 79-source
  dataset catalog (14.6M-image plan for a 4B model).

## 4. Measured results (label = what was actually compared)
| Area | Result | Honest scope |
|---|---|---|
| Image 1024px | **217×** vs the **same model decoded token-by-token** (2.487 s → 0.0115 s) | mechanism comparison, not production |
| Image e2e | **~78×** (parallel + VQ decode fp16, ~32 ms) | measured on MI300X, batch 1 |
| Image quality | CE **1.24 vs 1.96** (AR); fine scale **85.4% vs 75.7%** | teacher-forced, 6k fine-tune |
| Image 512px scene | **0.464 top-1** vs **0.496** real-image ceiling (chance 0.143) | 40 samples/class, 207M/125.7k |
| Video | **~1.7M frames/s** | mechanism |
| Text (DLM 124.8M) | 18.1 tok/param; **JSON 23%**, tool call 2% after SFT; **1.62×** vs GPT-2 (B=16), **20×** (B=1) | **not fluent** at this scale; bpt 65.7% worse than GPT-2 |
| Text speed (MI300X) | **18.3k tok/s** (1024 tok), 96k-step 94M run | throughput |
| Train speed | **2.3× measured** (implementation); **5× only via D16 architecture** (projected 3.5–4.8×) | do not conflate |
| AMD MI300X (bf16) | **1.38× vs MI300X bf16 baseline; 1.85× vs RTX PRO 6000** (17.0 vs 9.2 samples/s) | measured; kernel floor |
| AMD FP8 audit | GEMMs **1.47–1.78×**, but **no FP8 attention kernels for gfx942**; full-model FP8 **0.54×** (slower, scaling overhead) | measured; FP8 not viable here |
| Roofline (7-pass xattn, seq 5461) | **MFU 13.6%**; step = 39% attention + 20% GEMM + 41% LN/copies; **750 W cap** (energy-bound) | measured; explains ceiling |
| Economics (projected) | **−96% to −99.8%** cost at production scale | extrapolation with stated assumptions |
| TPU | JAX port, parity **~1e-5** | port validated |

## 5. Honest limits (published, not hidden)
- **217× is a best-case mechanism number** (parallel vs full AR), not end-to-end production.
- **4.49×/5.22× are implementation** (CUDA graphs + bf16, launch-bound), not architecture.
- **NCM chat is a toy** at current scale: a 4B Qwen beats it on quality, streaming and useful
  tok/s (measured on a T4). NCM's structural advantage is **long parallel sequences**, not
  short chat latency.
- **Free generation is soft**; VQ upscale is **worse than bicubic** (measured negative).
- **Text is not fluent** at 12.5 tokens/param; scale is the open question.
- A dataset **text↔code misalignment** was found and fixed (true-caption cosine 0.1736 vs
  shuffled 0.1729) — it had capped text adherence at ~0.23.
- **AMD FP8 study (negative, measured):** on gfx942 there are **no FP8 attention kernels**;
  full-model FP8 was **slower** (0.54×). The 7-pass prefix-LM is **attention/energy-bound**
  (MFU 13.6% at the 750 W cap), so extra FP8 FLOPs do not translate end-to-end. This is a
  **roofline result**, not a missing optimization: 2.5× would require fewer tokens (D16).

## 6. Compute request (staged; estimates labelled)
**Entry (recommended):** 4×H100 80GB for ~200 h (~$1.5–2.5k credits) → sharp, general 512px
image model.
**Full milestone (~2,700 GPU-hours, A100-80 equivalent):**
| Workload | GPU-h |
|---|---|
| Image 512px sharp/general (150–400M, 100k–300k imgs) | 250 |
| Video 3D latents | 1,200 |
| Text fluency (10–20× tokens, 1/t weighting, self-conditioning, GPT-2 distillation) | 500 |
| Ablations / evals / dev buffer | 250 |
| **Total** | **~2,200 → ask ~2,700** |

Alternative: 8×H100 for 14 days, or 16×A100-80 for 7 days. TPU v5e-8 is a strong fit (dense,
static shapes; JAX port exists). Deliverables: open checkpoints, reproducible benchmarks,
technical report, public demo.

## 7. Why it matters for the open ecosystem
Inference is the cost center of generative AI. A method that generates 1024px images ~100×
faster while matching quality would make open high-resolution image/video generation viable on
modest hardware — especially for independent researchers in regions where GPUs are
unaffordable (Brazil: a high-end GPU costs months of income). NCM is fully open and reproduces
its numbers.

## 8. Open-source / licensing
Code public (MIT for the research code; demo CC BY-NC 4.0). Data from permissive sources
(CC-BY/CC0/MIT/PD/CDLA). We will release scaled checkpoints, eval scripts and a technical
report; can dual-license research code under Apache-2.0 on request.

## 9. Applicant
**Miguel Solano**, independent researcher (Brazil). Adult; no university, no company.
GitHub NCM-AI/ncm · HF jyrrj · demo Space jyrrj/ncm (GPU temporarily restricted).
Contact on request (kept out of the public repo).

## 10. Reusable blurbs
**Short (≤80 words):** "NCM is an open, parallel coarse-to-fine generative model for image,
video and text. It replaces sequential AR/diffusion steps with a few parallel passes over a
multiscale code hierarchy — measured **217×** faster 1024px generation vs the same model
decoded token-by-token, with open code and honest limits. We request GPU/TPU hours to prove
quality at scale (image 512px, video 3D latents, text fluency)."

**Long:** sections 1–6.

## 11. Per-program ask
- **Lambda / CloudRift / HF / AMD** (credits): entry 512px image run + demo hosting.
- **fal / Hanzo / TRC** (H100/TPU): the 2,700 GPU-h milestone.
- **EA TAI / Iliad** (cash): GPU rental for the milestone + part-time engineer.
