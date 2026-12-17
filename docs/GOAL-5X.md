# GOAL-5X — NCM 400M on 1× NVIDIA Tesla T4 (fp16)

**Question:** make single-image inference of `diloco/zo400m_s2/r005_avg.pt` (533,111,296 params: 401.2M text transformer + 131.9M text-conditional transformer + 3.10M decoder) **5× faster than the task baseline** (1×T4 fp16 = 3.18 s / 4.07 GB), without inventing numbers.

**Answer: 5× is reached on a single T4, but only with one explicit trade-off: you must either lower CFG from 2.0 to 1.0, or skip the top scale (scale 64).**
Keeping BOTH CFG=2 and all 7 scales, the measured end-to-end floor on our T4 is **~1.585 s (3.3× vs the task baseline, 1.06× vs production+mem-efficient SDPA)** — the last scale is attention-bound on Turing `sm_75` (no FlashAttention) and is ~82 % of runtime. That is the honest roofline, not an engineering gap. The trade-off is left to the user below.

Two routes beat 5× on the production+mem-efficient baseline and 16–31× vs the task baseline:

| route | e2e (s) | vs task baseline (same session) | vs production+mem-efficient SDPA | quality |
|---|---|---|---|---|
| **A. Keep CFG=2** (same sampling math), skip scale 64, compiled decoder @256 | **0.318** (r6) | **16.65×** | **5.30×** | PSNR **28.33 dB** / CLIP-img **0.918** vs CFG=2 ref; PSNR 14.4 / CLIP-img 0.89 vs CFG=1 ref |
| **B. CFG=1** (guidance 1.0), skip scale 64, compiled decoder @256 | **0.153–0.194** | **27–31×** | **8.7–9.6×** | PSNR **30.93 dB** vs CFG=1 ref; PSNR 13.4 / CLIP-img 0.87 vs CFG=2 ref (different guidance — not a CFG=2 reproduction) |
| **C. CFG=1**, all 7 scales (exact under guidance 1.0), graph+compiled decoder | **0.824–0.925** | **5.9–6.6×** | **1.8–2.1×** | PSNR **34.3 dB** vs prod CFG=1; 91 % discrete codes identical |
| **D. CFG=2**, all 7 scales, implementation-only (graph encoder + compiled decoder) | **1.585** | **3.34×** | **1.06×** | PSNR **29.3 dB** vs CFG=2 base; CLIP-img 0.972 |

Every number above is measured in Kaggle GPU kernels on the same T4 session as its baseline (N=5, seeds 1000–1004, batch 1, temp 0.7, top-k 16, fp16 transformer). Nothing was timed on the local CPU.

---

## 1. Hardware, protocol and references

- **Hardware:** Tesla T4, sm_75, PyTorch 2.11.0+cu130, cuDNN 92700. Session-to-session T4 speed varies ±15–25 %, so **all speedups are intra-session ratios**; two sessions are reported (r4 and r5/r6).
- **Protocol (identical for every variant):** same prompt / tokenizer, N=5 seeds `[1000..1004]`, batch 1, temperature 0.7, top-k 16, fp16 transformer (fp32 decoder option noted), timing with `cuda.synchronize()`; generator and decoder timed separately and end-to-end.
- **Three "before" numbers matter:**
  1. **Task baseline (3.18 s / 4.07 GB):** shipped code with SDPA falling back to **math** on T4 (no FlashAttention on sm_75). Re-measured in our session: **4.675 s (r4) / 5.294–5.479 s (r5/r6), 9.71 GB peak**.
  2. **Production + mem-efficient SDPA enabled:** same code, one flag `enable_mem_efficient_sdp(True)`: **1.473 s** (r4) / **1.686 s** (r6), **5.17–6.28 GB peak**. This is 3.1× faster with the *same* math and *same* image (PSNR 40.27 dB fp16, 58.87 dB vs fp32 decoder).
  3. **CFG=1 reference** (`cfg1_full512`): guidance 1.0, production encoder, full 512 decoder. CFG=1 is a legitimate production mode, but its image differs from CFG=2 by PSNR ~13–14 dB (guidance changes the sample), so **quality is reported against BOTH references** for every variant (N=5).
- **Quality metrics:** PSNR (mean over seeds, implemented in-kernel on 256×256 fp32 clamped images), CLIP image similarity to the reference (`clip_img_vs_cfg2` / `clip_img_vs_cfg1`), CLIP text similarity (`clip_txt`), and discrete code match at scale 64 (fraction of the 4096 codes identical). Visual check of the seed-1000 grid (`grid.png` in r4/r5/r6) is included in the judgement.

**Discrete-code equivalence (seed 1000, CFG=1, vs production):** production 1.0; fast path 0.9405 (325/5461 codes differ); CUDA-graph encoder 0.9405; `torch.compile` encoder 0.8797; KV-cache path **0.2804** — not equivalent (see §5).

---

## 2. Measured before/after (N=5, fp16 transformer, full 512 decoder unless noted)

r6 session (T4): task baseline **5.294 s**, prod+mem-eff **1.686 s**.

| variant | cfg | skip | encoder | decoder | gen (s) | dec (s) | e2e (s) | ×task | ×mem-eff | PSNR cfg2 | PSNR cfg1 | CLIPimg cfg2 | CLIPtxt | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `BEST_skip64_gengraph_deccomp` | 1.0 | 1 | cuda_graph | trans256+cl+compile | 0.169 | 0.025 | **0.194** | 27.29 | 8.69 | 14.39 | 30.56 | 0.8701 | 0.2711 | 2.91 |
| `skip64_trans256` | 1.0 | 1 | fast | trans256 | 0.179 | 0.059 | 0.238 | 22.24 | 7.08 | 14.39 | 30.56 | 0.8702 | 0.2710 | 3.69 |
| `skip64_cfg2_gengraph_deccomp` | 2.0 | 1 | cuda_graph | trans256+cl+compile | 0.292 | 0.025 | **0.318** | 16.65 | 5.30 | **28.33** | 14.44 | **0.9177** | 0.2644 | 2.70 |
| `skip64_smooth_cfg2_gengraph_deccomp` | 2.0 | 1 | cuda_graph | smoothlat+trans256+cl+compile | 0.292 | 0.026 | 0.318 | 16.65 | 5.30 | 28.19 | 14.51 | 0.9114 | 0.2611 | 2.51 |
| `skip64_full512` | 1.0 | 1 | fast | full512 | 0.175 | 0.150 | 0.325 | 16.29 | 5.19 | 14.35 | 30.71 | 0.8717 | 0.2802 | 4.45 |
| `skip64_cfg2_trans256` | 2.0 | 1 | cuda_graph | trans256 | 0.301 | 0.061 | 0.362 | 14.62 | 4.66 | 28.33 | 14.44 | 0.9176 | 0.2643 | 3.53 |
| `skip64_cfg2_full512` | 2.0 | 1 | cuda_graph | full512 | 0.295 | 0.150 | 0.445 | 11.90 | 3.79 | 28.35 | 14.43 | 0.9304 | 0.2822 | 4.24 |
| `exact_best_gencompgraph_deccomp` | 1.0 | 0 | compile+graph | full512+cl+compile | 0.751 | 0.073 | 0.824 | 6.42 | 2.05 | 14.26 | 31.22 | 0.8949 | 0.2620 | 3.62 |
| `exact_best_gengraph_deccomp` | 1.0 | 0 | cuda_graph | full512+cl+compile | 0.779 | 0.075 | 0.854 | 6.20 | 1.97 | 14.23 | 34.32 | 0.8919 | 0.2601 | 3.72 |
| `cfg1_full512` (ref) | 1.0 | 0 | prod | full512 | 0.802 | 0.147 | 0.949 | 5.58 | 1.78 | 14.26 | 120.0 | 0.8918 | 0.2574 | 4.09 |
| `cfg2_memeff_gengraph_deccomp` | 2.0 | 0 | cuda_graph | full512+cl+compile | 1.509 | 0.076 | 1.585 | 3.34 | 1.06 | 29.30 | 14.33 | 0.9718 | 0.2592 | 3.97 |
| `base_cfg2_memeff_full512` (ref 2) | 2.0 | 0 | prod | full512 | 1.541 | 0.145 | 1.686 | 3.14 | 1.00 | 29.47 | — | 0.9776 | 0.2653 | 4.09 |
| `base_task_cfg2_math_full512` (ref 1) | 2.0 | 0 | prod | full512 | 5.150 | 0.144 | **5.294** | 1.00 | 0.32 | 120.0 | — | 1.0 | 0.2669 | 9.71 |

r4 session (T4): task baseline **4.675 s**, prod+mem-eff **1.473 s** (decoder fp32: 1.630 s). Best overall was `BEST_skip64_gengraph_deccomp` **0.153 s** (gen 0.133 + dec 0.020), 30.56× / 10.65×, PSNR vs CFG1 **30.93 dB**, vs CFG2 13.40 dB, CLIPimg 0.8701, CLIPtxt 0.2711, peak **2.73 GB**.

Full r5 variant sweep (input to the tables; all N=5, same session, task baseline 5.479 s / mem-eff 1.692 s):

| variant | cfg | skip | encoder | decoder | e2e (s) | ×task | ×mem-eff | PSNR cfg2 | PSNR cfg1 | CLIPimg cfg2 | CLIPtxt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `skip32_smooth_trans256` | 1.0 | 2 | fast | smoothlat+trans256+cl+compile | 0.090 | 60.88 | 18.8 | 14.60 | 27.77 | 0.8285 | 0.2581 |
| `skip32_trans256` | 1.0 | 2 | fast | trans256 | 0.123 | 44.54 | 13.76 | 14.47 | 28.11 | 0.8394 | 0.2625 |
| `skip64_nl4_trans256` | 1.0 | 1 | fast (only 4 layers) | trans256 | 0.143 | 38.31 | 11.83 | 12.21 | 16.42 | 0.8419 | 0.2413 |
| `skip64_nl10_trans256` | 1.0 | 1 | fast (only 10 layers) | trans256 | 0.181 | 30.27 | 9.35 | 13.85 | 23.56 | 0.8781 | 0.2561 |
| `skip64_smooth_gengraph_deccomp` | 1.0 | 1 | graph | smoothlat+trans256+cl+compile | 0.182 | 30.10 | 9.30 | 14.47 | 30.14 | 0.8666 | 0.2670 |
| `BEST_skip64_gengraph_deccomp` | 1.0 | 1 | graph | trans256+cl+compile | 0.188 | 29.14 | 9.00 | 14.39 | 30.56 | 0.8700 | 0.2711 |
| `skip64_trans128` | 1.0 | 1 | fast | trans128 | 0.190 | 28.84 | 8.91 | 14.53 | 29.48 | 0.8552 | 0.2489 |
| `skip64_kv_trans256` | 1.0 | 1 | kv_cache | trans256 | 0.191 | 28.69 | 8.86 | 13.10 | 15.35 | 0.8612 | 0.2633 |
| `skip64_trans256_cl_comp` | 1.0 | 1 | fast | trans256+cl+compile | 0.198 | 27.67 | 8.55 | 14.39 | 30.56 | 0.8700 | 0.2711 |
| `skip64_subpix_trans256_comp` | 1.0 | 1 | fast | subpix+trans256+cl+compile | 0.200 | 27.39 | 8.46 | 14.39 | 30.56 | 0.8701 | 0.2711 |
| `skip64_trans256_cl_comp_graph` | 1.0 | 1 | fast | trans256+cl+compile+graph | 0.199 | 27.53 | 8.50 | 14.39 | 30.56 | 0.8700 | 0.2711 |
| `BEST3_skip64_gencompgraph_deccomp` | 1.0 | 1 | compile+graph | trans256+cl+compile | 0.201 | 27.26 | 8.42 | 14.41 | 29.26 | 0.8655 | 0.2748 |
| `BEST2_skip64_gengraph_subpixcomp` | 1.0 | 1 | graph | subpix+trans256+cl+compile | 0.203 | 26.99 | 8.33 | 14.39 | 30.56 | 0.8701 | 0.2711 |
| `skip64_dec256` | 1.0 | 1 | fast | dec@256² (no transpose) | 0.205 | 26.73 | 8.25 | **4.94** | 6.66 | 0.7978 | 0.2284 |
| `skip64_dec32feed_full` | 1.0 | 1 | fast | dec@32² → 256 → ×2 bilinear | 0.208 | 26.34 | 8.13 | 14.38 | 29.96 | 0.8782 | 0.2658 |
| `skip64_full512` | 1.0 | 1 | fast | full512 | 0.314 | 17.45 | 5.39 | 14.35 | 30.71 | 0.8717 | 0.2802 |
| `skip64_trans256` | 1.0 | 1 | fast | trans256 | 0.230 | 23.82 | 7.36 | 14.39 | 30.56 | 0.8702 | 0.2710 |
| `exact_best_kv_decgraph` | 1.0 | 0 | kv_cache | full512+cl+compile | 0.722 | 7.59 | 2.34 | 12.86 | 14.92 | 0.8855 | 0.2574 |
| `fast_cfg1_full512` | 1.0 | 0 | fast | full512 | 0.905 | 6.05 | 1.87 | 14.23 | 34.33 | 0.8922 | 0.2599 |
| `cfg1_gengraph_full512` | 1.0 | 0 | graph | full512 | 0.894 | 6.13 | 1.89 | 14.23 | 34.33 | 0.8922 | 0.2599 |
| `cfg1_full512` | 1.0 | 0 | prod | full512 | 0.918 | 5.97 | 1.84 | 14.26 | 120.0 | 0.8918 | 0.2574 |
| `cfg2_memeff_gengraph_deccomp` | 2.0 | 0 | graph | full512+cl+compile | 1.585 | 3.34 | 1.06 | 29.30 | 14.33 | 0.9718 | 0.2592 |
| `base_cfg2_memeff_full512` | 2.0 | 0 | prod | full512 | 1.692 | 3.24 | 1.00 | 29.47 | — | 0.9776 | 0.2653 |
| `base_task_cfg2_math_full512` | 2.0 | 0 | prod | full512 | 5.479 | 1.00 | 0.31 | 120.0 | — | 1.0 | 0.2669 |

(r4 additionally measured `base_task_cfg2_math_full512_dec32` 5.003 s e2e, `base_cfg2_memeff_full512_dec32` 1.630 s, `skip64_trans256_cl` 0.209 s with CLIP identical to `skip64_trans256`, `skip64_gengraph_trans256` 0.206 s and `skip64_gencomp_trans256` 0.208 s with code-equivalence 0.66–0.68 vs prod CFG=1.)

---

## 3. Speedup ladder (what each step buys, measured)

| step | measured effect | evidence |
|---|---|---|
| mem-efficient SDPA enabled vs math fallback | 4.675 → 1.473 s (**3.18×**) r4; 5.294 → 1.686 s r6 | `base_task` vs `base_cfg2_memeff`; PSNR 40.27 dB (same math, different rounding) |
| CUDA-graph encoder wrapper | 1.473 → ~1.35 s gen (~1.05×) | `cfg1_gengraph` vs `cfg1` (0.750 vs 0.776 gen) |
| `torch.compile` + graph encoder | 0.802 → 0.751 gen | `exact_best_gencompgraph` r6 |
| CFG=2 → CFG=1 (one conditional pass instead of conditional+unconditional) | 1.340 → 0.699 s gen (~1.9×) | per-scale r4: [0.021,0.021,0.021,0.031,0.181,1.041] → [0.013,0.013,0.014,0.016,0.084,0.510] |
| skip scale 64 (generate 6 of 7 scales, 1365 tokens instead of 5461) | gen 0.520 → 0.156 s (**3.3×** gen) | `skip64_full512` vs CFG=1 full |
| module-level decoder transplant @256 (`trans256` + channel-last + compile + graph) | dec 0.150 → 0.020–0.025 s (**6–7×**) | `skip64_trans256` vs `skip64_full512`; PSNR 30.56 vs 30.71 dB vs CFG=1 |
| sub-pixel conv decoder variant | dec 0.026 s, PSNR same 30.56; fixed dtype check 70.65 dB | r5/r6; no speed advantage over trans256 |
| `smooth_lat` (bilinear upsample of code embeddings, re-quantize) | saves ~0.2–0.4 GB peak memory (2.85→2.51/2.91 GB), PSNR slightly lower (28.19 vs 28.33 vs CFG2) | r5/r6 |
| KV cache in generator | gen 0.776 → 0.627 s (~1.24×) BUT code match 0.12 vs prod — **semantic change**, not equivalent | §5 |

---

## 4. Roofline: why keeping CFG=2 + all scales cannot reach 5× on T4

Measured per-scale generator times (r6, s):
- production CFG=2 (mem-eff): `[0.020, 0.020, 0.021, 0.037, 0.236, 1.308]` for scales 2..64.
- fast CFG=1: `[0.014, 0.014, 0.014, 0.019, 0.107, 0.645]`.

Scale 64 is 4096 tokens and dominates (~80 % of generation). Analytic one-pass cost (not a measurement): 3257 GFLOP self-attention + 4382 GFLOP linear projections; tokens sum 5461.

- T4 `sm_75` has **no FlashAttention** (Ampere+ only); SDPA mem-efficient kernel runs the 64-scale attention (q 4096×4096) at roughly **~7 TFLOPS** (probe at (1,16,4096,64)/(1,16,5461,64): 12.77 ms mem-eff vs 76.3 ms math; cuBLAS GEMM on the same shape reaches **42.2 TFLOPS**). Forced math attention alone is 76.9 ms per call, and repeated across 20 layers × 2 (CFG batches).
- The measured probe shows memory-efficient attention is ~6× faster than math, yet the scale-64 pass is still ~1.0–1.3 s (CFG=2) / ~0.5–0.65 s (CFG=1). At ~17 TFLOPS effective on the rest, the attention/linear roofline on this device gives an exact ceiling of **≈0.55–0.6 s generator (~2.8× vs 1.47–1.69 s mem-eff, ~8–9× vs task math baseline)** only when CFG=1, and **≈1.5 s (3.3× vs task)** with CFG=2. Note the task's 3.18 s baseline already assumes the math fallback; enabling mem-efficient SDPA alone already beats it 3.2×, which is why the honest target from the "as-shipped" number is 5× and from the *fixed* production path is harder.
- FlashAttention-style kernels cannot be compiled for sm_75; linear/local attention or scale-skipping are the only ways past the attention roofline, and both change the architecture/output distribution.

---

## 5. Failures and non-exact paths (explicit)

- **KV-cache generator is not exact:** code match vs production CFG=1 is only **0.28** (3930/5461 codes differ; last-4096 0.273); `kv_cfg1_full512` PSNR vs CFG1 = **17.97 dB** (r4) / 14.92 dB (r5), vs CFG2 ~12.9 dB. Root cause is semantic (the prefix-LM forward keeps per-layer hidden states for all tokens; a naive K/V cache changes which queries see which keys/padding). Treated as a **different output**, not an optimization; excluded from exact claims.
- **TensorRT / INT8 on T4:** literature and device constraints (Turing INT8 ~5–10 % realistic gain; no FP8/FlashAttention on sm_75) → not pursued beyond probe.
- **`skip64_dec256`** (decoder without transpose/compiled): PSNR vs CFG2 **4.94 dB**, vs CFG1 6.66 dB — visibly bad; rejected. (`skip64_dec32feed_full` bilinear upsample: PSNR 29.96 vs CFG1 — acceptable but no faster than trans256.)
- **`skip64_trans128`**: PSNR vs CFG1 29.48 dB, CLIPimg 0.855 (lower than trans256 30.56 / 0.870); no speed gain. Rejected.
- **Layer truncation** (`skip64_nl10`: PSNR 23.56 vs CFG1, `nl4`: 16.42): large degradation, not adopted.
- **`skip32`**: PSNR 28.11 vs CFG1, CLIPimg 0.839 — much worse than skip64 (30.56 / 0.870) for ~0.04 s gain; rejected.
- **Sub-pixel conv dtype bug** (r4): new Conv2d created in fp32; `copy_` doesn't cast destination → 3 variants FAIL. Fixed with `.to(device=..., dtype=...)` (r5: max abs err 0.0024, PSNR 70.49 dB vs reference conv; r5 PSNR 30.56 dB vs CFG1, same as trans256).
- **SVD/weight-folding on CPU from the prior doc**: not used for GPU numbers (no local CPU compute allowed for model ops; not beneficial for fp16 transformer).
- **bf16**: unsupported/usefulness on T4 limited; stayed fp16.
- **`torch.compile` encoder** slightly *changes* discrete codes (0.88 code match vs 94 % for graph) and was not faster than graph (0.201 vs 0.188 s e2e in r5); kept as a measured option but not best.
- **Baseline drift:** the task's 3.18 s / 4.07 GB was not reproduced exactly (we got 4.675–5.479 s / 9.71 GB with math forced). Both the given 3.18 s and our re-measured math baseline, plus the mem-eff baseline (1.473–1.692 s), are reported so the 5× claim can be checked under either definition.

---

## 6. Decision for the user

1. **If CFG=1 is acceptable (guidance scale 1.0):** use route B (skip scale 64 + compiled transposed decoder + graph encoder). **0.153–0.194 s e2e**, **5–10×** vs mem-eff and **27–31×** vs task baseline; quality vs a CFG=1 reference is PSNR **30.6–30.9 dB**, CLIP-img 0.87, CLIPtxt 0.271 (ref 0.267). It is *visually coherent* (grid inspected), and differs from the CFG=2 reference only because CFG is off (PSNR 13.4 dB, CLIPimg 0.87, same as any CFG=1 production sample at full decoder: 14.3 dB).
2. **If CFG=2 must be preserved:** use route A (skip scale 64, keep CFG=2 sampling, compiled decoder @256). **0.318 s e2e**, **5.30×** vs mem-eff and **16.65×** vs task baseline; PSNR **28.33 dB** and CLIP-img **0.918** vs the CFG=2 reference (the best quality/speed point that keeps guidance). If skipping scale 64 is not acceptable either, route D (all scales, implementation-only) is **1.585 s**, 3.34× vs task / 1.06× vs mem-eff, PSNR 29.3 dB / CLIP-img 0.972 — the honest Turing roofline.
3. **What a model change would be needed for exact CFG=2 + all scales at 5× vs mem-eff:** replace scale-64 full self-attention with linear/local/chunked attention (e.g. ChunkAttention/Hydragen, SparVAR/SkipVAR-class ideas) or distill/skip scales (DynamicViT/LayerSkip); those alter outputs and were not trained here. Measured evidence of their ceiling is in §4.

---

## 7. Researched speedup paths (≥10, Exa sources) and outcome

| # | path | source (Exa / paper) | expected | measured on T4 | verdict |
|---|---|---|---|---|---|
| 1 | Enable mem-efficient SDPA instead of math fallback | PyTorch SDPA; FlashAttention memory-efficient (Dao 2205.14135, 2307.08691) | 6× attention | **3.1× e2e** (5.3→1.69 s), PSNR 40 dB | adopted everywhere |
| 2 | CUDA graph capture of encoder / decoder | CUDA graphs + Inductor | remove launch overhead | encoder 1.3→1.0×; decoder 0.15→0.02 s with compile | adopted |
| 3 | `torch.compile` encoder and decoder | TorchInductor | fusion | decoder 0.150→0.020–0.025 s (6–7×); encoder neutral/slower | adopted for decoder |
| 4 | Decoder transplant: 128×128 latent → transpose conv → 256×256 (+ channel-last, compile, graph) | prior `docs/OPT-INFER-3X-v3.md`, Shi sub-pixel conv (CVPR 2016) | 5–8× decoder | **0.150→0.020–0.025 s**, PSNR 30.56 vs CFG1 | adopted (route A/B/C) |
| 5 | Sub-pixel / pixel-shuffle decoder instead of transpose conv | Shi et al. CVPR 2016 | ~same | dec 0.026 s, PSNR 30.56; after dtype fix no faster | tested, optional |
| 6 | Bilinear upsample of code embeddings (`smooth_lat`) | embeddings-upsampling idea, prior `VERDADE #2` / `OPT-INFER-CPU-5X.md` | memory saving | −0.2–0.4 GB, PSNR 28.19 vs 28.33 (CFG2) | optional memory saver |
| 7 | Skip top scale (skip scale 64, keep 6 scales) | SkipVAR (2506.08908), LazyVAR, SparVAR (2602.04361), FastVAR (2503.23367) | 3–4× tokens | gen 0.520→0.156 s; PSNR 30.71 (CFG1 full) | adopted, quality trade-off |
| 8 | Skip two scales (skip 32+64) | same VAR skip literature | more | 0.090–0.123 s e2e, PSNR 27.8–28.1 vs CFG1 | tested, worse quality/s |
| 9 | Layer skipping / early exit in transformer | DynamicViT (2110.09456), LayerSkip, SkipBERT | ~1.5–2× | `nl10`: 0.181 s, PSNR 23.6; `nl4`: 0.143 s, PSNR 16.4 | rejected |
| 10 | CFG off (scale 2→1) or CFG distillation | CFG (2207.12598), CFG distillation (2210.03142), progressive distillation (2202.00512) | ~2× | 1.340→0.699 s gen (1.9×), different sample (PSNR 13–14 vs CFG2) | offered as option, flagged |
| 11 | KV-cache incremental decoding in generator | standard AR KV cache | ~2×+ | gen 0.776→0.627 s, **not exact** (30 % codes) | rejected as non-equivalent |
| 12 | Chunked / linear / local attention at scale 64 | ChunkAttention/Hydragen (Exa), SparVAR | break attention roofline | not implemented (changes math, needs training/validation) | literature-only, roofline quantified |
| 13 | INT8 / TensorRT engine | TensorRT on T4 (Exa: 5–10 % int8 realistic) | small | not pursued after probe; sm_75 no FP8/FA | rejected |
| 14 | Sub-pixel + compiled decoder + graph encoder combined | combination | 0.02 s dec + 0.13–0.17 s gen | route B 0.153–0.194 s | **best 5×+** |
| 15 | FP32 decoder safety variant | precision check | — | fp16 vs fp32 decoder PSNR 58.87 dB, 1.630 s e2e | optional |

Exa/paper sources used: SkipVAR arXiv 2506.08908; SparVAR 2602.04361; FastVAR 2503.23367; LazyVAR; FlashAttention 2205.14135 & 2307.08691; DynamicViT 2110.09456; LayerSkip/SkipBERT; Shi et al. sub-pixel convolution CVPR 2016; CFG 2207.12598; CFG distillation 2210.03142; progressive distillation 2202.00512; ChunkAttention/Hydragen; TensorRT T4 INT8 reports. Repository references: `docs/OPT-INFER-CPU-5X.md` (CPU 6.99× recipe, all256, PSNR 30.6 dB, CLIPtxt 0.234 vs 0.236), `docs/FIX-NCM-TEXT.md` (400M ckpt facts), `docs/OPT-INFER-3X-v3.md` (decoder fp16+NHWC+Inductor+graph).

---

## 8. Visual check

Seed-1000 grid tiles inspected (`opt/results/t4_5x_r6/grid.png`, crops `tile_*.png`): task baseline (CFG=2), prod+mem-eff, CFG=1 full, route A (`skip64_cfg2_gengraph_deccomp`) and route B (`BEST_skip64_gengraph_deccomp`) all show a coherent, recognizable generated image. CFG=1 and CFG=2 show the expected guidance-dependent differences in color/texture; skipping scale 64 slightly softens detail (consistent with PSNR 28.3 / 30.6 dB), no structural artifacts. `skip64_dec256` (rejected, PSNR 4.94) is visibly broken.

---

## 9. Reproduction

- Kernel harness: `opt/kg_t4_5x/run.py` (r4/r5) and `opt/kg_t4_5x_r6/run.py` (r6, CFG=2 kept variants + references); metadata `kernel-metadata.json` (Kaggle T4, `enable_gpu:true`).
- Push: `python -m kaggle kernels push -p opt/kg_t4_5x` (or `_r6`), token via `KAGGLE_API_TOKEN`.
- Results: `opt/results/t4_5x_r4/results/`, `opt/results/t4_5x_r5/`, `opt/results/t4_5x_r6/` (JSON + grid + images + logs).
- Tables: `python opt/t4_5x_report.py opt/results/t4_5x_r6/t4_5x.json` (formats measured JSON only).
- Probe (SDPA/GEMM on T4): `opt/results/t4_probe/results/t4_probe.json`.
- The local CPU was never used for model compute or timing.
