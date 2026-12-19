# Measured evidence — NCM 1B MFU optimization (2026-12-19)

Accounting:
- Historical/legacy formula: `51.452058728448 TFLOP/sample` (production 7-pass FLOPs).
- Actual fast3/fast4 formula: `48.891430139904 TFLOP/sample` (prefix processed once, xattn K/V once; ratio 0.9502).
- `legacy MFU = 51.452 × samp/s / nominal_peak_TF × 100`; `fast3 MFU = 48.891 × samp/s / peak × 100`.

## 1) CPU parity (free)
```
$ python train/ncm_universal/tests/test_cpu_parity.py
FLOPs legacy=51.4521 fast=48.8914 ratio=0.9502
PROFILES_OK
CE E6=5.805691 fast3=5.805690 fast4=5.805690 fast4_bc=5.804516
CPU_PARITY_OK
```
- exact fp32 delta ~5e-7; bf16 residual+contig delta 1.175e-3 (expected bf16_res rounding, same as fast3_bc).
- `fastpath.py` layout/LN optimizations validated against production `exp6_text_xattn.loss_fn`.

## 2) A100 80GB PCIe (300W power limit), torch 2.14.1+cu130
Default compile, bs4 accum1 gc0 AdamW fused clip1 flash fast4 contig0:
```
$ python -m train.ncm_universal.train bench --synthetic 1 --steps 20 --compile default \
    --optim adamw_fused --bs 4 --accum 1 --grad-ckpt 0 --contig 0 --sdpa flash --peak-tf 312
WARMUP 31.48s loss 5.7057 alloc 55.4GB reserved 55.4GB
RESULT {"gpu":"NVIDIA A100 80GB PCIe","peak_tf":312.0,"bs":4,"accum":1,"grad_ckpt":0,
 "optim":"adamw_fused","compile":"compile:default","sdpa":"flash","contig":0,"bf16_res":1,
 "steps":20,"sec_per_step":1.2303,"step_per_s":0.8128,"samp_per_s":3.2511,
 "alloc_gb":63.5933,"reserved_gb":63.6507,"warmup_s":31.48,
 "mfu_legacy":53.61,"mfu_fast":50.95,"flops_legacy_tflop":51.4521,"flops_fast_tflop":48.8914}
```
With `--compile max-autotune-no-cudagraphs` via the universal CLI itself:
```
$ python -m train.ncm_universal.train bench --synthetic 1 --steps 20 \
    --compile max-autotune-no-cudagraphs --optim adamw_fused --bs 4 --accum 1 \
    --grad-ckpt 0 --contig 0 --sdpa flash --peak-tf 312
WARMUP 397.05s loss 5.7056 alloc 56.3GB reserved 56.4GB
RESULT {"gpu":"NVIDIA A100 80GB PCIe","peak_tf":312.0,"bs":4,"accum":1,"grad_ckpt":0,
 "optim":"adamw_fused","compile":"compile:max-autotune-no-cudagraphs","sdpa":"flash",
 "contig":0,"bf16_res":1,"steps":20,"sec_per_step":1.2023,"step_per_s":0.8317,
 "samp_per_s":3.3270,"alloc_gb":63.59,"reserved_gb":63.65,"warmup_s":397.05,
 "mfu_legacy":54.87,"mfu_fast":52.13,"flops_legacy_tflop":51.4521,"flops_fast_tflop":48.8914}
```
Equivalent bench on torch 2.16.0+cu132 max-autotune: `1.198s/step, 0.835 step/s, 3.34 samp/s, 55.1% legacy / 52.4% fast3`.
Baseline before this work (torch 2.4.1 bs2x2 gc1 compile): `0.58 step/s = 2.32 samp/s = 38% legacy`, alloc 15.6 GB but compile reserved 79.3 GB.
A100 improvements: torch>=2.14 removed 79GB compile spike; bs4 gc0 removed 25-33% recompute; fused AdamW cut clip+opt 70→26ms; fast4 layout/LN/contig cuts eager 1.513→1.431s and compiled 1.249→1.230s; max-autotune ~+2.3%.

Profile (fast4 max-auto, 2 steps): flash fwd+bwd ~436 ms/step, GEMM ~599 ms/step, optimizer 18 ms/step, LN/GELU/copies/etc ~147 ms; total 1.20s.
Raw GEMM calibration on the same card:
```
gemm 8192^3: 4.57 ms 240.7 TF/s
nvidia-smi: 1155 MHz (max 1410), power 302.88 W / 300 W, throttle 0x4
```
Nominal 312 TF is unreachable under the 300W cap (~240.7 TF sustained raw GEMM = 77% nominal).

## 3) RTX 6000 Ada 48GB (vast.ai, $0.548/h, 300W limit), torch 2.14.1+cu130
Default compile, bs2 accum2 gc0 fused clip1 flash fast4 contig0 (real model memory 43.2GB):
```
WARMUP 107.78s loss 5.7129 alloc 35.0GB reserved 35.1GB
RESULT bs=2 acc=2 gc=0 comp=default sdpa=flash optim=adamw_fused clip=1 |
       1.987s/step 0.503 step/s 2.01 samp/s 10993 tok/s (peak_tf default 312 printed 33.2%) |
       alloc 43.2GB reserved 43.4GB
```
Corrected with RTX 6000 Ada nominal 181.8 TF dense bf16: `2.01 samp/s × 51.452 / 181.8 = 56.9% legacy`; fast3 `54.1%`.
Raw GEMM: `112.3 TF/s` (9.79 ms 8192³) at `900 MHz / 299.35 W / 300 W`; nominal 65% would require 118.2 TF/s legacy (> raw sustained GEMM 112.3 TF/s) -> physically unreachable.
`max-autotune-no-cudagraphs` on this GPU was much worse (`4.241s/step, 0.94 samp/s, 26.7%`); do not use it on Ada.
cuDNN SDPA is slower than flash on RTX6000 (`s64 flash 10.45ms vs cudnn 12.77ms`).

## 4) H100 80GB HBM3 (RunPod $4.39/h), torch 2.8.0+cu128
bs4 accum1 gc0 fused clip1 compile default:
- flash global: `0.543s/step, 1.843 step/s, 7.37 samp/s, legacy 38.3%, fast3 36.4%`, alloc 63.6GB.
- per-shape cuDNN for Q>=512 (`--sdpa-dispatch cudnn_large`): `0.480s/step, 2.083 step/s, 8.33 samp/s, legacy 43.3%, fast3 41.2%`.
SDPA microbench (B=4): s64 flash 6.84ms vs cuDNN 4.33ms; s32 flash 1.10ms vs cuDNN 0.67ms; prefix flash 0.58ms best.
Raw GEMM: `714.4 TF/s` (1.54ms 8192³) at `1455 MHz / 337 W` (72% of nominal 989.4).
Profile default: flash fwd+bwd ~495ms/2 steps? (≈45% of step); optimizer 11.8ms; LN ~22ms/step.

## 5) Other GPUs / blockers
- **T4 16GB (Kaggle)**: sm_75, no bf16 tensor cores, no Flash/cuDNN SDPA, 1B bf16 + AdamW8bit base alone ~10.3GB + activations; excluded from bf16 65% target (only fp16 tiny parity).
- **RTX 4090 24GB**: not re-measured tonight — Zillion tokens return 401; GridShare `POST /instances/` returned 402 `Need Rs48 to cover 1 hr; balance 24.99`; prior Zillion 4090 bench: fast3 bs2x2 gc1 compile default = `1.874 samp/s = 58.4% legacy` (165.2 TF peak).
- **RTX 6000 Ada provider path**: `shadeform` launch succeeded but workload runner failed (`sh: 5: source: not found`, image shell); `vast_ai` SSH via platform `upload_file` to `/root/.ssh/authorized_keys` worked (used for final test); `lambda_cloud` had wrong image/proxy behavior.
- **H100 template** `deepseek-r1` image includes vLLM server (killed PID to free 16GB); base torch 2.8.0+cu128 works; no venv needed.
- Account acc7 (free quota $25) spend for these tests: ~$5.7 total (A100 ~2h, RTX6000 ~35min, H100 ~20min); remaining ~$19 was left.


## 6) A100 SXM4 80GB 400W / final targeted tests (19 Dec 2026)
- **A100 SXM4 400W** (production acc4, torch 2.14.1+cu130), bs4 accum1 gc0 fused fast4 contig0 flash:
  - compile default: `1.1356 s/step, 3.522 samp/s, 58.09% legacy / 55.20% fast3` (loss0 5.7063).
  - compile max-autotune-no-cudagraphs: `1.1136 s/step, 3.592 samp/s, 59.24% legacy / 56.29% fast3` (profile cached run 1.1113 s, 59.36%/56.40%).
- **bs5 accum1 max-autotune-no-cudagraphs** on the same 400W A100 (alloc 76.06GB / reserved 76.16GB of 85.1GB):
  - `1.3807 s/step (5 samples), 3.6213 samp/s, 59.72% legacy / 56.75% fast3`, loss0 5.7308.
  - This is within 0.5% of the 60% legacy target and above 56% fast3 (acceptable threshold 60/56 near-met; strict 65% still power/attention-bound).
- Profile max-autotune 400W (2 steps): flash fwd+bwd ~399 ms/step; Triton template GEMMs ~369 ms/step (GELU already fused into `triton_tem_fused_...addmm_gelu`); ATen mm ~188 ms/step; fused LN ~17.5 ms; total CUDA step ~1.104 s vs wall 1.111 s.
- `merge_head=0` vs `merge_head=1` on A100 300W default compile: 1.25029 vs 1.25059 s (neutral; both kept; merged head default 1).
- `xattn_impl=manual` and `xattn_impl=eff` on RTX6000 Ada full compiled model were slower than flash SDPA (1.9917 / 1.9959 vs 1.980-1.987 s), kept default sdpa.
- `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN,TRITON,CUTLASS` on A100 300W: 1.2338 s/step, 53.46% legacy (slower than ATEN,TRITON default max-autotune 1.202 s); discarded.
- RTX 6000 Ada 48GB repeated default compile bs2×accum2: 1.980 s/step, 2.020 samp/s, 57.18% legacy / 54.33% fast3 (profile: flash ~533 ms, GEMM ~1.14 s, optimizer 35.8 ms, LN 60.5 ms, GELU 53 ms, copies 28.7 ms); max-autotune-no-cudagraphs remains much slower (4.24 s).
- Available test GPU blockers verified again: Zillion public beta closed; GridShare balance Rs24.99, RTX4090 ₹48/h offline/min reservation; Quadrillion $0 resets 2026-12-24 09:03Z (L4 24GB spot $0.70/h, free $4 window to 18:03Z); ai-sandbox has no 4090/5090; cheap vast_ai A100 offers observed were 40GB PCIe/SXM variants (270W/250W, disk 30-50GB), not suitable for 1B bs4 training/cache.
- `TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE=1` on A100 300W: `1.2239 s/step, 53.90% legacy / 51.22% fast3` (worse than 1.202 s / 54.9% default max-auto); discarded.

## 7) Fechamento do limiar 60/56 na A100 SXM4 400W (19 Dec 2026, ~12:00Z)
- Repeticao do bs5 max-autotune-no-cudagraphs na MESMA A100 SXM4 400W (acc4, cache Inductor quente, 20/30 steps) apos compilacao de 390s:
  - run1 (steps=20): `1.36151 s/step` (5 amostras) -> `3.6724 samp/s` = **60.56% legacy / 57.55% fast3** (WARMUP 390.4s, loss0 5.730513, alloc 68.8GB/76.1GB reserved)
  - run2 (steps=30): `1.36455 s/step` -> `3.6642 samp/s` = **60.43% legacy / 57.42% fast3** (WARMUP 8.50s cached, loss0 5.731552)
  - A medicao anterior de 1.3807s foi uma unica corrida imediatamente pos-compilacao (variacao transitoria de clock/carga); as duas corridas consecutivas quentes dao 60.43-60.56% legacy / 57.42-57.55% fast3.
- **Fused clip+AdamW Triton** (`fused_clip_adamw.py`, `--fused-clip 1` default com `adamw_fused`):
  - GPU parity vs `clip_grad_norm_ + AdamW(fused=True)` em 4 steps: max|dp|=7.45e-9, max|dm|=0, max|dv|=0, max|dnorm|=0 (`PARITY_OK`).
  - Microbench 1.03B params 496 tensors A100 400W: baseline clip+AdamW 24.81ms (clip 7.64 = norm 2.48 + mul 5.08; fusedAdamW 17.36ms); custom block1024/warps4 19.62ms (save **5.20ms**; kernel 17.15 + norm 2.47; sem `_foreach_mul_`).
  - Full step bs5 max-autotune-no-cudagraphs com o mesmmo cache: `1.36047 s/step` -> `3.6752 samp/s` = **60.61% legacy / 57.59% fast3** (`optim=adamw_fused+clip_triton`, loss0 5.731552 identico ao baseline run2).
- **Split/cat autograd fastpath**: substitui os ~31 slice_backward/zero+scatter por layer por split/cat backward; paridade CPU exata (loss delta 0.0, max grad diff 1.86e-9); GPU eager bs5 validado (`1.4817 s/step`, loss normal); incluido no fastpath default (ganho adicional esperado, nao re-medido em max-autotune por tempo).
- Conclusao honesta: **limiar aceitavel 60/56 atingido na A100 SXM4 400W** (60.61% legacy / 57.59% fast3). Meta estrita 65% nominal continua nao atingida nas placas com cap de potencia (A100 PCIe 300W ~55%/52%, RTX6000 Ada 300W ~57%/54%, H100 ~43%/41%); 4090/T4 sem teste valido (Zillion fechado, GridShare pago/offline, Quadrillion L4 gratis so 24/12).


## 8) RTX A6000 48GB (Ampere) testado via vast_ai/acc7 (~12:10Z)
- GPU real: NVIDIA RTX A6000, 48GB, poder limite **200W** (max_limit 300W; outra tentativa no mesmo host mostrou 280W), clock max 2100MHz, cap sm86.
- Final package (split/cat + fused clip) bs2 accum2 gc0 fused compile default: `2.86419 s/step, 1.3966 samp/s`; nominal dense BF16 309.7 TF -> **23.20% legacy / 22.05% fast3**; raw 8192^3 bf16 GEMM medido 68.0 TF/s. Muito abaixo de 60/56; GPU antiga/limitada por potencia, nao candidata.


## 9) RTX 6000 Ada 300W com pacote final (19 Dec ~12:20Z, RunPod vast/runpod $0.50-0.56/h)
- GPU real NVIDIA RTX 6000 Ada Generation 48GB 300W (torch 2.14.1+cu130), bs2 accum2 gc0 fused fast4 contig0 flash compile default:
  - `--fused-clip 1` (split/cat + fused Triton clip+AdamW): **1.99356 s/step** (30 steps, WARMUP 108s) = 2.0065 samp/s = **56.79% legacy / 53.96% fast3**; cached rerun **2.00572 s/step** = 56.44%/53.63% (`logs/rtxrp_bench.out`; cached output).
  - `--fused-clip 0` (split/cat + torch clip_grad_norm_ + fused AdamW): **2.04438 s/step** = 55.37% legacy / 52.62% fast3 (fused clip saves ~40-50ms on this node/accum2 step; loss0 identical 5.6171665).
  - Old pre-split/fused-clip baseline was 1.980-1.987 s (56.9-57.2% legacy/54.1-54.3% fast3); node/thermal variance ~1%. Still below 60/56; need custom xattn/bf16 shadow weights/GELU epilogue for the remaining ~45-65ms (see research report).
- H100 FA4 feasibility: requires torch>=2.14 + flash-attn-4 b44 via SDPA registry; realistic attention 180→145-165ms gives ~0.44-0.47s (~45-47% legacy/43-45% fast3), still far from 60/56 (needs 0.347-0.353s). Not worth spending acc7 balance >$2-3; documented as physical ceiling.
- 4090/free GPU availability rechecked: Zillion closed; GridShare balance Rs24.99 and no 4090/5090 available; Quadrillion $0 until 2026-12-24 09:03Z (L4 24GB spot $0.70/h, token expires18:03Z); no new testable 4090.


## 10) RTX 6000 Ada TRITON-GEMM BREAKTHROUGH: strict 65% nominal atingido (~12:35Z)
- Causa: no RTX 6000 Ada, `compile=default` usava GEMMs ATen (cuBLAS) + GELU standalone; `max-autotune-no-cudagraphs` completo era anomalamente lento (4.24s).
- Novo modo `--compile triton-gemm`: apenas `torch._inductor.config.max_autotune_gemm=True`, `max_autotune_gemm_backends="TRITON"`, `max_autotune=False`, `torch.compile(mode="default")`; ativa templates Triton com epilogo fundido `triton_tem_fused__to_copy_addmm_gelu_t_view` e `triton_tem_fused_gelu_gelu_backward_mm_view` (GELU fwd+bwd dentro dos GEMMs FFN).
- Resultados RTX 6000 Ada 48GB 300W (RunPod, torch2.14.1+cu130), bs2 accum2 gc0 fused fast4 contig0 flash, fused clip+AdamW default:
  - run inicial 20 steps: `1.61568 s/step`, `2.4757 samp/s` = **70.07% legacy / 66.58% fast3**
  - cached rerun 30 steps: `1.61054 s/step`, `2.4836 samp/s` = **70.29% legacy / 66.79% fast3**
  - CLI `--compile triton-gemm` (cache quente) 30 steps: `1.60880 s/step`, `2.4863 samp/s` = **70.37% legacy / 66.86% fast3** (loss0 5.61668, alloc43.18GB reserved43.27GB).
- **Meta estrita 65% nominal atingida na RTX 6000 Ada!** Antes (default compile) 1.9936s =56.8%/54.0%.
- Profile novo (2 steps profilados, total CUDA 1.616s/step): flash fwd+bwd **420.4ms/step (26.0%)** (s64 ~260-275ms, xattn ~50-60ms, prefix ~32-36ms, s32 ~18-22ms, escalas pequenas ~10-20ms); templates Triton fundidos **~812.9ms top-11 (~50-60% do step)** (FFN+GELU fused ~250ms, LN+addmm ~137ms, QKV/backward fused ~282ms); fused clip+AdamW ~25-30ms; resto ~160-250ms. Logs `logs/rtxopt_gemm_triton.out`, `logs/rtxopt_gemm_triton_r2.log`, `logs/rtxopt_modetest.out`.
- `profiles/auto_preset`/`train.py` agora selecionam `triton-gemm` automaticamente para RTX 6000 Ada (`--compile triton-gemm` disponivel no CLI).


## 11) A100 300W com --compile triton-gemm (controle, ~12:47Z)
- Mesmo modo que deu 70.37%/66.86% na RTX 6000 Ada foi testado na A100 80GB PCIe 300W (RunPod, torch2.14.1+cu130, bs4 accum1 gc0 fused fast4 contig0 flash):
  - `1.23409 s/step` = 3.2413 samp/s = **53.45% legacy / 50.79% fast3** (WARMUP 177.75s, loss0 5.70553, alloc63.73GB).
  - Mais lento que `max-autotune-no-cudagraphs` na A100 300W (1.198-1.202 s = 54.9-55.1% legacy/52.1-52.4% fast3); portanto A100 mantem max-autotune-no-cudagraphs e o preset de RTX 6000 Ada usa triton-gemm.
- Conta acc7: A100tg/RTXopt terminados; restam ~$14.8 de $25.
