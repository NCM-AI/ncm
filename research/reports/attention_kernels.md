# NCM 1B attention deep-dive (A100 80GB 300W / H100 80GB)

Read-only analysis; new scratch files only under `logs/research_attn/`.
Microbenchmark script: `logs/research_attn/bench_attn_next.py`.

## 1. Exact attention workload and current cost accounting

Per training step (`B=4`, `H=16`, `hd=96`, `nl=27`):

| scale | Q | K | causal | pairs/sample/layer | attn FLOPs/step fwd+bwd (TFLOP) | share of attention |
|---|---:|---:|---|---:|---:|---:|
| prefix | 1366 | 1366 | yes | 933,661 | 1.859 | 3.75% |
| s64 | 4096 | 5462 (=prefix 1366 + own 4096) | no | 22,372,352 | 44.536 | **89.8%** |
| s32 | 1024 | 1366 | no | 1,398,784 | 2.784 | 5.62% |
| s16 | 256 | 342 | no | 87,552 | 0.174 | 0.35% |
| s8/s4/s2 | 64/16/4 | 86/22/6 | no | 5,880 | 0.012 | 0.02% |
| xattn | 6826 | 16 | no | 109,216 | 0.217 | 0.44% |
| **total** | | | | | **49.582** | 100% |

Total fast-path model work = `B * 48.8914 = 195.566 TFLOP/step`
(`train/ncm_universal/fastpath.py:247-260`, `train/ncm_universal/RESULTS.md:3-6`).
Attention is 25.4% of actual FLOPs; non-attention GEMMs are ~146 TFLOP.
Shapes/layout are in `fastpath.py:94-139` (prefix causal once, packed queries descending,
`qinfo` at `fastpath.py:178-192`; padding-free contiguous s64 KV slice at `fastpath.py:113-118`;
small-scale KV `torch.cat` at `fastpath.py:120-121`; xattn at `fastpath.py:127-137`).

### Measured baselines

- **A100 80GB PCIe (300W, torch 2.14.1+cu130)**:
  - step 1.198-1.202 s (max-autotune-no-cudagraphs, fused AdamW, clip 1, bs4 gc0 contig0);
    [RESULTS.md:19-53].
  - Profile (`logs/acc7_profile_ma.txt`, 2 steps): flash fwd 204.08 ms / 2 = 102.0 ms/step,
    flash bwd 653.05 ms / 2 = 326.5 ms/step -> **428.5 ms/step** attention.
  - Breakdown from given microbench: `s64 ~315 ms` (44.536 TFLOP -> **141.4 TF/s** fwd+bwd),
    `xattn ~25-38 ms` (0.217 TFLOP -> **~6-9 TF/s**, memory/latency bound),
    `prefix ~34 ms` (1.859 TFLOP -> **54.7 TF/s**), s32 ~22 ms (~126 TF/s), s16..s2 ~5-10 ms.
  - Non-attention remainder ~770 ms: GEMMs ~599 ms (~244 TF/s = raw sustained 240.7 TF/s),
    optimizer ~18-26 ms, elementwise/LN/GELU/copies/CE ~100-150 ms (copy kernels: 37.95 ms /
    2 steps = 19 ms/step in `acc7_profile_ma.txt`).
  - Target 1.100 s (60% legacy / 57.0% fast3) needs **~100 ms** removed from 1.20 s;
    fast3 56% is ~1.12 s (~80 ms).

- **H100 80GB HBM3 (torch 2.8.0+cu128)**:
  - flash default: 0.543 s/step; per-shape cuDNN for non-causal Q>=512 (`sdpa_dispatch=cudnn_large`,
    `fastpath.py:78-91`, `opt/ncm_fastpath5.py:42-57`): **0.480 s/step**,
    43.3% legacy / 41.2% fast3; `logs/h100_fast5.out`, `RESULTS.md:68-74`.
  - H100 microbench (B=4, fwd+bwd per layer): s64 cuDNN 4.33 ms (vs flash 6.84 ms) -> 116.9 ms/step
    = **381 TF/s**; s32 cuDNN 0.67 ms -> 18.1 ms/step; prefix flash 0.58 ms -> 15.7 ms/step.
    xattn + small scales ~25-35 ms -> **attention ~180 ms/step** in fast5
    (flash default profile ~247 ms/step; fast5 saved ~63 ms). Non-attention remainder ~300 ms:
    GEMMs ~205-220 ms (146 TFLOP / raw 714.4 TF/s = 205 ms), optimizer ~12-17 ms,
    LN/GELU/copies/CE ~65-85 ms.
  - Target 0.347 s (60% legacy; fast3 56% = 0.353 s) needs **~133 ms** removed.
    Even with attention reduced to ~95-100 ms (from 180 ms, save 80-85 ms), non-attention must
    also drop ~48-53 ms (to ~245-250 ms). Attention alone cannot reach 0.347 s: at nominal
    989.4 TF/s the 49.58 TFLOP attention floor is 50.1 ms, and realistic H100 attention
    is >=~90 ms, leaving <=257 ms for non-attention vs ~300 ms now.

## 2. Ranked actionable ideas

### P1 (H100, high impact): FlashAttention-4 / FA3 on Hopper, native hd=96

**Why:** H100 has WGMMA/TMA asynchronous tensor cores that PyTorch's bundled FA2 and (older)
cuDNN do not fully exploit. FA3 reports 1.5-2x over FA2 FP16 on H100; FA4 CuTeDSL now supports
Hopper (SM90) too, and its config is explicitly tuned for **hdim<=96**:
- FA4 `select_sm90_tile` (`flash_attn/cute/config.py`): for `head_dim<=96` forward uses
  `tile_m=192, tile_n=144, noRS+OL` non-causal (192x128 causal); comment says C++ FA3 uses
  192x144 noRS+OL and Python reaches ~600 TF/s (vs ~300 with RS). Backward for hdim<=96 uses
  `tile_m=64, tile_n=128, dQ_single_wg=True, SdP_swapAB=True, V_in_regs=False`.
- FA3 C++ `hopper/tile_size.h` has the same 192x144/192x128 hd<=96 tile family and native
  hdim 96 dispatch (`hopper/flash_api.cpp:273-274, 483-497, 1215-1240`).
- **hd=96 is supported natively** by FA3 and FA4 (no pad to 128; SM90 dims 8..256 divisible
  by 8; `_validate_head_dims` in `flash_attn/cute/interface.py:140-156`). PyTorch FA2 also
  has an hd96 template (`csrc/flash_attn/src/static_switch.h`, `run_mha_fwd_hdim96`) running
  `128x64, 4 warps` fwd and `64x128, 8 warps, V_in_regs=true` bwd on A100
  (`csrc/flash_attn/src/flash_fwd_launch_template.h:225-245`,
  `flash_bwd_launch_template.h:205-225`).

**How (H100, torch 2.8 existing image):**
```bash
pip install flash-attn-4        # latest 4.0.0b44 (2026-12-16); no source build, CuTeDSL JIT
python logs/research_attn/bench_attn_next.py --steps 10 \
  --formats sdpa_flash,sdpa_cudnn,fa4 --layouts contig,packed --check 1
# If torch is upgraded to >=2.12/2.14 (cu128 or cu130):
python - <<'PY'
import torch
from torch.nn.attention import activate_flash_attention_impl
activate_flash_attention_impl("FA4")   # registers FA4 over aten flash SDPA ops
PY
python logs/research_attn/bench_attn_next.py --steps 10 \
  --activate-fa4 1 --formats sdpa_flash,sdpa_cudnn,sdpa_flash_fa4 --check 1
```
FA4 package deps: `nvidia-cutlass-dsl>=4.6.2`, `quack-kernels`, `apache-tvm-ffi`,
`torch-c-dlpack-ext`, Python>=3.10; base works with CUDA12; `flash-attn-4[cu13]` if CUDA13.
FA3 alternative: PyPI `flash-attn-3` is empty/yanked (`0.0.0` yanked); build `hopper/` from
source (CUDA>=12.3, 12.8 recommended) or use `kernels-community/flash-attn3` via `kernels`.
Per-shape dispatch is essential (keep flash/cuDNN fallback if FA4 is slower for causal prefix or
small shapes; see prefix tile-quantization note below).

**Expected gain (H100):** current s64 efficiency 381 TF/s (4.33 ms/layer). If FA4 reaches
~450-500 TF/s fwd+bwd -> 3.3-3.7 ms/layer, **15-30% fewer ms**, saving **17-28 ms/step on s64**;
s32 saves ~3-5 ms; keeping prefix on best backend; custom xattn/packing extra. Attention
180 -> ~135-150 ms (save 30-45 ms). Formula:
`T_s64 = 44.536 TFLOP / eff_TFps`; `save = 116.9*(1 - 381/eff_new)` ms/step.
For >=20% s64 cut need effective fwd+bwd >=477 TF/s; FA4 forward ~600 TF/s + backward
~400-500 TF/s gives 440-510 TF/s -> **borderline/likely**; benchmark decides. To reach the
0.347 s step, attention must also reach ~95-105 ms AND non-attention ~48-55 ms must be cut
(e.g. max-autotune/fused LN/GELU/CE, avoid copies).

**Risks:** FA4 is beta and JITs kernels per shape (warmup/compile cache; include warmup in bench);
torch 2.8 vs deps compatibility (test `--formats fa4` alone first; if import/compile fails try
torch 2.14.1+cu130/128); strided packed q/k/v may trigger `.contiguous()` in FA4
(`maybe_contiguous` checks 16-byte aligned pointer and non-last strides divisible by 8 for
bf16; current packed strides 4608/96 elements and 16B-aligned pointers pass, but verify no
hidden copies via profiler); compile (torch.compile) graph-break/guard behavior; numeric parity.

### P2 (H100, low effort): newer cuDNN / cuDNN frontend + exact per-shape dispatch

Current H100 image has torch 2.8.0+cu128; older cuDNN versions lack the 2025/26 attention
improvements. FA4 blog says cuDNN 9.13/9.19+ incorporated FA4 techniques and latest cuDNN is
similar to FA4 on some shapes. PyTorch main also exposes `enable_cudnn_sdp_python()` backed by
`nvidia-cudnn-frontend>=1.32.3`. Check `torch.backends.cudnn.version()`, try a newer
`nvidia-cudnn-cu12`/torch 2.14.1 stack, and re-run the per-shape sweep. Existing cuDNN already
accepts the current packed-QKV strided layout when pointer/strides are 16-byte aligned
(`aten/src/ATen/native/cudnn/MHA.cpp` `has_aligned_layout`; PyTorch `sdp_utils.cpp`
`check_cudnn_layout` is not a gate in main), so no forced contiguous copy is needed.
**Expected:** unknown, 0-15% attention (0-25 ms/step); low code effort, moderate install risk.
Also verify `sdpa_dispatch` threshold (`Q>=512` currently includes s32 and xattn) per shape
against measured timings (`fastpath.py:78-91`).

### P3 (both, low-medium): layout/output-layout and gradient-buffer copies

- Current `fastpath.py` keeps q/k/v as views of `[B,L,3*d]` qkv projection:
  token stride `3*d=4608` elements, head stride 96, last=1 (16B-aligned; accepted by PyTorch
  flash/cuDNN, `flash_api.cpp:112-132,429-432`). `contig=0` avoids copies and measured faster
  than `contig=1` (eager 1.431 vs 1.464 s, `logs/acc7_fast4_eager.txt`), but it is **not**
  measured whether the packed token stride itself costs attention throughput vs contiguous
  BSHD/BHSD.
- External `flash_attn_func`/FA3/FA4 take BSHD `[B,L,H,hd]` and return BSHD, so `cat(ys, dim=1)`
  followed by `.reshape(B,L,d)` is a free view. Current SDPA returns BHSD; `y.transpose(1,2)
  .reshape(B,L,d)` at `fastpath.py:125-126` allocates a copy. Token-major external output can
  remove that copy and let a custom autograd wrapper write `dq/dk/dv` directly into strided
  slices of a `dqkv` buffer (avoiding chunk/reshape copies; profile `aten::copy_` is
  ~19 ms/step total, not all attention).
- Splitting one QKV GEMM into three contiguous BSHD linears (`q`,`k`,`v` each `[B,L,d]`) keeps
  total GEMM FLOPs identical (input-grad totals `3 * 2*M*d*d = 2*M*d*3d`; weight-grad also
  unchanged) but adds 3 launches instead of 1. Benchmark if attention layout gain exceeds
  GEMM launch loss; also gives canonical BSHD for FA4 TMA/FA2.
**Expected:** 0-15 ms/step (layout penalty dependent) + ~2-5 ms copies; low risk with parity.
Use `--layouts contig,packed` in the script to quantify before refactoring.

### P4 (both, medium): specialized exact xattn kernel for Q=6826, KV=16 (ATTENTION-adjacent big win)

xattn is only 0.217 TFLOP/step (0.11% FLOPs) but costs **25-38 ms/step on A100** and likely
~15-25 ms/step on H100 because FlashAttention loops over K blocks of 64 while KV=16, and the
kernel is memory/latency bound. Per layer Q tensor is `4*6826*16*96*2 = 83.9 MB`; theoretical
read+write ~6-10 ms/step on A100, ~3-5 ms on H100.
- q2 from `F.linear(nq, W[:d])` is already contiguous BSHD `[B,L,H,hd]` (`fastpath.py:129-133`)
  if you avoid the `.transpose(1,2)` copy; K/V (`[B,H,16,hd]`) are tiny.
- A Triton kernel with one program per `(b,h,q_block)` computing the full 16-key softmax in
  registers (forward) and standard dQ/dK/dV backward (K/V reductions over Q; tiny atomics or
  split-reduce) would eliminate the 64-wide KV tile waste and SDPA overhead. Start by
  benchmarking `sdpa_math`, `sdpa_eff`, manual matmul+softmax+matmul (compile) in the script;
  if none win, write the Triton kernel.
**Expected:** A100 30 -> ~10-12 ms (save 18-20 ms/step); H100 ~20 -> ~6-8 ms (save ~10-14 ms).
Effort ~1-2 days. **Correctness:** scale `1/sqrt(96)`; bf16 inputs, fp32 softmax/accum as FA2;
exact derivative formulas; validate output/grads on fixed seeds and full-step loss.

### P5 (both, medium): pack small non-causal scales with varlen; optimize causal prefix

- s16..s2 are 0.37% of FLOPs but launch 5 separate SDPA fwd+bwd calls/layer (135 calls/step)
  and underfill SMs (s16 grid 128 CTAs: 1.2 waves on A100, ~1 wave of 132 on H100; s8 grid 64
  CTAs). Pack s32..s2 as 5*B=20 sequences in one `flash_attn_varlen_func` call (external FA2/FA4;
  `cu_seqlens` q/k per scale), keeping s64 separate (avoid copying its K/V) and prefix causal
  separate (uniform causal flag). Copies for all small scales ~1.7 GB/step (~1 ms A100).
- Prefix causal 1366 tokens: A100 FA2 uses M=128,N=64 fwd and M=64,N=128 bwd
  (`flash_fwd_launch_template.h:225-245`), block waste ~1.16-1.2x. FA3/FA4 causal hd<=96 default
  tile M=192,N=128 gives ~1.45x block overhang at 1366 (8 Q blocks cover 1536 rows) plus
  diagonal waste; **do not blindly use FA4 192x128 for prefix**; test smaller tile config
  (`config` override / `sm90_config_search.py`) or keep FA2 flash for prefix. A custom Triton
  tile 64/128 with exact causal skip could trim diagonal waste.
**Expected:** varlen pack 3-8 ms/step A100, 4-8 ms H100; prefix 5-10 ms A100, 3-6 ms H100.
Test with `--pack-test 1` and per-shape dispatch.

### P6 (A100 main s64 hope, medium-high): tune/patch FA2 hd96 kernel configs or FA3 SM80 path

A100 cannot use FA3/FA4 Hopper kernels (WGMMA/TMA absent; PyTorch FA4 registry gates SM9/10;
FA4 backward config only SM9/10/11/12). Existing external flash-attn 2.x is only ~3-9% faster
on s64 (given measurements), so to get >=15-20% on s64 you need a different config or kernel:
- In flash-attention FA2 repo, hd96 forward is hardcoded `Flash_fwd_kernel_traits<96,128,64,
  4,false,false>` (commented alternatives: Q_in_regs/share QK, 128x128);
  backward hardcoded `<96,64,128,8,...,V_in_regs=true>` (`flash_fwd_launch_template.h:225-245`,
  `flash_bwd_launch_template.h:205-225`). Patch launch template and rebuild external package
  (~3-5 min build on 64-core box) and benchmark configs on s64. Official comments say some
  alternatives were "always slower" historically, but not re-measured on A100 300W with this
  exact B=4/H=16/hd=96/L shape.
- FA3 repo actually compiles SM80 kernels too (`hopper/flash_fwd_kernel_sm80.h`,
  `flash_bwd_kernel_sm80.h`, `generate_kernels.py` `SM=[80,90]`). Its SM80 hd96 backward uses
  a different dispatch (`run_mha_bwd_dispatch<80,96,64,128,...,V_in_regs=false/AtomLayouts
  2,2,4,2>` in `hopper/flash_bwd_launch_template.h:334-341`) vs FA2's V_in_regs=true; benchmark
  if build works (CUDA toolkit/ninja needed).
**Expected:** 0-15% s64 (0-47 ms/step) uncertain; do this before a from-scratch kernel.
**Risk:** build/toolchain; numeric parity; regression per shape; must dispatch only s64.

### P7 (both, high effort / low expected): custom Triton or CUDA s64 hd96 kernel

- **Triton on A100** supports bf16 tensor cores (`tl.dot` lowers to `mma.sync m16n8k16` via
  Ampere MMA), but current Triton requires block dimension power-of-2: `tl.arange` raises
  "range must be a power of 2" (`python/triton/language/semantic.py`), and the official
  fused-attention tutorial asserts `HEAD_DIM_K in {16,32,64,128,256}` and `BLOCK_N <= HEAD_DIM`
  (`python/tutorials/06-fused-attention.py`). hd=96 therefore requires either:
  1. pad to 128: 33% extra QK/PV FLOPs (likely slower net), or
  2. split head-dim `96 = 64 + 32`: two `tl.dot` for QK^T and two for P@V (no FLOP waste, but
     K=32/N=32 MMA shapes lower efficiency and more instructions/registers).
  A tuned Triton forward might approach FA2 fwd, but Triton backward (recompute + atomics/split
  dK/dV) is typically slower than FA2 on A100; flex_attention measured 26 ms vs ~11.7 ms flash
  s64 confirms Triton-overhead risk. Expected fwd+bwd maybe ~100-140 TF/s vs 141 TF/s current;
  probability of >=20% gain low; effort 1-2 weeks. Not recommended for H100 (FA4 blog reports
  2.1-2.7x slower than FA4 on attention).
- **Custom CUDA/CUTLASS** for hd96: FA2 is already hand-tuned for Ampere; a specialized kernel
  with tuned last-warp/atomics and load balance might reach +5-15%, not a safe >=20% bet;
  effort weeks. Do P6 first.
- **Decision gate:** if P1/P4/P5 + P6 reach only ~60-80 ms on A100, combine with non-attention
  cuts (elementwise/LN/GELU fusion) rather than betting on a custom s64 kernel.

### P8: rejected / negative checks (save time)

- **Split prefix vs own KV with online-softmax merge for s64:** no tiling reduction:
  `ceil(5462/64)=86 = ceil(1366/64)=22 + 4096/64=64`; `ceil(5462/128)=43 = ceil(1366/128)=11
  + 4096/128=32`; same number of padded tiles, doubles kernel launches and adds LSE combine and
  extra dK/dV accumulation; mathematically exact only with fp32 LSE merge but extra rounding;
  lower bound measured by `--split-test` (two calls without merge already >= single).
- **Pad hd96 -> 128:** identity with zero padding but +33% attention FLOPs; FA2 hd128 uses
  same/analogous tiling, not +33% efficient; test `--pad-test` (expected slower).
- **GQA/packed-GQA/head batching/varlen for s64:** Hq=Hkv=16, no GQA; B*H*ceil(Q/M) =
  64*32=2048 CTAs for s64 (19 waves A100, 15.5 H100) already saturates; split-KV adds combine.
  Packed QKV layout is already used; cuDNN packed layout accepted with aligned strides.
- **cuDNN on A100 / RTX6000:** measured slower than flash; flex/math/mem_eff slower.
- **Deterministic backward:** FA4 deterministic ~85-90% of nondeterministic throughput; only
  enable if reproducibility required.
- **Architecture approximations** (FP8/FP16, sparse, dropping pairs, reuse/merge scales): not
  allowed; all exact math must remain.

## 3. Budget math to targets

### A100 1.100 s (delta ~100 ms from 1.20 s)

`T_attn_A100(ms) = 1000 * [44.536/eff_s64 + 0.217/eff_x + 1.859/eff_pre + 2.784/eff_s32 + small]`
where current: `eff_s64=141.4` (315 ms), `eff_x≈7` (30 ms), `eff_pre=54.7` (34 ms),
`eff_s32≈126` (22 ms), small ~5-10 ms.

- s64 sensitivity: `save_ms = 315*(1 - 141.4/eff_new)`:
  - external FA2 3-9% faster -> save 9-28 ms;
  - 15% faster -> save 41 ms; 20% -> save 53 ms; 25% -> save 63 ms.
- Realistic stack (no custom kernel): external FA2 + BSHD layout (~15-28 ms) + custom xattn
  (~18 ms) + prefix (~7 ms) + varlen small (~3 ms) + copy/layout (~3 ms) = **46-59 ms** ->
  ~1.14-1.15 s. Still 40-55 ms short.
- With tuned FA2 backward ~15% s64 total (41 ms) + stack = 72-85 ms -> ~1.12-1.13 s; need
  ~25-35 ms more (non-attention fusion or stronger s64).
- To reach 1.10 s with attention alone need s64 ~>=20-25% (save 53-63 ms) plus the full stack
  (~94-101 ms total). Non-attention elementwise/LN/GELU/copies can also be cut (~20-40 ms).

### H100 0.347 s (delta ~133 ms from 0.480 s; fast3 56% 0.353 s)

`T_attn_H100 ≈ 180 ms`: s64 116.9 ms (381 TF/s), s32 18.1, prefix 15.7, xattn+small ~30.
Non-attention ~300 ms (GEMM floor 205 ms at raw 714 TF/s). Required decomposition:
`Δattn + Δnon-attn >= 133 ms`; with realistic attention floor ~95-100 ms (`Δattn 80-85`),
non-attention must save **48-53 ms** (max-autotune/fused LN/GELU/CE/copy elimination, better
overlap). Attention P1+P4+P5+P3 expected: FA4 s64 90-100 ms (save 17-28), s32 save 3-5,
xattn save 10-14, prefix/small save 4-8 -> **Δattn ~34-55 ms** (probably need custom/tuned
tile configs plus per-shape best of FA4/FA3/cuDNN to approach ~100 ms total). Be honest:
0.347 s requires both a faster Hopper attention backend and non-attention kernel work.

## 4. Recommended microbenchmark sequence (next GPU runs)

Script: `logs/research_attn/bench_attn_next.py`
- reports exact shapes fwd+bwd ms/layer and x27 ms/step, TF/s = 3x fwd
- formats: `sdpa_flash,sdpa_cudnn,sdpa_eff,sdpa_math,fa2,fa3,fa4,sdpa_flash_fa4`
- `--layouts contig,packed` (contiguous native layout vs simulated current packed-QKV stride)
- `--check 1` compares output/dq/dk/dv max/mean abs error vs SDPA flash on s64
- `--split-test 1`, `--pad-test 1`, `--pack-test 1` (varlen packing), `--activate-fa4 1`

Commands (upload script to GPU box; no repo imports):
```bash
# H100 first (highest expected payoff):
pip install flash-attn-4
python bench_attn_next.py --steps 10 \
  --formats sdpa_flash,sdpa_cudnn,fa4 --layouts contig,packed --check 1
python bench_attn_next.py --steps 10 --formats sdpa_flash,sdpa_cudnn,fa4 \
  --split-test 1 --pad-test 1 --pack-test 1
# if torch>=2.12/2.14 with FA4 registry:
python bench_attn_next.py --steps 10 --activate-fa4 1 \
  --formats sdpa_flash,sdpa_cudnn,sdpa_flash_fa4 --check 1

# A100 baseline + external FA2 + layout/xattn/pack:
python bench_attn_next.py --steps 10 \
  --formats sdpa_flash,sdpa_cudnn,sdpa_eff,sdpa_math,fa2 \
  --layouts contig,packed --split-test 1 --pad-test 1 --pack-test 1 --check 1
```
Then integrate winning per-shape dispatch into a new fastpath variant (do not overwrite
existing files) and A/B full trainer with `cloud/_bench_ext.py`/`train.ncm_universal.train bench`
using `--phase-time 1 --profile 1` and `--shapes`/`--formats` config; compare loss and grad
norms against current fast4.

## 5. Correctness caveats

1. **Kernel rounding:** FA2/FA3/FA4/cuDNN all compute exact softmax attention but differ in
   fp32 accumulation order, exp2 approximation, split reductions/atomics. Expect small
   (bf16-level) output/grad differences, not bitwise equality; validate loss + per-scale CE and
   gradient norm on a fixed batch (target delta ~1e-4-1e-3 as existing bf16 parity in
   `RESULTS.md:15-17` / `tests/test_cpu_parity.py`).
2. **Determinism:** FA4 backward uses global atomics for dQ unless `deterministic=True`
   (~85-90% speed); default FA2 flash also uses nondeterministic dQ reduction. Enable only if
   required by training reproducibility; don't silently turn it on for benchmarks.
3. **Alignment/layout:** keep last dim contiguous and pointer/strides 16-byte aligned for
   cuDNN/FA2/FA4/FA3. Current packed qkv satisfies this (hd=96, d=1536, token stride 4608
   elements; all byte strides multiples of 16). Any split linear/cat/slice must preserve
   16B alignment; check profiler for hidden `.contiguous()` copies.
4. **FA4 constraints:** SM90/SM100/Blackwell; bf16/fp16; dropout=0; head_dim divisible by
   alignment (8 for bf16 on SM90); official PyTorch registry checks major9/10, so **A100
   cannot use FA4**; direct FA4 interface supports SM90/100/120 paths, not a guarantee for SM80.
   FA3 requires H100/H800, CUDA>=12.3; PyPI flash-attn-3 is empty/yanked.
5. **Prefix/own split:** online softmax merge is mathematically exact only if fp32 LSE
   combination is correct; with s64 no perf benefit (same tile count), so reject unless profiling
   later contradicts the arithmetic.
6. **xattn/varlen/custom kernels:** preserve `1/sqrt(96)`, bf16 inputs, fp32 softmax/accum,
   exact gradients; invalid token lengths in varlen must be exact (`cu_seqlens` int32,
   max_seqlen correct, no cross-sequence leakage); test packed vs unpacked outputs/grads.
7. **torch.compile:** external/FA4 custom ops must be traceable without graph breaks; verify
   compiled variant matches eager loss and check warmup/compile-cache directory persists across
   runs.
