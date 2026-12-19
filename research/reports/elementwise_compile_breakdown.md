# NCM 1B elementwise / non-attention overhead analysis (2026-12-19)

Scope: read-only analysis of `train/ncm_universal` + profile logs. All scratch files are under
`logs/research_elem/`; no repo file was modified.

## 0) What the profile actually measures

`logs/acc7_profile_ma.txt` CFG line says `fp_module=ncm_fastpath3 contig=1` (not fast4/contig=0):
it profiles 2 steps, A100 80GB PCIe, bs4 accum1 gc0 bf16_res1 xa_ln1,
max-autotune-no-cudagraphs, AdamW fused, clip1, FLASH SDPA.

Per-step budget (2-step profiler totals divided by 2, timed step 1.221 s; total CUDA 1.212 s/step):

| Component | ms/step | Evidence |
|---|---:|---|
| GEMM (cuBLAS + Triton templates) | 597.7 | cublas leaf rows 422.8 + triton template rows 174.9 (display duplicates excluded) |
| Flash attention (visible leaf rows) | 384.9 | `flash_bwd_dq_dk_dv_loop_seqk_par` 288.8 + `flash_fwd_kernel` 96.1 |
| Flash attention (missing causal/xattn variants) | ~40-60 | from op CUDA totals fwd+bwd ~436-447 ms/step |
| Optimizer `_fused_adamw_` | 18.0 | 36.019 ms / 2 |
| Clip (phase clip+opt 25.9 - 18.0) | ~7.9 | `PHASE fwd+bwd 1193.7ms clip+opt 25.9ms` |
| `aten::copy_` leaf | 19.0 | 37.948 ms / 2, 405 calls/step (fast3 contig=1; overstates fast4 contig0) |
| GELU backward fused Triton kernel | 16.8 | `triton_poi_fused_gelu_gelu_backward_view_46`, 27 calls/step x 0.62ms |
| All other kernels (each <16.8 ms/step) | ~110-125 | remainder of 1212 ms/step |

`RESULTS.md` summary: flash ~436, GEMM ~599, optimizer 18, LN/GELU/copies/etc ~147 ms/step.
Thus the hidden kernel mass is **~110-125 ms/step** in many small kernels, plus 19 ms copy_
(which includes ~8-10 ms of fast3 contiguous copies that fast4 contig=0 mostly removes).

Important: any single kernel event >16.77 ms/step would have appeared in the top-25 table
(bottom row 33.54 ms over 2 steps = 16.77 ms/step). So the ~110-125 ms is spread across
multiple kernel signatures (LN fwd/bwd, GELU fwd, adds, cats, casts, slice_scatter/add,
CE, embedding), not one monolith.

## 1) Tensor-traffic model (full size bs4, T=6826, d=1536, nl=27, bf16)

H = B*T*d = 41.94M elems = **83.88 MB** bf16 per layer; 4H (FFN hidden) = 335.5 MB;
3H (qkv) = 251.6 MB. Effective measured bandwidth of the GELU-bwd kernel:
3F*27 = 27.18 GB/step / 16.8 ms = **1.62 TB/s**; use ~1.5-1.6 TB/s for estimates.

Per-layer AOTAutograd ops (confirmed by local CPU trace `trace_ops.py`; full CUDA graph has
the same structure except flash SDPA):

| Op / traffic | GB/step | ms @1.5 TB/s | Notes |
|---|---:|---:|---|
| GELU backward (read dy+input, write dx) = 3F/layer | 27.2 | 18.1 | measured 16.8 ms standalone |
| GELU forward (read+write F) = 2F/layer | 18.1 | 12.1 | hidden; maybe fused into linear1 epilogue |
| 3x LayerNorm forward = 6H/layer | 13.6 | 9.1 | 3 kernels/layer (norm1, xa.norm, norm2) |
| 3x LayerNorm backward dx = 9H/layer | 20.4 | 13.6 | dw/db reduction may add extra pass |
| 3 residual adds forward if separate = 9H/layer | 20.4 | 13.6 | likely partly fused into GEMM epilogue |
| 3 residual grad-adds backward if separate = 9H/layer | 20.4 | 13.6 | likely partly fused into LN-bwd epilogue |
| self-attn y cat (7 SDPA outputs) = 2H/layer | 4.5 | 3.0 | `torch.cat(ys,dim=2)` |
| self-attn y transpose+reshape copy = 2H/layer | 4.5 | 3.0 | AOT `aten.clone` after transpose |
| backward transpose/copy clones (3 x 2H) | 13.6 | 9.1 | 3 large bf16 clones in backward graph |
| attention grad slice_scatter/zeros/add (q,k,v) | ~14.8 ideal | ~9.9 | AOT: 31 `slice_backward` + adds per layer; full-size (B,H,L,D) zeros; overlapping K/V slices (12 k + 12 v) |
| qkv chunk backward cat = 3H read+write | 13.6 | 9.1 | `aten.cat out=(B,L,3d)` in backward |
| KV cats forward (scales 2..32, K+V) | 2.4 | 1.6 | 10 cats/layer, 3644 rows/layer |
| xattn y2 transpose copy | 4.5 | 3.0 | only if SDPA output not token-major layout |
| weight casts fwd fp32->bf16 (~1.019B params) | 6.1 | 4.1 | 16 d^2/layer x27; some fused as Triton template prologue |
| weight-grad casts bwd bf16->fp32 (~1.019B) | 6.1 | 4.1 | epilogue-fused for template GEMMs, separate for ATen GEMMs |
| embeddings/pl (fp32) + cat + cast + bwd | ~2-5? | ~1.5-3 | 12 int repeat_interleave clones + 9 embeddings; fp32 xall cat/cast |
| head/LN/CE (7 calls: 7 LN, 7 head GEMMs, 7 slice_backward, 7 CE chains) | small traffic | ~2-5 | many launches/small GEMMs; merged prototype below |
| fast3 contig=1 copies (not in fast4) | +12.2 | +8.1 | prefix q/k/v + qb + s64 k/v contiguous; fast4 contig=0 removes |

The listed separate-op traffic sums to ~120-150 ms depending on which pointwise ops Inductor
already epilogue-fuses (residual adds, GELU fwd, casts, adds). This is consistent with the
measured 110-125 ms hidden kernel mass + 19 ms copy_ (fast3).

Key structural findings from AOT graph:
* Forward has **~49 `_to_copy` casts per layer-equivalent graph**, including every linear
  weight fp32->bf16; head weight/bias and final LN weights are cast **7x** (once per scale call).
* Backward has **31 `slice_backward` per layer** for q/k/v views (7 q, 12 k, 12 v due to the
  2-slice `torch.cat` per scale) plus 7 for final head slices; each `slice_backward` decomposes
  to `zeros(input_sizes)` + `slice_scatter`, i.e. full (B,H,L,D) work. Overlapping prefix K/V
  means multiple sums.
* Backward has 3 large bf16 transpose/copy clones and 1 `aten.cat` of q/k/v grads per layer.
* Profile shows only 8 of 18 GEMMs/layer use Triton templates (`triton_tem_fused...`); the rest
  are ATen `mm`/`addmm`, so their weight/grad casts and adjacent pointwise ops are not epilogue
  fused. GELU backward remains a standalone 16.8 ms kernel.

## 2) Ranked recommendations (expected gains, verification)

Gains are estimates; validate each on A100/RTX6000 with parity and the scripts below.

### R1. Force epilogue fusion of GELU (bwd and fwd) into FFN GEMMs — up to ~15-25 ms/step
GELU bwd is 16.8 ms/step standalone (3F read/write); GELU fwd ~11-12 ms if not fused.
FFN linear2 dgrad currently appears to use an ATen GEMM, so `epilogue_fusion` cannot apply.
Trials:
* `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=TRITON` (or `ATEN,TRITON,CUTLASS` on torch 2.14)
  with max-autotune-no-cudagraphs; check `triton_poi_fused_gelu_gelu_backward` disappears and
  FFN dgrad template name contains gelu/backward. Risk: Triton template GEMM may be slower on
  some shapes than cuBLAS; compare total step, not just fusion.
* Run `TORCH_LOGS=+fusion` / `torch._inductor.config.debug_fusion=True` to see rejection reason
  (layout mismatch? template not chosen? extra saved input not supported in epilogue?).
* If Inductor won't fuse a 2-input gelu_backward into dgrad, write a custom Triton GEMM epilogue
  or custom fused `linear2_dgrad+gelu_bwd` op (exact math: gelu_backward with erf in fp32,
  inputs bf16) — saves ~27 GB/step traffic.
Verification: loss0 5.7931 unchanged (delta < 1e-3, check max grad delta), step time, profile
names. Expected **10-20 ms** if both fwd+bwd fuse; **~10-15 ms** if only bwd.

### R2. Fuse attention output assembly + backward grad scatter/transpose — ~10-25 ms/step
Expensive pieces outside attention kernels: self-attn `cat(ys)` + transpose/reshape copy
(~6 ms fwd), 3 backward transpose clones (~9 ms), backward qkv `cat` (~9 ms), and 31
`slice_backward`+adds/layer for overlapping q/k/v slices (~10+ ms ideal).
Highest-value exact-equivalence kernel: a custom Triton autograd function that takes the 7
SDPA outputs (or gradients) and directly writes `(B,L,d)` / `(B,L,3d)` layouts, accumulating
overlapping K/V prefix gradients in a single pass (no full-size slice_scatter zeros, no
intermediate add trees, no qkv cat copy).
Cheaper steps:
* Fused concat+transpose kernel for self-attn output: read H + write H = 2H instead of 4H
  (saves ~3 ms/step).
* Check whether xattn `y2.transpose(1,2).reshape` is a copy on CUDA; if so fuse transpose into
  out_proj GEMM prologue (see `prologue_fusion`, default True in torch 2.12 OSS; verify 2.14)
  or custom Triton kernel (~3 ms).
* Avoid `.contiguous()` (fast4 already contig=0; profile used contig=1, ~8-10 ms).
* Test splitting qkv into 3 GEMMs (contiguous q/k/v, row stride d vs 3d) only if
  `microbench_sdpa.py` shows flash-strided-qkv is materially slower than contiguous; account
  for 3 dgrad outputs needing an add (~9 ms) or keep fused qkv GEMM.
Verification: parity of grads vs current fast4 (bf16 tolerance), profiler kernel count/time.

### R3. LayerNorm/residual fusion + LN kernel tuning — ~10-15 ms/step (potentially more)
LN fwd+bwd is ~34 GB/step (~21-23 ms at 1.5 TB/s) plus possible extra dw/db pass; separate
residual adds add up to ~27 ms if not fused. Options:
* Check generated kernels/profile (`profile_full.py`) whether residual add + LN fwd and
  LN bwd + residual grad add are separate.
* Custom Triton fused `residual_add + layernorm` forward and `layernorm_bwd + residual_grad_add`
  backward: remove 1-2 H read/write per pair (3 pairs/layer) -> ~20 GB/step (~13 ms) upper bound.
* If not writing kernels: test `TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE=1` (or
  `coordinate_descent_tuning` on Ada) and `triton.persistent_reductions` for LN; keep bf16 `_ln`.
* Check dw/db reductions in LN backward are fused/single-pass.
Verification: loss/grad parity (LN fp32 accumulation vs fused), profile.

### R4. Merge final 7x (LN + head + CE) into 1x (prototype validated) — ~2-6 ms/step
Prototype `logs/research_elem/opt_fast_merged.py` (`loss_fn_fast_merged`, alias `loss_fn_fast4`).
All output tokens are `[h[:,0:1], h[:,1366:]]` (1 CLS + 5460 query tokens in descending-scale
order). Apply `net.ln` + `net.head` once to concatenated 5461 tokens; reorder target slices
`[x0, x[1365:5461], x[341:1365], x[85:341], x[21:85], x[5:21], x[1:5]]`; CE reduction='none'
with one static per-token coefficient vector (exact equal/sqrt/token weighting).
Saves 6 `slice_backward` full-H gradients, 5/6 head GEMMs (fwd) + 10/12 bwd GEMMs, repeated
weight casts, 7 CE cast/log_softmax/nll chains.
CPU parity already measured: CE diff <=4.8e-7 all scale_weight modes; fp32 max grad diff 6e-8.
Command (after copying file next to `_bench_ext.py`):
`_bench_ext.py ... --fp-module opt_fast_merged --contig 0 --compile max-autotune-no-cudagraphs`.
Could skip the 84MB concat copy by doing 2 calls (CLS + query region); compare.

### R5. Weight-cast elimination / bf16 shadow weights / prologue fusion — ~3-8 ms/step
~1.019B fp32 params are cast to bf16 each forward (6.1 GB traffic) and ~1.019B bf16 weight
grads cast back to fp32 each backward (6.1 GB). Some fwd casts are prologue-fused into Triton
templates (kernel name `triton_tem_fused__to_copy__unsafe_view_addmm_clone_t...`); ATen GEMMs
leave separate cast kernels. Options:
* R1's TRITON/CUTLASS backend test may fuse more casts; check generated kernels.
* Maintain bf16 shadow copies of weights refreshed after `opt.step()`; use them in forward
  (exact: same bf16 rounding as autocast cast) and accumulate grad into fp32 master via custom
  fused optimizer (can also fuse grad clips). Saves forward cast pass (~4 ms) and launch count.
  Careful with shared weights (head used 7x) — merged head solves it.
* `_xattn_kv` casts 2d^2/layer =127M of the 1.02B weights through 54 tiny M=64 GEMMs; batching
  xkv needs a stacked bf16 shadow weight buffer (otherwise stacking copies 508MB fp32/step).
* `_ln` casts norm weights every call (81 tiny casts/step); bf16 shadow norm weights save launches.
* `model.py tc.kv`: `self.proj(tok.float()) + self.pos` does bf16->fp32->bf16 (autocast) plus fp32
  add then cast; use `F.linear(tok, proj.weight, proj.bias) + pos` then cast bf16 — exact and
  removes 2 tiny casts.
Verification: exact CE/grad parity (bf16 cast roundtrip identical), profile cast kernels -> 0.

### R6. Fuse clip scaling into AdamW (and reduce accum>1 add overhead on RTX6000) — ~3-5 ms/step
clip+opt 25.9 ms = fused AdamW 18.0 ms (at bandwidth limit: ~28 GB/step read/write) + clip
~7.9 ms (`_foreach_norm` reads 4GB grads; `_foreach_mul_` reads+writes 8GB). A custom Triton
kernel that computes total norm (pass 1) then AdamW update using `g * clip_coef` in registers
(pass 2) removes the separate 8GB mul pass and 2 launches -> ~2.7-4 ms. Must preserve clamp
`min(max_norm/(norm+1e-6),1)`, fp32 norm reduction tolerance, fused AdamW semantics.
RTX6000 uses bs2 accum2: second `loss.backward()` accumulates ~1.02B fp32 grads via ~350
per-param add kernels (~12.3 GB extra traffic, ~13 ms on 960 GB/s Ada + launches). If bs4
accum1 cannot fit (35 GB at bs2 -> ~65-70 GB at bs4 > 48 GB), partial checkpointing likely
costs more than the ~13 ms add; consider custom fused grad accumulation or memory tricks only
after measuring with `--phase-time`/profile.

### R7. SDPA per-shape/backend dispatch & attention microbench (measure first) — 0-15 ms
`microbench_sdpa.py` measures all 8 shapes x flash/mem_eff/math/cuDNN (if present), fwd+bwd,
and strided-qkv vs contiguous. Check especially xattn (Q=6826, KV=16): flash may be inefficient
for tiny KV; math/mem_eff or cuDNN might be faster; also prefix causal and s32/s64 per-shape
dispatch (H100 gained 0.543->0.480 s using cuDNN for Q>=512; A100/Ada differ; Ada cuDNN s64 is
slower 12.77 vs 10.45 ms). If using `sdpa_dispatch="cudnn_large"`, note `_sdpa_dispatch_call`
imports and enters `sdpa_kernel` per call (216x/step); lower overhead by calling raw
`torch.ops.aten._scaled_dot_product_*` or patching dispatch once. For default A100/Ada no
per-call context overhead.

### R8. Compile/Inductor config matrix (read from local torch 2.12 `_inductor/config.py`) — 0-10 ms
Defaults in 2.12: `epilogue_fusion=True`, `prologue_fusion=True` (OSS), `max_autotune=False`,
`max_autotune_gemm_backends="ATEN,TRITON,CPP"` (CUTLASS opt-in), `coordinate_descent_tuning=False`,
`layout_optimization=True`, `assume_aligned_inputs=False` (only TMA/sm90 descriptors, no effect
sm80/sm89), `use_fast_math=False` (only exp/div ftz), `keep_addmm_fused_for_half_dtypes=True`,
`emulate_precision_casts=False`, `online_softmax=True`, `max_pointwise_cat_inputs=8`.
Mode `max-autotune-no-cudagraphs` sets `max_autotune=True, coordinate_descent_tuning=True`.
Test via `bench_matrix.sh`:
* A100: baseline; `MAX_AUTOTUNE_GEMM_BACKENDS=ATEN,TRITON,CUTLASS`; `=TRITON`; `BENCHMARK_FUSION=1`;
  `MAX_AUTOTUNE_POINTWISE=1`; `PROLOGUE_FUSION=0` (confirm prologue fusion not hurting).
* Ada: do NOT use max-autotune GEMM (4.24 s measured); try `COORDINATE_DESCENT_TUNING=1` with
  default compile; `MAX_AUTOTUNE_POINTWISE=1`; possibly `force_pointwise_cat` / larger
  `max_pointwise_cat_inputs` via a custom options wrapper (config not env-exposed).
* Keep `allow_bf16_reduced_precision_reduction=True` (default True); `set_float32_matmul_precision("high")`
  does not affect bf16 GEMMs; `CUBLAS_WORKSPACE_CONFIG`/`CUDA_DEVICE_MAX_CONNECTIONS` expected
  no gain on single-stream; `expandable_segments:True` already on; cudagraphs already slower.
* Also note `train.py` defaults `compile="default"` when not passed (1.230 s on A100 vs 1.202 s
  with max-autotune-no-cudagraphs): make the per-GPU preset actually select the best compile
  mode/cached artifact for real training (~28 ms on A100 for free).

### R9. Embedding/pl/input path (lower priority) — ~1-3 ms
`pl = lev+pos` in fp32 (33.6 MB), tok embeddings fp32, `torch.cat` fp32 (167.8 MB) then
`.to(bf16)` cast; 12 int64 `repeat_interleave` clones; 9 embeddings fwd + 9 embedding_dense_backward
bwd (7 query slices + 2 prefix + tok/lev/pos). Fusing/casting embeddings to bf16 before add/cat
saves ~300-500 MB/step (~0.2-0.4 ms) and several tiny kernels, but changes bf16 rounding vs
`bf16_res`; verify CE delta. `_up_int` could precompute repeated indices on CPU/buffer? tiny.

## 3) Expected path to targets
* Free/compile+code-only (R4 merge, R6 clip fusion, R8 config, R7 microbench, R9):
  ~8-20 ms realistic -> ~1.18-1.19 s A100 (still short of 1.100 s).
* To reach <1.100 s A100 (~100 ms) and <1.887 s Ada need custom/fused kernels:
  R1 GELU epilogue fusion (~15-25 ms), R2 attention layout/backward scatter (~15-25 ms),
  R3 residual+LN fusion (~10-15 ms), R5 weight casts/shadow (~4-8 ms), plus R4/R6/R7.
  These are all exact-math (bf16-equivalent) transformations; no AR/architecture change.
* Ada: fewer accum microbatches would help but memory-bound; R2/R3/R4/R5 proportional to
  bandwidth/launch overhead likely deliver a larger fraction of the 100 ms target there.

## 4) Files in this scratch directory
* `opt_fast_merged.py` — validated merged LN/head/CE prototype, drop-in alias `loss_fn_fast4`
  for `cloud/_bench_ext.py --fp-module opt_fast_merged`.
* `test_merged_cpu.py` — CPU parity test for prototype (loss + gradients).
* `trace_ops.py` — local CPU/fake trace of AOTAutograd forward/backward op counts.
* `profile_full.py` — copy of `cloud/_bench_ext.py` with `row_limit=200`, shape rows 120,
  for full hidden-kernel breakdown (run on GPU).
* `microbench_sdpa.py` — per-shape SDPA backend/stride microbench.
* `bench_matrix.sh` — A100/RTX6000 compile-config benchmark commands (env vars, separate caches).
