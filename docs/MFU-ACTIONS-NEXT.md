# MFU-ACTIONS-NEXT — second-wave actions for NCM 533M / 1B training

Date: 2026-12-17. Scope: research, code review, CPU-only checks, and public spec research.
No GPU job, account, credential, or Quadrillion credit was touched. This is a follow-up to
`docs/MFU-ACTIONS-10.md` (items 1-10 are assumed; this file only adds new depth/actions).
Keep the NCM paradigm (parallel prefix-LM, 7 scale passes, loss/scale-weight unchanged),
keep **bf16 only** (no fp16/FP8 training), and never loosen data quality.

Accounting used throughout: **27.744 TFLOP/sample (533M)** and **51.452 TFLOP/sample
(1B, valid config d1536/nl27/nh16/tc_nl27)** computed by
`opt/ncm_fastpath.flops_per_sample`. 1B 0.1 epoch = 150,000 images = 37,500 steps at
bs4 = **7.7178e18 FLOP**.

**Config correction (important; already updated in the working tree by concurrent work):**
`exp6_text_xattn.encode_prefix_xattn` indexes `tc.xa[i]` for `i in 0..nl-1`, so
**`tc_nl` must be >= `nl`**. The old 1B config `d1536 nl28 tc_nl24` crashes at layer 24;
the current repo uses valid `d1536 nl27 nh16 tc_nl27` = 1.030B, **51.452 TFLOP/sample**
(2.0% fewer FLOPs/accounts than the legacy 52.52 estimate). Keep an
`assert tc_nl >= nl; assert nh divides d; assert d//nh <= 128` guard in the trainer.
Legacy 52.52-based account numbers are ~2.0% higher; relative savings/ranking are unchanged.

---

## 0. TL;DR — what is actually left

* **The cheapest wins are not kernels; they are bugs/I/O/account hygiene.** Two code
  findings alone can waste or save more than a compile tweak:
  1. `exp22.load_data` is called with `with_short=True` unconditionally, which makes
     `need_s=True` even for `533m_old`; the old cache has no `toks_s_old.npy`, so the
     fast `cache(mmap)` branch is **missed** and the trainer falls back to downloading
     250 HF parts on the GPU clock. Fixing the gate (and keeping a 3-tuple return) is a
     small safety/account saver.
  2. `exp22` for `accum<=1` calls `opt.zero_grad(set_to_none=True)` **after** the forward
     and before backward, so the previous step's grads (2.13 GB at 533M, 4.12 GB at 1B)
     stay live during the whole forward. Moving it before forward is free memory
     (-2.1/-4.1 GB peak) and may be the difference between compile/CUDA-graph fitting or
     not at bs8/bs4.
* **Checkpointing can be a 5-20% wall tax on A100 and 30-60% on H100/RTX if left at
  `save-every=100` with synchronous local save + HF upload.** 1B ckpt is ~4.12 GB fp32
  (docs 4.3 GB); JFS sequential read is ~185 MB/s, so a write is ~22 s. At 60% MFU on
  H100 (0.354 s/step), 100 steps = 35 s: a 22 s blocking save is ~60% overhead; even an
  upload at 45 MB/s takes ~92 s per checkpoint, impossible every 100 steps. Disable
  mid-run HF uploads (workspace persists; final upload is already free CPU), snapshot
  asynchronously to pinned CPU and write in a background thread, coalesce/skip saves,
  and use a 500-1000-step cadence + `--max-minutes` time-limit save (250-500 on spot).
* **After compile, most remaining A100 time is kernel efficiency (533M GEMM ~72% /
  attention ~28%; valid 1B GEMM ~76% / attention ~24% of FLOPs), not Python.** Second-wave micro-optimisations after
  compile are individually 0-4%; fast3 (already implemented as `opt/ncm_fastpath3.py`,
  wired through `exp22`/`quad_train`/`bench_mfu_a100.py` but not yet GPU-measured) +
  attention backend + graphs + I/O hygiene together are realistically another
  **1.08-1.25x** on A100, not another 1.6x. The A100 65% target remains a stretch;
  **hardware-per-credit is now the largest account lever**: H100 80GB reserved or RTX PRO
  6000 96GB spot can cut 1B 0.1-epoch accounts from ~8.4 (A100 at 60%) to ~4.8-5.2 at
  equal MFU, before any MFU haircut.
* **CPU checks done for this report (free):** an independent prototype exact fast3
  (prefix + all six query scales packed into one layer stack, per-scale SDPA) on the full
  7-scale tiny model (d=16, nl=1, nh=1, tc_nl=1, bs=2, fp32) gives identical CE
  **5.683209896** for E6, fast, fast2 and fast3 (delta 0.0). Saved-tensor hooks:
  E6 46.44 MB / 424 packs; fast 46.40 MB / 392; fast2 44.95 MB / 357; fast3
  44.41 MB / 118 (**-72% pack count**; relative byte savings grow with real d/nl —
  docs estimate fast2/E6 ~0.937 at production width). The actual repo file
  `opt/ncm_fastpath3.py` also exists (`cloud/_test_fast3_cpu.py` at d64/nl2 bf16 autocast:
  E6 5.730751, fast3 5.730691 |dCE|=5.96e-5; contig identical; bf16_res 1.67e-3 on that
  tiny model, so A/B bf16_res at production scale as before). fast3 is exact math; the
  gain is large-M GEMMs, 7x fewer layer loops, and a much smaller compile graph.
* **Hardware spec correction/confirmation:** A100 80GB SXM = 312 TF bf16 dense,
  2,039 GB/s. H100 80GB = **989.4 TF / 3.35 TB/s (SXM5)** or **756 TF / 2.04 TB/s
  (PCIe)** — the Quadrillion offer must be probed for which board it is. RTX PRO 6000
  Blackwell 96GB = **503.8 TF bf16 dense (FP32 accumulate)**, 1,792 GB/s, 96GB, 600W.
  L40S = 362.05 TF / 864 GB/s / 48GB; L4 = 121 TF / 300 GB/s / 24GB.

---

## 1. Ranked catalog of NEW actions

Ranks are by expected account impact × effort, not by steady-state MFU alone. "Extends"
means it adds new depth to a first-wave item rather than repeating it.

| # | Action | Expected gain (honest) | Effort / risk | Verify | T4 vs A100/H100 |
|---:|---|---|---|---|---|
| 1 | **Hardware-per-credit choice** (H100 SXM/PCIe, RTX 6000 spot, A100 4c vs 12c/40, reject L40S/L4) | **~35-45% fewer accounts** at equal MFU with H100 SXM or RTX spot; A100 12c/40 mostly no/conditional | low code / high availability & billing uncertainty | One gate run per SKU; check board/SKU, effective MFU, JFS/data, stop latency | A100/H100/RTX-only; T4 cannot predict |
| 2 | **Fix `with_short` cache gate** in `exp22.load_data` call | prevents full HF re-download on GPU (473 s observed for 193 parts; worse for old 250 parts); 1-10%+ account | 1-line / very low | Log must say `cache(mmap)`; assert `toks_s` only required when `short_frac>0` | T4/CPU logic yes; A100 JFS/credit impact cloud-only |
| 3 | **`zero_grad` before forward + memory lifetime hygiene** | 0% FLOP speed, **-2.1 GB (533M) / -4.1 GB (1B) peak** during forward; unlocks compile/graph/OOM margin | 1-line / very low | `max_memory_allocated/reserved`; fixed-batch CE parity; grad presence check | T4 memory yes; A100 fit yes |
| 4 | **Checkpoint snapshot/cadence + disable mid-run HF uploads** (extends #7) | **+5-20% wall/credit on A100** at `save-every=100`; much more on fast GPUs; after fix <1-2% | low-medium / low | Time `_save`, MB/s write, upload queue/disk; kill/restart resume; CE continuity | T4 partial (save/serialization); A100 JFS/HF/workspace-only |
| 5 | **Block-chunked sequential data reads + packed one-variant cache** (extends #8/#6) | 0-5% steady now; **5-15%+ if 0.78 s JFS random reads hit target 1.04-1.3 s step**; cache 57.3→32.8 GB (1.5M) | medium / medium (sampling-order A/B) | T4 synthetic mmap chunk timing/parity; A100 `t_wait`, producer CPU, JFS throughput, sample distribution | T4 partial; A100 JFS/1.5M/cloud-only |
| 6 | **Portable Inductor Mega-Cache + warm cache** (extends #6) | saves **1-5 min per account** (1-4% of A100 account, 2-8% of 45 min H100 account); essential for max-autotune | low-medium / low-medium | `torch.compiler.save/load_cache_artifacts`; `TORCH_LOGS=+torch._inductor.codecache` hit; fresh process/dir compile seconds; CE parity | T4 mechanics yes; A100/H100 cross-machine same-SKU only |
| 7 | **Validate/harden existing fast3** (`opt/ncm_fastpath3.py`, already wired) + fix gaps | **1.04-1.12x** over fast2+compile (standalone 1.06-1.18x); 7x smaller compile graph; exact | low-medium / medium | CPU full 7-scale smoke done (dCE 6e-5); add A100 GPU A/B, CE≤1e-4, VRAM, kernel count; fix dtype-auto/prefix-contig | T4 yes for parity/relative; A100 final |
| 8 | **Per-shape SDPA dispatch incl. cuDNN short-Q + xattn K=16** (extends #3) | **0-4% total** (up to 10%+ if long-Q/default is wrong); A100 short-Q scales Q=4/16/64 can be 1.4-2x slower under FA2 than cuDNN | low-medium / low-medium | Exact shape/backend/contig/B=bs microbench + kernel names; `TORCH_LOGS=graph_breaks`; parity ≤1e-4 | T4 partial (dispatch/contig/mem_eff/math); cuDNN/flash A100/H100-only |
| 9 | **CUDA Graph Trees / safe graph capture** (extends #10) | **1-4% after compile**; 5-9% only if still launch-bound/eager | medium / medium (VRAM/static buffers) | CE trajectory parity, `cudagraph_mark_step_begin`, peak reserved/alloc, kernel count/CPU gap profile; bs4 first | T4 mechanics/parity (~0 gain); A100/H100 VRAM/gain only |
| 10 | **Inductor/BLAS tuning knobs** (epilogue fusion, coordinate descent, cuBLASLt, compile threads) | **0-3%** after default compile | low-medium / medium (compile time) | A/B fixed batch; compile/cache seconds; recompiles; `max-autotune-no-cudagraphs`; parity | T4 mechanics/cache; A100/H100 gain only |
| 11 | **Host/launch/monitor micro-hygiene** (extends #8) | 1-4% wall; monitor poll saves ~15-30 s/account (~0.5-1.5%) | low / low | `t_wait`, CPU gaps, syncs/step, stop latency, thread affinity/OMP A/B | T4 partial; A100/cloud monitor/JFS-specific |
| 12 | **Custom Triton/fused kernels** (residual+LN/GELU, xattn, CE) | **0-3%** after compile; high effort; only if profile bucket >5% | high / medium-high | Profiler bucket shares; CE parity; kernel count; compile stability | T4 can develop/parity (Triton sm75); A100/H100 perf only |
| 13 | **8-bit Adam / bf16 states / selective recompute** | **speed-neutral or negative**; memory-only emergency (8-bit saves ~6 GB on 1B; recompute +8-33% FLOPs) | medium / medium-high numerical/memory | Optimizer step time, CE first 50-100 steps, peak memory; scale-wise backward parity if used | T4 partial; A100-only capacity/numerics |

**Rejected / traps (do not spend credits):** FP8 training (constraint is bf16 only; A100
has no FP8 tensor cores anyway), full gradient checkpointing for MFU, fused CE/Liger
(K=256, head 0.04% FLOPs, ~22 MB logits at bs8), `--ce-chunk`, dropout changes (dropout is
already inert in the custom forward), `--no-clip` unless grad norm never clips (previously
<=0.6%, changes trajectory if active), `cudnn.benchmark` (no convs), global `PAD128`
without a probe (adds 60%/33% attention FLOPs), merging prefix/query into one masked
SDPA, max-autotune per account, DiLoCo as an account-count saver (it adds sync overhead;
it only compresses calendar time), changing scale weights/skipping scales/filtering data.

---

## 2. Details for each new action

### 1. Hardware-per-credit choice (largest account lever)

See §3 for specs, VRAM feasibility, break-even MFU, and the updated account table.
Short version: **probe and prefer H100 80GB reserved ($5.04/h, 32 free GPUs) if it is
SXM5**, else compare against **RTX PRO 6000 96GB spot ($2.87/h)**; keep A100 80GB 4c32
on-demand ($2.84/h) as the known baseline. On-demand RTX at $5.54/h is worse per credit
than A100 unless its MFU is >75% relative; L40S/L4 cannot fit 1B bs4 (48/24 GB) and L4
needs full recompute even for bs1 (24 GB is < ~26 GB estimated). H100/RTX also give
15/32 vCPU and 200/180 GB RAM, removing the A100 4-vCPU/31-GB data/compile bottleneck.

### 2. Fix the `with_short` cache-gate bug in `exp22`

**Mechanism:** `exp22_train_xattn_aligned_400m.py` calls
`load_data(..., short_frac=a.short_frac, with_short=True, ...)`. In `load_data`,
`need_s = short_frac > 0 or with_short`, so `need_s` is always true. The cache branch
requires `os.path.exists(toks_s_<tag>.npy)`. `cloud/quad_bootstrap_cache.py` builds
`old` with `want_short=False` (no `toks_s_old.npy`), so `533m_old` misses the cache and
falls into the HF download loop on the GPU host. For `general` with short_frac=0 it still
loads/requires the extra 9.5 GB file unnecessarily. Fix: pass `with_short=(a.short_frac > 0)` **and** make `load_data` always return
`(codes, toks, toks_s_or_None)` (or change a new `need_s` argument while keeping the
3-tuple return), plus change `need_s` to `short_frac > 0` and treat a missing `toks_s` as
a harness error, never an implicit download. Also note `cache_mmap=None` currently hardcodes
mmap despite the docstring's "RAM if <=26GB" auto; leaving it mmap is safer now that N5
adds chunked reads (loading old 4.8GB to RAM costs ~26 s on the GPU clock if done there).

**Gain:** prevents accidental GPU-time downloads; log evidence on 17/12 showed 193 parts /
473 s data load before the combined cache existed; old has 250 parts. It also guarantees
the intended `cache(mmap)` fast startup. **Effort/risk:** one line, very low.
**Verify:** start log must print `cache(mmap)` and `startup_total` seconds, not `parts ...`;
assert `meta_<tag>.json` plus required `.npy` exist before starting GPU; unit-test both
`short_frac=0` and `0.5` against dummy cache. T4/CPU logic measurable; JFS/credit saving
is cloud-only.

### 3. `zero_grad` before forward + memory-lifetime hygiene

**Mechanism:** At `exp22` lines ~576-590, for `accum<=1` the loop does
`x, tk = _to_dev(_next_batch()); with run_ctx(): loss = fn(...); opt.zero_grad(set_to_none=True);
_backward(loss)`. Thus previous-step `.grad` tensors (2.13 GB at 533M, 4.12 GB at 1B)
are still allocated during the entire forward, adding to the already-tight 84.6 GB
reserved peak at 533M bs8. Move `opt.zero_grad(set_to_none=True)` before `_to_dev`/forward
(the `accum>1` branch already does this). Also drop dead references (`del loss` after
logging/backward if it holds graph/saved state) and avoid holding copied batch tensors.

**Gain:** no FLOPs change, but **-2.1 GB (533M) / -4.1 GB (1B) forward-time peak**;
can make `compile default` fit at 533M bs8 or `reduce-overhead`/graph fit at bs4, and
reduces allocator fragmentation. **Effort/risk:** one line, very low; check interaction
with manual CUDA graphs: graph replay needs fixed `.grad` buffers, so use
`set_to_none=False` + `zero_()` *inside/around* graph capture rather than None-ing.
**Verify:** log `max_memory_allocated`/`max_memory_reserved` before/after; check fixed-batch
CE delta 0; verify `all(p.grad is None for p in params)` right after zero_grad before
forward; T4 can measure memory/order; A100 checks fit/compile/graph unlock.

### 4. Checkpoint snapshot/cadence and disable mid-run HF uploads (extends #7)

**Mechanism:** `_save()` does a synchronous `torch.save` of the GPU state dict
(2.13 GB fp32 for 533M, 4.12-4.3 GB for 1B) on the training thread, then `AsyncUploader`
uploads every snapshot to HF while the GPU keeps training. `quad_train.py` launches with
`--save-every 100 --log-every 10 --no-hf 0`. Measured JFS sequential bandwidth in
`cloud/QUADRILLION-ENDPOINTS.txt` is ~185 MB/s, so a 1B local write is ~22 s (533M ~11.5 s),
and a 1B HF upload at ~45 MB/s is ~92 s. At 1B 60% MFU, 100 steps is ~112 s on A100 and
~35 s on H100 SXM: a blocking save is 20% on A100 and 63% on H100; uploads cannot keep up
even on A100 if every 100 steps, creating an unbounded queue and filling the 100 GB JFS
(cache ~57 GB leaves ~43 GB, about 10 checkpoints). Also note the final checkpoint is
already uploaded on free CPU after stopping the GPU, and the workspace persists when the
GPU stops; a mid-run HF upload is not needed for normal account handoff.

**New design:**
* Save locally only; **disable mid-run HF uploads** (`--no-hf 1` or replace uploader with
  a no-op during the run). Upload final (and, after a hard crash, latest local) on free CPU
  via the existing `upload_final_cpu`/attach-to-CPU flow. Keep an option to upload latest
  every N saves only if spot preemption is found to delete the workspace.
* Async snapshot: copy state dict to a reusable pinned CPU buffer on a side stream
  (4.12 GB D2H ~0.2-0.5 s at PCIe rates), then `torch.save` in one background thread;
  atomic temp+rename; never let two saves overlap (skip/merge queued saves). Keep at most
  2 local checkpoints + final.
* Cadence: on A100/H100 reserved use `save-every 500-1000` (A100 10-20 min, H100 ~3-6 min)
  plus `--max-minutes` time-limit save; on RTX spot use 250-500 because of preemption.
  Worst-case lost work is bounded by the interval; final/time-limit save always lands.
* If HF upload is kept (spot/remote fallback), coalesce the queue to keep only the latest
  snapshot, overwrite a single remote path, and rate-limit against measured egress.

**Gain:** eliminates 5-20% wall tax on A100 and potentially 30-60% on H100/RTX with the
current config; after async+no-upload+500 cadence, save overhead is typically <1-2%.
**Effort/risk:** moderate code; low risk if atomic writes and join-before-exit are tested.
**Verify:** instrument `t_save`, D2H copy time, serialization time, MB/s, queue depth,
disk free; `kill -9` + restart from latest checkpoint; compare CE continuity/step; check
final CPU upload works; T4 can measure serialization/background-writer timing and
correctness (Kaggle disk not JFS); JFS write/upload/credit timing is A100/cloud-only.

### 5. Block-chunked sequential data reads + packed one-variant cache (extends #8/#6)

**Mechanism:** `cloud/QUADRILLION-ENDPOINTS.txt` measured **~0.78 s/batch for random JFS
mmap reads** (general cache). `exp22` hides this behind a prefetch thread today (step
~1.8 s), but at target 1.1 s/step the producer must sustain <1.1 s/batch while sharing
4 vCPU with Python/Inductor. Two complementary fixes:

1. **Block-chunked reads (no rebuild required):** producer reads a contiguous block of
   e.g. 1024-4096 rows from the existing mmap/Array into RAM with one sequential slice
   (~40-160 MB at 185 MB/s = 0.2-0.9 s per block, amortized <0.3 ms/sample), shuffles
   sample indices inside the block in RAM, serves batches from it, and prefetches the
   next random block. Random I/O falls by the block size; RAM cost is one block; order is
   a valid randomized block-shuffle (next block random, within-block shuffled).
2. **Packed one-variant cache (optional, free-CPU build):** bake the short/long choice per
   sample at build time (text_drop stays runtime) and store only `codes` + selected
   `toks`. Size per sample = 5,461 + 16,384 = 21,845 B vs current 38,229 B (two toks
   variants): 1.5M = **32.8 GB vs 57.3 GB**; 584,766 = **12.8 GB vs 22.4 GB**; old =
   2.74 GB vs 4.77 GB. Fits 1.5M packed in 180-200 GB H100/RTX host RAM/page cache with
   room to spare; still >31 GB A100 host, so chunked reads remain useful. Also removes
   the `toks_s` random access path (fixes N2's cache requirement for short frac by design).

**Recipe caveat (be honest):** current trainer samples i.i.d. with replacement
(`randint(0,N,bs)`); block-shuffle covers each sample roughly once per epoch and changes
RNG/order. Same images, captions, short-fraction distribution, loss weights, data quality;
likely neutral/better for one epoch, but A/B 50-100 steps and eval CE by scale vs current
sampler. If strict i.i.d. is required, keep runtime sampling and use only chunked readahead
where possible, or accept that packed cache requires one-variant sampling. Start the
producer/prefetch **before** compile/warmup so first blocks warm while Inductor compiles.

**Gain:** 0-5% steady when prefetch already hides I/O; 5-15%+ if/when target step exposes
0.78 s waits or CPU contention; halves cache build/write/disk pressure; enables full-RAM
residency on H100/RTX. **Effort/risk:** medium; risk is silently changing sampling order or
short/long distribution; verify histograms and eval curves. **Verify:** T4 synthetic
1.5M-row mmap/file: time random batch `np.array(cache[idx])` vs chunked slice + in-RAM
batch, verify identical batch tensors for given index order and identical short-frac/
text-drop distributions; A100: log `t_wait`, producer `t_prep`, CPU utilization, JFS
throughput, disk usage, startup; compare fixed-batch CE and 50-100-step loss curve (order
will differ; compare smoothness/eval CE vs step). T4 partial; JFS/1.5M behavior A100-only.

### 6. Portable Inductor Mega-Cache + warm cache (extends #6)

**Mechanism:** PyTorch 2.11 has official
`torch.compiler.save_cache_artifacts()` / `load_cache_artifacts(bytes)` (Mega-Cache),
bundling FXGraphCache, AOTAutogradCache, Inductor, Triton cubin, autotuning and PGO.
Configure `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` on the persistent workspace (or
load artifacts into it); compile once per **exact** environment: same torch version,
Triton version, CUDA runtime, driver, and **GPU device name/model** (A100 cache does not
hit on H100/RTX; sm80/sm90/sm120 separate). Save the artifact on the free CPU compute /
HF, download during `setup`, and load at process start (or on first GPU start if loading
needs CUDA); verify `TORCH_LOGS=+torch._inductor.codecache` reports hits. Compile with the
final chosen config (fast3 + default compile or max-autotune) once, not per account.
Also keep `TORCHINDUCTOR_COMPILE_THREADS` at 4 on A100's 4 vCPU (use more on H100/RTX),
`TORCHINDUCTOR_FX_GRAPH_CACHE=1`, `TORCHINDUCTOR_AUTOGRAD_CACHE=1`; artifact size/compile
memory can be large (T4 probe tiny model artifact 2.2 MB/100 files; production 20-layer x
7-pass graph is much larger; measure and budget disk; fast3 shrinks the graph ~7x).

**Gain:** removes 1-5 min compile per account (1-4% of 1.36 h A100 account; 2-8% of
~45 min H100 account); critical if max-autotune is 10-60 min on 4 vCPU (never run that per
account without cache); no steady MFU change. **Effort/risk:** low-medium; silent cache
misses (wrong driver/torch/GPU/path) and stale cache if model code changes; test a cache
key change intentionally. **Verify:** T4: compile small model, `save_cache_artifacts`,
fresh process + empty cache dir + `load_cache_artifacts`, record compile seconds (expect
near-zero) and CE parity; corrupt/wrong-version test confirms miss; A100/H100: log
`warmup/compile` seconds, cache hit logs, artifact bytes, disk free; cross-account copy
test same SKU only. T4 mechanics measurable; A100/H100 cross-machine same-SKU only.

### 7. Validate/harden existing fast3 (`opt/ncm_fastpath3.py`; extends #2/#4/#5)

**Mechanism:** The all-token packed path is now present as `opt/ncm_fastpath3.py`
(`loss_fn_fast3`; wired via `exp22 --fast3 1 --fastpath 1`, `quad_train --fast3`, and
`bench_mfu_a100.py` modes/parity). It packs prefix (1366 tokens) + all six query blocks
(Q=4,16,64,256,1024,4096; total 6826 tokens) into one tokenwise layer stack: per layer one
LN1/qkv GEMM/xattn LN+q/out GEMM/MLP over all 6826 tokens; per-scale self-attention over
`[prefix_kv[:P_i] | query_kv_i]` (prefix causal once, 6 full query SDPAs; do not merge
into one masked SDPA); final LN+head only on 5461 query/CLS tokens; text xattn KV once.
It is exact because pointwise layers commute with splitting and prefix states never depend
on queries. If profiling ever shows prefix K/V cat copies matter, revisit (they are only
~0.4 GB at 533M bs8; likely <1%, not worth a custom kernel first).

**Remaining hardening before a paid run (concrete gaps found in review):**
* `bf16_res=True` hardcodes `torch.bfloat16`; add **dtype auto** (bf16 on A100/H100/RTX,
  fp16 on T4; never bf16 on T4) and test CE parity; tiny d64/nl2 bf16_res delta was
  1.67e-3, so only keep with production A/B and trajectory check.
* `contig=True` makes query blocks contiguous but **not** prefix `qp/kp/vp` (slices of
  `[B,nh,6826,hd]` with stride `L*hd`); add `.contiguous()` for the prefix causal SDPA too
  when contig is on, and A/B flash/cuDNN.
* fast2 still ignores `bf16_res`/`contig`; keep fast2 only as fallback, prefer fast3.
* Per-shape SDPA dispatch is not in fast3 yet (N7/N8); integrate only if it doesn't
  introduce graph breaks/recompiles.
* The T4 probe snippet in MFU-ACTIONS-10 imports `ncm_fast3`; use `ncm_fastpath3`
  (or alias) so T4 parity runs actually test it. `bench_mfu_a100.py` already imports
  `ncm_fastpath3` and includes fast3 parity/eager/compile modes.
* Guard `assert tc_nl >= nl` and `nh` divisibility (see §0 config bug).

**Gain:** **1.04-1.12x** over fast2+compile (standalone 1.06-1.18x; exact FLOPs already
-4.63% vs production; fast3 adds large-M GEMMs, 7x fewer tokenwise kernel launches / layer
loops, smaller compile). If profiler shows scales 2-16 time share <5%, expect only 2-5%.
**Effort/risk:** implementation already written; remaining effort low-medium; medium risk:
K/V cat memory, compile tracing 7 SDPA branches, strided query slices, parity/VRAM
validation. **Verify:** CPU full 7-scale tiny parity (done: prototype delta 0; repo
`_test_fast3_cpu.py` d64/nl2: fast3 delta 5.96e-5, bf16_res 1.67e-3); T4 fp16
d512/L6/bs4 or d1024/L16/bs1 parity ≤1e-4, compile time, kernel count/step, relative step
A/B; A100 fixed-batch CE ≤1e-4, 100-step A/B, peak alloc/reserved, profiler kernel count,
`TORCH_LOGS=graph_breaks,recompiles`. T4 measurable for parity/direction; A100/H100 for
final speed/VRAM.

### 8. Per-shape SDPA dispatch incl. cuDNN short-Q + xattn K=16 (extends #3)

**Mechanism:** `exp22 --sdpa cudnn` forces one backend for the entire call; if cuDNN has
no kernel for tiny scale-1/scale-2 or xattn K=16 it can error/fallback, and if flash is
slow for short Q you lose. New public evidence: PyTorch issue #208292 (Dec 2026) measured
on A100 80GB bf16: FlashAttention-2 is **1.4-2x slower than cuDNN** for `seqlen_q <= 64`
when batch/head parallelism is high, because FA uses a 128-row query block; cuDNN
attention support matrix allows SM80+ bf16 bprop with head_dim ≤128 (80/96 qualify).
Our first-wave scale passes include Q=4,16,64 (scales 2/4/8), plus 256/1024/4096; prefix
causal is L=1366; xattn has K=16 (Q=L tokens). Probe exact shapes at **B=bs**, both
production non-contiguous q/k/v and `.contiguous()`, for `auto/flash/mem_eff/cudnn/math`
and for xattn; record names (`flash_fwd`, `fmha_cutlass`, `cudnn`, `softmax`+`bmm`).
Consider cuDNN only for short-Q/large-batch shapes and flash/cuDNN for long-Q; do not use
PAD128 unless hd80/96 flash is >1.6x/1.33x slower than padded hd128 (PAD adds 60%/33%
attention FLOPs). If per-call backend context breaks Inductor tracing, either use the
global winner or split the few small passes outside the compiled region; verify logs.

**Gain:** 0-4% total if only small scales/xattn improve (small scales are 6.3% of token
GEMM FLOPs, but latency-bound; xattn is 0.13% FLOPs but 20 layers of launches); up to
10-20% if default backend is wrong for scale64 hd80/96. **Effort/risk:** low-medium;
backend dispatch/fallback per shape; cuDNN availability differs by driver/torch; parity
is same math (bf16 softmax rounding ~1e-5). **Verify:** per-shape microbench fwd+bwd with
CUDA events, B=bs and B=1, contig True/False, kernel-name profile; compare CE fixed batch;
check graph breaks/recompiles; T4 can test dispatch logic/contiguity/mem_eff vs math and
parity but has no flash/cuDNN (sm75), so A100/H100-only for real backend speed.

### 9. CUDA Graph Trees / safe graph capture (extends #10)

**Mechanism:** Use `torch.compile(mode="reduce-overhead")` (or
`max-autotune-no-cudagraphs` + a graph wrapper) only after default compile + fast3 are
stable. Prefer PyTorch **CUDAGraph Trees** behavior (single shared memory pool across
forward/backward captures; separate graphs duplicate activation pools; docs warn separate
CUDA graph pools can add large memory). For training: keep the compiled loss call whole
(fwd+bwd), call `torch.compiler.cudagraph_mark_step_begin()` before each step if needed,
don't retain the returned loss tensor across steps (log/clone before next replay), and
keep static shapes/buffers. For a manual `torch.cuda.CUDAGraph`, capture fwd+bwd (not
*only* forward) with preallocated static input/`.grad` buffers, `zero_grad(set_to_none=False)`,
copy batches into static inputs, run optimizer/clip outside the graph; add event sync so
data copy is not captured. At bs8 533M peak reserved was 84.6/85.9 GB: test at bs4 first
(533M/1B) and only try bs8 if peak has margin; graph trees still need live-output
discipline. Measure CPU gaps first: if after compile GPU is >95% busy and CPU self time
<5 ms/step, skip (gain ~0).

**Gain:** **1-4% after compile** (removes remaining launch gaps on 4-vCPU A100); 5-9% only
if still launch-bound/eager (repo measured 1.09x on RTX with graph; 7.5k launches/step).
On H100/RTX with more vCPU/compile fusion, upside smaller. **Effort/risk:** medium;
memory pool/VRAM OOM, static-address hazards (outputs overwritten, stale grads), compile
interaction; CE should match (graph replay ~5e-6 in repo). **Verify:** CE/grad trajectory
over 20-50 steps (same batches) vs eager; kernel count and CPU gaps via profiler; peak
allocated/reserved; two repeats; test replay after checkpoint resume; bs4 first;
T4 verifies capture/parity/mechanics (expected ~0 gain); A100/H100 VRAM/speed only.

### 10. Inductor/BLAS tuning knobs (extends #5/#10)

**Mechanism:** After `compile default` + fast3, test:
* `mode="max-autotune-no-cudagraphs"` with `options={"epilogue_fusion": True}` (PyTorch
  docs: epilogue fusion requires max-autotune; it can fuse pointwise epilogues such as
  add/GELU into Triton GEMM templates—not cuBLAS). Do not use plain `max-autotune`
  (cudagraph pool risk); measure compile time on 4 vCPU (can be 10-60+ min) and cache with
  Mega-Cache; only worth it if cached once and >2-3% gain.
* `TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1` (search Triton pointwise/reduction kernel
  configs without full max-autotune; cached `best_config`); `TORCHINDUCTOR_COMPILE_THREADS`
  match host (4 A100, more H100/RTX); `TORCHINDUCTOR_FX_GRAPH_CACHE=1` /
  `AUTOGRAD_CACHE=1` (already default/available; verify hits).
* Try `torch.backends.cuda.preferred_blas_library("cublaslt")` (if supported by installed
  torch) and/or cuBLASLt bias epilogue; compare A100 cuBLAS vs cuBLASLt per key GEMM shape
  (M=bs*6826, K/N=d,4d; and small scales); keep `allow_bf16_reduced_precision_reduction=True`
  default. Verify CE parity (same bf16 accumulation contract as cuBLAS is not guaranteed
  bitwise; check <=1e-4).
* Do not chase `torch.set_float32_matmul_precision` (no effect on bf16 GEMMs) or
  `cudnn.benchmark` (no convs).

**Gain:** **0-3%** after default compile/fast3 (cuBLAS is already near peak on large M;
epilogue fusion may help residual/GELU but Triton GEMM can be slower than cuBLAS on
A100); honest expectation ~0-2%; compile-time cost is the real risk. **Effort/risk:**
low-medium; medium compile-burn/cache-size risk; revert if no >2-3%. **Verify:** same
fixed-batch 100-step A/B protocol, `TORCH_LOGS=recompiles` clean, compile/cache seconds
and sizes, CE delta, peak VRAM; T4 can validate compile mechanics/cache but its fp16
dispatch/Triton differs; A100/H100 gain only.

### 11. Host/launch/monitor micro-hygiene (extends #8)

**Mechanism:**
* `quad_train.py` hardcodes `--log-every 10`; each log step calls
  `torch.cuda.synchronize()` and `float(loss)`, draining the pipeline every ~10 s (1B) or
  ~12-18 s (533M) and exposing CPU dispatch gaps. Use `--log-every 50-100` and/or keep a
  GPU-side loss sum, read only at log steps; don't call `synchronize()` just to time a
  log line (CUDA events can measure step time without a host stall).
* Monitor polls with `time.sleep(30)` (`quad_train.py` line ~330); after the trainer
  exits/TIME_LIMIT, GPU stays running up to 30 s (average ~15 s) before stop. Poll every
  5 s when near target/exit, or have the GPU wrapper signal STOP; saves ~15-30 s/account
  (~0.5-1.5% of a 45 min H100 account; ~0.5% A100), and avoids overshoot past budget.
* Start the data producer/prefetch before compile/warmup so random/JFS first batches and
  page cache warm during compile; currently prefetch starts after warmup.
* On 4-vCPU A100, try pinning main Python thread and producer thread to different cores
  (`os.sched_setaffinity`/`taskset` if available) and test `OMP_NUM_THREADS` /
  `torch.set_num_threads` 1-2 vs 4; avoid oversubscription with the producer and
  Inductor threads. Keep `TORCHINDUCTOR_COMPILE_THREADS=4` only for compile.
* Use D2H/H2D pinned staging + side stream (Action 8), avoid per-step `.cpu()`/`.item()`
  and `bool(mask.any())`; `exp22` CPU mask is okay but pinned batch staging removes
  pageable stalls.

**Gain:** 1-4% wall from fewer syncs/CPU contention; monitor stop ~0.5-1.5% account;
prefetch-during-compile hides first batch/startup. **Effort/risk:** low; affinity/OMP can
backfire—A/B with `t_wait` and CPU gaps. **Verify:** count `cudaDeviceSynchronize`/step,
record Chrome trace CPU gaps, `t_wait`, stop timestamp vs process exit; T4 can measure
host dispatch/prep/sync mechanics; monitor/JFS/GPU-idle is cloud/A100-only.

### 12. Custom Triton/fused kernels (profile-driven only)

**Mechanism:** Inductor already emits fused Triton reduction/pointwise kernels for
LN/GELU/add—the T4 probe cache contains `triton_red_fused_native_layer_norm_0`,
`triton_poi_fused_addmm_gelu_view_2`, `fused_addmm_native_layer_norm_view_1`. So
"residual+LN+GELU" is largely covered by compile; only target remaining unfused buckets:
* residual add after `out_proj`/MLP GEMM (epilogue fusion via Triton template / max-autotune
  in N10, not a standalone kernel);
* xattn: 16-key SDPA per layer per token block; test plain `bmm+softmax`/math vs SDPA and
  a fused Triton kernel that computes 16-key attention (softmax/AV) without a separate
  launch; keep q/out GEMMs cuBLAS; expected small;
* fused LN+GEMM prologue (persistent kernel) only if profiler shows LN >5% after compile;
  complex and can hurt GEMM efficiency;
* **skip fused CE/Liger**: head is 0.04% FLOPs; K=256, L=5461, bs8 logits ~22 MB bf16; CE
  is tiny and not a memory bottleneck.
**Gain:** 0-3% after compile (honest: likely <1% on A100 where cuBLAS/flash dominate;
possibly 1-2% for xattn if launch overhead remains). **Effort/risk:** high / medium-high
(Triton tuning, parity, compile fragmentation, maintenance). Only start if profiler shows a
specific non-GEMM/non-attention bucket >5%. **Verify:** profiler bucket before/after,
kernel count/launch time, CE parity ≤1e-4, compile/recompile stability; T4 can develop and
check parity/Triton functionality (sm75 Triton exists in probe cache); A100/H100 perf only.

### 13. 8-bit Adam / bf16 optimizer states / selective recompute evaluation

**Mechanism and honest verdict:**
* **8-bit AdamW** (bitsandbytes installed 0.51.0 on Quadrillion A100) cuts optimizer states
  from ~2 x 4.12 GB = 8.24 GB to ~2.06 GB for 1B (saves ~6 GB) but adds quant/dequant/time
  per step and changes optimizer state numerics. On 533M saves ~3 GB. It is **not a speed
  lever**; only consider if it unlocks compile/graph at 1B bs4 or a speculative 1B bs8 on
  96GB (which also needs bf16_res + fast3; estimate ~82-88 GB, very tight, no compile/
  graph margin). Verify optimizer step time, first 50-100 step CE/grad norm, fixed-batch
  parity vs fused AdamW; revert if trajectory drifts or step slows. T4 partial (bnb
  support on sm75 uncertain); A100 capacity/numerics only.
* **bf16 Adam states / manual optimizer** saves ~4 GB but is numerically weaker than 8-bit
  blockwise; reject unless memory emergency. Fused AdamW already optimal for speed.
* **Selective activation recomputation** (checkpoint one sublayer, e.g. MLP) trades +8-12%
  extra FLOPs for ~15-25% activation memory; full checkpoint +25-33%. Only useful to avoid
  a bs2 fallback or a crash; never for MFU chase. Prefer **scale-wise backward** (exact,
  no extra FLOPs, peak ~max pass ~75% activations, saves ~11-13 GB at bs4 1B / bs8 533M)
  if memory truly blocks bs4/bs8 (first-wave Action 9), then bf16_res/fast3 first.
* **Do not save optimizer state** in checkpoints for speed (2x file size/write); current
  reset of AdamW momentum on resume is a known trajectory change, so don't make it worse.

**Gain:** 0% (or negative) wall time; memory headroom only. **Verify:** peak memory,
optimizer/clip ms, CE curve vs baseline, resume; T4 can test tiny parity/memory scaling,
A100-only for capacity/numerics.

---

## 3. Hardware specs, VRAM feasibility, and account economics

### 3.1 Datasheet specs (dense bf16; no sparsity) and observed Quadrillion offers

| Offer (observed 17-18/12) | $/h (offer) | BF16 dense TF | BW GB/s | VRAM | Host (vCPU/RAM) | 533M bs8 | 1B bs4 | Realistic MFU vs A100 (estimate) |
|---|---:|---:|---:|---:|---|---|---|---|---|
| `a100x1-4c32g` A100 80GB on-demand | $2.84 | 312 | 2,039 | 80GB | 4 / 32GB | fits tight (84.6 GB reserved measured) | fits (~63-66 GB est.) | baseline 1.0x |
| `a100x1-12c170g` A100 80GB reserved ($3.14, free 10) | $3.14 | 312 | 2,039 | 80GB | 12 / 170GB | fits | fits | **1.0-1.1x** (host/data benefit; costs +10.6%) |
| `h100x1-24c256g` H100 80GB reserved (free 32) | $5.04 | **989.4 SXM / 756 PCIe** | 3,352 / 2,039 | 80GB | 15 / 200GB (line name says 24c256g) | fits | fits | **0.75-0.95x** (probe board) |
| `rtx_pro_6000x1-32c256g` 96GB spot | **$2.87** | 503.8 | 1,792 | 96GB | 32 / 180GB | fits | fits; bs8 only with bf16_res+fast3(+8bit), tight | **0.7-0.9x** (spot stable? verify) |
| same RTX PRO 6000 on-demand | $5.54 | 503.8 | 1,792 | 96GB | 32 / 180GB | fits | fits | 0.7-0.9x (too expensive per credit) |
| L40S 48GB (rate $3.59; offer not always listed) | $3.59 | 362.05 | 864 | 48GB | unknown | **no** (bs4 fits) | **no** (bs2 ~38-40GB marginal) | lower at bs2; reject for 1B bs4 |
| L4 24GB spot/rate | $0.70 / $1.14 | 121 | 300 | 24GB | 8-32 / 32-128GB | **no** (bs2 maybe ~20GB) | **no** (bs1 ~26GB est. before ckpt) | memory-bound; reject |
| RTX PRO 6000 x2 spot | $4.89 ($2.445/GPU-h) | 2×503.8 | 2×1,792 | 2×96GB | 48 / 512GB | fits | fits | optional: 17% cheaper/GPU-h than x1 spot; DDP allreduce overhead/PCIe unknown |
| A100 40GB (rate $2.17; **not in offers list**) | $2.17 | 312 | 1,555 | 40GB | maybe 4/32 | **no** bs8 (bs4 ~35-39GB) | **no** bs4; bs2 ~39-42GB marginal / bs1 | lower batch/MFU; only if offer appears |

Sources: NVIDIA A100 datasheet (SXM 312 TF, 2,039 GB/s; PCIe 1,935 GB/s);
NVIDIA H100 architecture whitepaper (SXM5 989.4 TF / 3.35 TB/s, PCIe 756 TF / 2.04 TB/s);
NVIDIA RTX PRO 6000 Blackwell architecture PDF (96GB GDDR7, 1,792 GB/s, 503.8 TF BF16
dense FP32-accumulate, 188 SM, 600W); NVIDIA L40S page (362.05 TF, 48GB, 864 GB/s);
NVIDIA L4 page/datasheet (121 TF BF16/FP16 dense, 24GB, 300 GB/s). Prices/offers are from
`cloud/QUADRILLION-ENDPOINTS.txt` as observed 17-18/12; verify live—billing may use offer
price or subscription table (h100 5.99, rtx_pro_6000 5.20), and "spot" preemption/workspace
persistence is not tested here.

**VRAM estimates (from docs + plan; not re-measured on GPU):** 533M bs8: ~53.4 GB fp32
saved activations + 8.5 GB base + transient/allocator → measured 84.6 GB reserved;
bf16_res -6.8 GB, fast2/fast3 -~3-3.5 GB → still ~52-55 GB alloc, so L40S 48GB likely
still short at bs8. 1B bs4 (valid nl27/tc27): ~42.7 GB activations + 16.5 GB base +
4-6 transient ≈ **63-66 GB**; bf16_res -~5.3 GB, fast3 -~2.5 GB → ~56-59 GB, fits
80/96GB, **not** 48GB. L40S 1B bs2: ~18-20 GB activations + 16.5 base + 3-5 transient
≈ 38-42 GB, marginal/tight; L4 1B bs1: ~26 GB before checkpointing >24GB → infeasible
without full recompute.

### 3.2 Updated 1B account table (0.1 epoch = 150k images = 37,500 steps bs4)

Formula: `hours = 7.7178e18 / (peak_TF * 1e12 * MFU) / 3600` (valid 1B = 51.452 TF/sample);
`accounts = hours / useful_h`, where `useful_h = $4 / $/h - 2.5 min overhead` (uses current
2.5 min reserve; with N4/N5/N6 this overhead can shrink). These are **paper estimates at
equal MFU** based on the valid 1B config (51.452 TFLOP/sample, T=7.7178e18 FLOP per 0.1
epoch); apply the MFU haircut
in §3.1 for a new GPU. 0.5 epoch = 5x, 1.0 epoch = 10x. (Legacy 52.52-based figures are
2.0% higher: A100 60% was 8.6, now 8.4.)

| GPU / offer | Peak TF | $/h | Useful h/account | 1B bs4 feasible? | Accounts @55% / 60% / 65% / 70% | Notes |
|---|---:|---:|---:|---|---|---|
| A100 80GB 4c32 on-demand | 312 | 2.84 | 1.37 | yes | **9.1 / 8.4 / 7.7 / 7.2** | now 39.2% = **12.8**; baseline |
| A100 80GB 12c170 reserved | 312 | 3.14 | 1.23 | yes | 10.1 / 9.3 / 8.6 / 8.0 | same MFU loses 10%; needs >+11% MFU to win |
| H100 80GB SXM reserved | 989.4 | 5.04 | 0.75 | yes | **5.2 / 4.8 / 4.4 / 4.1** | best if SXM; probe board |
| H100 80GB PCIe reserved | 756 | 5.04 | 0.75 | yes | 6.9 / 6.3 / 5.8 / 5.4 | still better than A100 if MFU >~45% at A100 60% |
| RTX PRO 6000 96GB spot | 503.8 | 2.87 | 1.35 | yes | **5.7 / 5.3 / 4.8 / 4.5** | if spot stable; otherwise od 11.4/10.4/9.6/8.9 |
| RTX PRO 6000 96GB on-demand | 503.8 | 5.54 | 0.68 | yes | 11.4 / 10.4 / 9.6 / 8.9 | ~2x worse per credit; avoid unless spot unavailable |
| A100 40GB (if offered) | 312 | 2.17 | 1.80 | bs4 **no**; bs2/1 only | 6.9 / 6.4 / 5.9 / 5.5 paper-only | bs2 ~39-42GB marginal; lower MFU at bs1/2 → likely ~8-9 |
| L40S 48GB | 362.05 | 3.59 | 1.07 | **no**; bs2 marginal | 10.0 / 9.2 / 8.5 / 7.9 paper-only | 864 GB/s + bs2 lower MFU → worse |
| L4 24GB spot | 121 | 0.70 | 5.67 | **no** | 5.7 / 5.2 / 4.8 / 4.5 paper-only | bs4 OOM; full ckpt +33% FLOPs + bandwidth/batch loss → much worse |
| RTX PRO 6000 x2 spot | 2×503.8 | 4.89 | 0.78 wall h (2 GPUs) | yes (2×bs4) | ~5.0 / 4.6 / 4.2 / 3.9 theoretical | optional: 17% cheaper/GPU-h than x1 spot; DDP allreduce/PCIe overhead may erase gain |

Key comparisons at **equal MFU**:
* A100 80GB 60% = **8.4 accounts**; A100 55% = 9.1; A100 65% = 7.7.
* H100 SXM at 60% = **4.8**, at 55% = 5.2, at 65% = 4.4 → **3-4 fewer accounts per
  0.1 epoch than A100 at 60%** (15-20 fewer per 0.5 epoch). Even if H100 only reaches 45%
  absolute MFU, it needs **~6.4 accounts**, still better than A100 60% (8.4) and A100 65%
  (7.7). If H100 is PCIe (756 TF) at 50% = 7.6 accounts, roughly A100 65% but with less
  A100 tuning; at 55% = 6.9.
* Break-even MFU vs A100 60% (same formula; independent of TFLOPs): H100 SXM needs only
  **>34.4%**; H100 PCIe **>45.0%**; RTX 6000 spot **>37.1%**; RTX on-demand **>74.7%**
  (unlikely). If H100 is billed at the subscription table 5.99 instead of 5.04 (useful
  ~0.63h), break-even SXM rises to ~41% (still likely; 60% MFU gives ~5.8 accounts).
* RTX PRO 6000 spot at 55% = 5.7 accounts (~3.4 fewer than A100 9.1); at 45% ~7.0;
  at 40% ~7.9 (near A100 60%); spot stability and 180GB host benefits are the main
  uncertainties. The repo already measured 337-350 TF cuBLAS bf16 on RTX PRO 6000
  (≈67-70% of 503.8 dense) and 7.5k launches/step on an earlier model, so 45-60% end-to-end
  MFU with compile/fast3/graph is plausible but unmeasured for 1B.
* **A100 12c170 reserved only wins if the 4-vCPU host is costing >11% MFU** (e.g., 4c at
  55% vs 12c at >61%). After compile+fast3+pinned/chunked data, 4 vCPU dispatch pressure
  should drop substantially; measure before paying the 10.6% higher rate. A100 40GB is
  paper-attractive only at bs4; 1B bs4 doesn't fit and 40GB offers were not observed.
* **L4/L40S:** despite attractive L4 spot $/TF, 24GB cannot hold 1B bs4 (or even bs1
  without full recompute) and L40S 48GB cannot hold 1B bs4; their lower bandwidth
  (300/864 GB/s) and small-batch/recompute penalties erase the apparent $/TF advantage.
  Do not spend a gate run on them for the 1B target; L4 is only a 533M bs1-2 curiosity.
* **Multi-GPU offer:** RTX PRO 6000 x2/x4 spot has ~15% lower $/GPU-hour than x1 spot
  (x2 $4.89/h = $2.445/GPU-h) and more host RAM/vCPU, but DDP must allreduce 4.12 GB of
  gradients per step (PCIe/possibly no NVLink) and has sync/bucket overhead; test only
  after single-GPU is stable, and only for 1B bs4/GPU (per-GPU memory same 96GB). H100/A100
  x2/x4 have the same per-GPU hourly rate as x1 (no account saving; only calendar speed).

**Hardware recommendation (free credits, no spending):** Run one cheap gate on A100
(10-15 min, after free fixes/cache) to measure the optimized config; then probe an
**H100 80GB reserved** instance (free_gpus 32) for board SKU (`nvidia-smi`), MFU, cache
key, and data behavior. If it is SXM5 and MFU >~35-40% at the optimized config, use H100
reserved as the primary 1B engine; if PCIe, compare its measured accounts against **RTX
PRO 6000 96GB spot** (verify spot non-preemption/workspace persistence and actual billing
on a short run); use RTX spot if stable (it also fits 1.5M packed cache in RAM and has
32 vCPU), otherwise stay on A100 4c32 on-demand. Avoid RTX on-demand, L40S, L4, A100 12c
(unless measured host gain >11%), and multi-GPU until single-GPU is saturated.

---

## 4. Where to cut next (ordered workflow)

1. **Free/zero-risk fixes first (no GPU needed):** add `assert tc_nl >= nl; assert nh
   divides d` and confirm the valid 1B config (d1536/nl27/tc27, 51.452 TF/sample); fix
   `with_short` cache gate (N2); move `zero_grad` before forward (N3); set `--log-every 50+`,
   stop mid-run HF uploads, implement async/coalesced checkpoint + 500-step cadence (N4);
   fix T4/A100 parity/utils and prepare block-chunked/packed data path (N5); test
   Mega-Cache on T4 (N6). This should remove the largest avoidable account waste before
   touching a kernel.
2. **One A100 gate (~10-15 min, reuse existing `exp/bench_mfu_a100.py` + extend it):**
   measure SDPA kernel names/time for all 7 scales + xattn at B=bs with contig/backends
   (N8), check fast2/fast3 parity and peak memory, time `_save`/JFS write/upload, log
   `t_wait` and CPU gaps, verify cache hits and CE. Do not run max-autotune per account.
3. **Validate/harden the existing fast3 (`opt/ncm_fastpath3.py`) + dtype-aware
   bf16_res/contig + prefix-contig fix + per-shape dispatch (N7+N8);** compile default,
   then try CUDA Graph Trees at bs4 (N9), then Inductor/BLAS knobs only if a profile
   bucket justifies them (N10); custom Triton only if >5% bucket remains (N12). Reject
   8-bit Adam/recompute for speed (N13).
4. **Then choose hardware from measured MFU, not datasheet promises (N1):** benchmark
   H100 reserved vs RTX spot with the same fast3+compile config and account-overhead
   fixes; locks the best config into `cloud/quad_train.py` presets so no account runs a
   stale config.

**Account-saver order (approx., per 0.1 epoch 1B):** hardware switch (H100 SXM or RTX
spot): -3 to -4 accounts at equal/realistic MFU; checkpoint/cache-gate/data fixes: -0.5 to
-1.5 accounts (and prevent catastrophic misses); fast3+compile/backend/graphs: ~1.2-1.5x
speed → -1.5 to -2.5 accounts on the chosen GPU; all A100 micro-knobs after that are
diminishing (0-3% each, likely <0.5 account).

---

## 5. Uncertainty and honest diminishing returns

* **No new GPU measurements here:** fast3 CPU parity is exact and memory-pack count
  confirmed, but A100/H100/RTX absolute MFU, SDPA backend speeds, cuDNN short-Q benefit,
  compile/graph gains, JFS write speed, and 1B bs4 actual peak are estimates until the
  gate runs. The 1.5M dataset is not yet on HF (584,766 rows currently; `1b_general`
  target uses N=1500000 once uploaded).
* **H100 offer is ambiguous:** SXM5 (989 TF, 3.35 TB/s) vs PCIe (756 TF, 2.04 TB/s) is a
  31% peak difference; offer name says `24c256g` while line says 15 vCPU/200GB. Probe
  `nvidia-smi`/torch device properties before committing accounts; both are still likely
  better than A100 per account if MFU >~35-45%. Billing might use the $5.04 offer rate or
  the $5.99 subscription table; accounts shift ~15-20% in the worst case, still favorable.
* **RTX spot risk:** "spot" may be preemptible or stock-limited; on-demand at $5.54/h is
  not attractive. The measured cuBLAS 337-350 TF is on a small model; 1B/head_dim96
  flash/cuDNN on sm120 needs a real gate. Workspace persistence on spot preemption should
  be verified; if not guaranteed, keep a coalesced latest-cache upload fallback.
* **A100 65% remains stretch:** after all exact optimizations, central A100 is ~55-62%;
  65% requires high-end GEMM (~85%), attention (~60%), and <=7-10% residual overhead
  simultaneously. On the current measured eager baseline, compile/fast3/backend must
  deliver the bulk; post-compile micro-optimizations are small.
* **Training-recipe risk in data path:** block-shuffle/one-variant cache changes RNG/order
  and bakes short/long per sample; data quality is unchanged (same images/captions/filter,
  same loss weights) but A/B eval CE by scale and loss curves before switching 1B runs.
* **Cache portability risk:** Mega-Cache keys include torch/Triton/CUDA/GPU model; a
  driver/CUDA/torch change silently misses (and burns GPU compile time). Verify hit logs
  on each SKU; never copy A100 cache to H100/RTX. `load_cache_artifacts` on CPU compute vs
  GPU startup needs one test; fallback is loading/warming on GPU at startup.
* **Do not over-invest:** after fast3 + compile + winner SDPA + graphs + I/O hygiene,
  custom kernels, 8-bit optimizer, max-autotune, and selective recompute are at best
  0-3% each and often negative; the next real jump would require changing architecture,
  precision (FP8, disallowed), or data/recipe (disallowed). Use remaining effort on
  hardware-per-credit and eliminating fixed per-account waste instead.

---

## 6. Compact verification kit / exact checks for the next GPU session

1. **Fast3 CPU parity (done here; rerun after edits):** full 7 scales tiny d=16/nl=1/bs2
   compare `E6.loss_fn`, `NF.loss_fn_fast`, `NF2.loss_fn_fast2`, `fast3` with
   `scale_weight="equal"`; expect CE delta ~0 fp32. Repo actual: `opt/ncm_fastpath3.py`
   and `cloud/_test_fast3_cpu.py` (d64/nl2 bf16: fast3 delta 5.96e-5 vs E6; fast3_bf16res
   1.67e-3; contig identical). On T4 fp16 use d=512/L6/bs4 or d=1024/L16/bs1; expect
   |dCE| <=1e-4 and finite; the MFU-ACTIONS-10 T4 probe snippet imports `ncm_fast3`—change
   it to `ncm_fastpath3` (or alias) so it actually tests the repo file;
   `bench_mfu_a100.py` already includes fast3 parity/eager/compile modes.
2. **SDPA per-shape probe (A100/H100, extend `bench_mfu_a100.py`):** for B=bs, shapes
   (Q,K,hd,causal): `(4096,5462,80,F)`, `(1366,1366,80,T)`, `(1024,1366,80,F)`,
   `(256,342,80,F)`, `(64,86,80,F)` and 1B hd96 counterparts, plus xattn `(Q=6826,K=16,hd)`; test
   `auto/flash/mem_eff/cudnn/math`, q/k/v production-strided vs `.contiguous()`, and
   record ms fwd+bwd + kernel names. T4 can only test mem_eff/math/contig.
3. **Checkpoint/CPU micro (T4 + A100):** `t0; torch.save(state_dict,"/tmp/ckpt.pt");
   sync; t_save`, plus pinned D2H snapshot copy time; verify background thread writer and
   resume. On Quadrillion record `du`, JFS write MB/s, upload MB/s, queue depth, disk free.
4. **Cache test (T4):** compile small fast2/fast3+compile graph, save artifacts with
   `torch.compiler.save_cache_artifacts()`, start fresh process with new
   `TORCHINDUCTOR_CACHE_DIR`, `load_cache_artifacts`, time warmup; check
   `TORCH_LOGS=+torch._inductor.codecache` hit logs and CE parity; confirm wrong
   GPU/torch misses.
5. **Step profile checklist (A100 gate):** eager E6 vs fast/fast2 vs fast3+eager vs
   fast3+compile default vs +winning SDPA vs +bf16_res/contig vs +graph (bs4 first);
   log step/s, MFU, alloc/reserved, CE fixed/last, compile/warm seconds, kernel count,
   CPU self/gaps, `t_wait`, `t_save`, data producer time, SDPA kernel names, cache hits;
   two repeats to beat session noise.
