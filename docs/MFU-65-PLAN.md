# MFU-65-PLAN — NCM 533M / 1B on A100 80GB (bf16, parallel prefix-LM)

Research/review only: no GPU jobs were run for this document. Everything below is either
(1) measured in this repo's existing logs/docs, (2) computed locally on CPU (FLOPs,
saved-tensor/activation memory with `saved_tensors_hooks`), or (3) an explicit estimate.
Estimates are labeled; do not treat them as measured.

Scope: keep the NCM paradigm (parallel prefix-LM, 7 scale passes), keep bf16 (no fp16),
do not change model equations. Levers below are implementation/precision/memory/tooling.

---

## 0. TL;DR (honest verdict)

* **Baseline MFU is 39.2%, not 44%.** The `~31 TFLOPs/sample` estimate is ~12% high.
  Correct analytical training FLOPs (fwd+2x bwd, same convention as PaLM MFU):
  * **533M** (d=1280, nl=20, nh=16, tc_nl=20): **27.78 TFLOP/sample**
  * **1B** (d=1536, nl=28, nh=16, tc_nl=24): **52.57 TFLOP/sample** (ratio **1.89x**)
  * At the measured 0.55 step/s, bs8 (533M): `27.78e12 * 8 * 0.55 = 122.2 TF/s` =
    **39.2% of A100's 312 TFLOPS bf16 dense peak**. (`opt/ncm_fastpath.py::flops_per_sample`
    already returns 27.74 / 52.52, missing only the negligible xattn SDPA ~0.13%.)
  * `docs/PLAN-1B-ACCOUNTS.md` tables (31 / 57.9 TFLOP/sample, 44%, 3.50 samp/s at 65%)
    should be corrected: **65% = 203 TF/s = 7.31 samp/s for 533M** (0.914 step/s bs8,
    1.095 s/step, **1.66x faster** than today) and **3.86 samp/s for 1B** (bs4 -> 1.036 s/step).

* **65% is at the edge of what an A100 can do for this workload**; it is not a routine
  compile win. Worked ceiling (533M FLOPs shares: GEMM 72.4%, attention 27.5%):
  * GEMM 80% + attention 55% + 10% non-GEMM overhead -> **64.1% MFU**
  * GEMM 85% + attention 60% + 10% overhead -> **68.7%**
  * GEMM 85% + attention 55% + 15% overhead -> **62.9%**
  * 65% needs roughly **GEMM ~80-85%, attention ~55-60%, and <=10% residual overhead**
    simultaneously. Realistic central outcome after the P1 items: **52-62% MFU**
    (1.33-1.6x wall-time); 65% is a stretch target that depends on how bad eager overhead
    and the current SDPA kernel turn out to be when profiled.
  * Reference: PaLM 540B reported 46.2% MFU (TPU v4), Megatron-Turing 530B 30.2% (A100),
    GPT-3 21.3%; Llama 3 405B **38-43% MFU on H100**. 65% would be exceptional, and this
    model has a **much higher attention share (24-28%)** and **hd=80/96** (non-power-of-2).

* **Recommended path (in order):**
  1. **P0 diagnostics (~10 min GPU):** verify which SDPA backend actually runs (flash vs
     efficient vs math vs cuDNN), profile 1 step, log `max_memory_allocated`/`reserved`,
     fix CUDA allocator env var (trainer only sets the HIP one).
  2. **P1a `torch.compile` on the exact-math fast path** (`opt/ncm_fastpath.loss_fn_fast`,
     precomputed xattn K/V, safe warmup/fallback, `TORCHINDUCTOR_CACHE_DIR` in workspace).
     Biggest single lever: **expect 1.15-1.4x** (A100 launch/elementwise overhead; PyTorch's
     A100 AMP benchmark averaged +51% across 163 models, but our large GEMMs are already
     cuBLAS so the upside here is mostly fusion/launch, not GEMM replacement).
  3. **P1b attention:** contiguous q/k/v + pick the fastest backend per shape (test
     `FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION`; cuDNN supports SM80+ with
     bprop head_dim<=128, but PyTorch only defaults it on H100+). **0-15%** if flash is
     already selected; potentially much more if profiling finds a math fallback (that would
     also explain OOMs via L^2 attention matrices).
  4. **P1c bf16 residual stream / kv cast** (`x = x.to(bf16)` at `encode_prefix_xattn` entry;
     kv to bf16). Exact same model in bf16 AMP, halves ~13.6 GB of fp32 saved activations at
     533M bs8 -> **saves ~6.8 GB** and removes casts; **0-6% speed**, big memory win.
     A/B and check CE parity (earlier RTX note: compile+ln_bf16 broke a fusion and was
     0.88x, so test, don't assume).
  5. **P1d `fast2` prefix-once** (`opt/ncm_fastpath2.loss_fn_fast2`): mathematically exact,
     **-6.3% GEMM tokens / -2.5% attention pairs (~5% FLOPs, ~6% activation memory)**;
     integrate behind a flag after compile works; test compile compatibility (KV cats).
  6. **P2 only if memory blocks 1B bs4:** prefer **scale-wise backward** (identical math,
     peak activations 100% -> ~75%, no extra FLOPs) over full gradient checkpointing
     (+~25-33% recompute hurts MFU). Keep fused AdamW, keep bf16, skip CE fusion/Liger
     (head is 0.0% of FLOPs), skip dropout changes (dropout is already inert in the
     custom forward — see §2).

* **Measure first:** (a) actual SDPA backend + microbench per backend for hd=80/96 and
  scale-64 shapes; (b) `torch.profiler` one eager step (kernel names + CPU/GPU gaps);
  (c) 100-step A/B: eager baseline vs fastpath eager vs fastpath+compile default vs
  +contiguous/backend vs +bf16 residual. See §6 for exact protocol.

---

## 1. Correct FLOPs / MFU accounting (item 6)

Per sample, 7 scale passes (s = 1, 2, 4, 8, 16, 32, 64), `Q=s^2`, prefix length
`P = 1 + sum_{prev} s_prev^2` (includes CLS), pass length `L = P + Q` (pass 0: L=1):

| pass | scale | P (prefix) | Q (queries) | L = P+Q | attention pairs/layer (prefix causal + query full) |
|---|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 1 | 1 |
| 1 | 2 | 2 | 4 | 6 | 2*3/2 + 4*6 = 27 |
| 2 | 4 | 6 | 16 | 22 | 21 + 16*22 = 373 |
| 3 | 8 | 22 | 64 | 86 | 253 + 64*86 = 5,757 |
| 4 | 16 | 86 | 256 | 342 | 3,741 + 256*342 = 91,293 |
| 5 | 32 | 342 | 1024 | 1366 | 58,653 + 1024*1366 = 1,457,437 |
| 6 | 64 | 1366 | 4096 | 5462 | 933,961 + 4096*5462 = 23,306,013 |
| **sum** | | | **5461** | **7285** | **24,860,901** |

FLOPs per sample (fwd; train = 3x fwd for both GEMM and attention):

* TX GEMM (qkv 3d^2 + out d^2 + MLP 8d^2 = 12 d^2 MAC/token/layer):
  `2 * 7285 * nl * 12 * d^2`
* TextCond xattn GEMM (q + out = 2 d^2 per token per xattn layer):
  `2 * 7285 * tc_nl * 2 * d^2` (+ K/V projection once per layer: `16*2*d^2*tc_nl`;
  production MHA recomputes it 7x, still ~0.2%)
* Self-attention (QK + AV over `pairs`: `2 * pairs * nl * 2 * d`)
* Head: `2 * 5461 * 256 * d`; xattn SDPA: `2 * 7285 * tc_nl * 2 * 16 * d` (0.13%)

Resulting per-step breakdown (train FLOPs per sample, 3x fwd):

| component | 533M TFLOP/sample | share | 1B TFLOP/sample | share |
|---|---:|---:|---:|---:|
| TX GEMM (transformer linear/MLP) | 17.19 | 61.9% | 34.65 | 65.9% |
| TextCond xattn GEMM | 2.87 | 10.3% | 4.95 | 9.4% |
| Self-attention (QK/AV) | 7.64 | 27.5% | 12.83 | 24.4% |
| xattn SDPA + KV + head | 0.08 | 0.3% | 0.14 | 0.3% |
| **total** | **27.78** | 100% | **52.57** | 100% |

Pass 64 alone = **75.0% of tokens**, **93.7% of attention pairs**, **~80% of total
FLOPs** (0.75 * 0.724 GEMM share + 0.937 * 0.275 attention share).
Passes 1-4 (scales 2..16) = 6.3% of tokens and 0.4% of pairs but generate
disproportionate eager launch overhead and tiny GEMMs (M = bs*L = 8..86 at bs8).

**MFU formula to log in the trainer** (dense A100 bf16 peak = 312e12 FLOP/s; use 312 not
312e12 with sparsity!):
```
train_tflop = 27.78 if params<700e6 else 52.57          # TFLOP/sample
mfu = (train_tflop*1e12 * (bs*accum) / step_seconds) / 312e12
```
Targets (bs = 8 for 533M; bs = 4 for 1B):

| MFU | 533M samp/s | 533M step/s (bs8) | 533M s/step | 1B samp/s | 1B s/step (bs4) |
|---:|---:|---:|---:|---:|---:|
| 39% (measured 533M, eager) | 4.42 | 0.552 | 1.81 | 2.33 (implied) | 1.72 |
| 50% | 5.62 | 0.703 | 1.42 | 2.97 | 1.35 |
| 55% | 6.18 | 0.773 | 1.29 | 3.27 | 1.22 |
| 60% | 6.74 | 0.843 | 1.19 | 3.56 | 1.12 |
| **65%** | **7.31** | **0.914** | **1.095** | **3.86** | **1.036** |
| 70% | 7.87 | 0.984 | 1.02 | 4.15 | 0.96 |

Account/time impact of correcting the numbers: at 65% MFU the 1B needs 3.86 samp/s, so
0.1 epoch (150k imgs) = 10.8 h (~8 accounts of 1.36 useful h), 0.5 epoch = 54.1 h (~40
accounts) — ~10% less than the tables in `docs/PLAN-1B-ACCOUNTS.md` built on 57.9 TFLOPs.
At the current 39% it is 17.9 h / 0.1 ep (~13 accounts).

---

## 2. Repo/code facts that change the plan

1. **The residual stream is fp32 in production, not bf16.** `exp6_text_xattn.logits`
   builds `cls` from `net.tok.weight[K] + net.pos.weight[0]` (fp32 params; `nn.Embedding`
   is not autocast to bf16) and `prefix`/`q` from fp32 embeddings; `x` enters
   `encode_prefix_xattn` as fp32. Then `_ln(norm, x, bf16)` sees `x.dtype == float32`, so
   `bf16=False` and the fast native-bf16 LayerNorm branch in `_ln` is **dead code in
   training**; `norm(x)` runs fp32, and every linear casts its input fp32->bf16 under
   autocast, then adds bf16 outputs back into fp32 residuals. Verified locally: under
   `torch.autocast('cpu', bf16)`, `tc.kv(tok).dtype`, `cls.dtype`, `net.tok(x).dtype` are
   all `torch.float32`. Consequences: ~13.6 GB of the bs8 533M saved activations are fp32
   (§3.3), extra casts, and `_ln`'s bf16 path never runs unless you cast the stream.
2. **Dropout is inert in the custom forward.** `exp6_text_xattn.encode_prefix_xattn`
   does not call `layer.dropout1`, `layer.dropout2`, or the GELU dropout (only
   `self_attn.out_proj`, `xattn`, `linear1/activation/linear2`), and `XAttn.ca` has
   `dropout=0.0`. So the `dropout=0.1` in `nn.TransformerEncoderLayer` costs **0** here;
   "remove dropout" is a no-op (and adding it would change training regularization).
3. **TextCond xattn recomputes K/V every pass and uses `nn.MultiheadAttention`**:
   `XAttn.forward` calls `self.ca(self.norm(x), kv, kv, need_weights=False)`. In
   `opt/ncm_fastpath.py::_xattn_kv` K/V are projected once per loss call (exact same
   math, parity fp32 dCE=0, bf16 dCE ~1e-5 measured on CPU in `results/OPT-TRAIN-B200.md`).
4. **SDPA is split correctly** (`_sdpa`: prefix causal `P x P` + queries full `Q x (P+Q)`).
   Do **not** merge into one masked SDPA: that loses flash causality/forces a mask and is
   slower. q/k/v from `qkv.chunk(3,-1).view(B,L,nh,hd).transpose(1,2)` have `stride(-1)=1`
   but `stride(-2)=3d`, not `hd`; make them contiguous before SDPA to be safe for
   flash/cuDNN (`CONTIG_SDP` in `opt/ncm_fastpath2.py` was added for cuDNN).
5. **`exp22` only sets the HIP allocator env var** (`PYTORCH_HIP_ALLOC_CONF`,
   line 29). The CUDA A100 run relied on an external `PYTORCH_CUDA_ALLOC_CONF`. Add the
   CUDA var in code before `import torch`.
6. **Trainer `maybe_compile` only catches errors at `torch.compile()` call time**, not at
   first execution (warmup line 415). A Dynamo/Inductor failure mid-graph would crash the
   run instead of falling back. `opt/ncm_fastpath.compile_loss` does a protected
   fwd+bwd warmup with eager fallback.
7. **Data path:** `exp22` prefetch thread reads numpy mmap from JFS (~0.8 s/batch
   measured in `docs/PLAN-1B-ACCOUNTS.md`), hidden behind the ~2 s step today. Once a
   step is ~1.1 s, the margin shrinks and the thread competes with Python on 4 vCPU.
   Old aligned dataset (125,708) cache is ~4.8 GB and fits RAM (`--cache-mmap 0` removes
   JFS random-read latency); general 584,766 cache is ~22.4 GB (fits 31 GB RAM only if
   nothing else needs it; mmap+prefetch is safer); the 1.5M cache (~57 GB) must stay mmap.
8. **`torch.set_float32_matmul_precision("high")`** only affects float32 matmuls (TF32).
   All big GEMMs here are autocast bf16 -> **no effect** on them. Harmless, keep.
9. **`allow_bf16_reduced_precision_reduction` is True by default** in PyTorch
   (docs note it; the old doc text saying False was a bug). Keep default; disabling only
   slows bf16 GEMMs.
10. **No convs in the training step** -> `torch.backends.cudnn.benchmark` is irrelevant.
    `--fused 1` fused AdamW is already the right choice. No GradScaler for bf16 (already
    disabled when amp=bf16; correct).

---

## 3. Level-by-level analysis and expected gains

### 3.1 `torch.compile` on `encode_prefix_xattn`/`loss_fn` (item 1) — **main lever**

**Can Dynamo/Inductor handle it?** Yes, in principle, with caveats:
* The 7-scale Python loop and `for i, layer in enumerate(layers)` unroll statically
  (`dynamic=False`, fixed ints); `xa[i]` ModuleList indexing with static `i` is fine;
  `_sdpa` branches are on Python ints (`P`, `L` from `.shape`); `scale_weight` string is
  static; there is no `.item()`, no data-dependent control flow, no in-place mutation of
  module state. `F.cross_entropy` and `F.scaled_dot_product_attention` are traceable.
* Risks: `_ln` has a nested `with torch.autocast(enabled=False)`; `nn.MultiheadAttention`
  has a large Python forward (`F.multi_head_attention_forward`). Both usually trace, but
  **switch to `opt/ncm_fastpath.loss_fn_fast` first** (explicit SDPA xattn with precomputed
  K/V, integer upsample, fused `lev+pos` table): it is exact math, parity-checked
  (fp32 dCE 0, bf16 ~1e-5), smaller graph, fewer small ops. Check with
  `TORCH_LOGS=graph_breaks,recompiles` and `torch._dynamo.explain` / `fullgraph` A/B.
* **Autocast interplay:** keep `with amp_ctx(): loss = fn(...)` outside the compiled call
  (as the trainer does) including the warmup call; Dynamo captures autocast and Inductor
  fuses casts into bf16 GEMM inputs. Ensure the warmup call is inside the same autocast
  context as training (it is, lines 414-415, and `compile_loss` does it).
* **Compile time on 4 vCPU/31 GB:** the graph is 7 passes x 20 layers (~3-4k fwd ops,
  ~10k with backward) for 533M (larger for 1B). Expect default mode **~1-5 min** first
  compile (tracing + Inductor codegen, CPU-bound on 4 vCPU), **max-autotune much longer**
  (GEMM template benchmarking across ~35-70 distinct shapes; could be 10-60+ min, RAM and
  disk heavy). Budget first run as 5-15 min for default, run 100-step benches after
  compile is cached. Put `TORCHINDUCTOR_CACHE_DIR` on the persistent workspace JFS
  (`~/work/inductor_cache`); each account compiles once and reuses across weekly resets
  (compile cache includes cubins; copy-on-setup not reliable across different drivers).
  Set `TORCHINDUCTOR_COMPILE_THREADS=4` (respect the 4 vCPU).
* **Modes:**
  * `default` first (fuses LN/residual/GELU/casts and removes most Python/launch
    overhead; no CUDA graphs, no autotune).
  * `max-autotune-no-cudagraphs` second, only after default is stable and cache/time is
    acceptable; on A100 cuBLAS is already strong so expect only **+0-5%** for big GEMMs,
    maybe more for tiny-scale GEMMs. Skip plain `max-autotune` if you don't want
    cudagraph pool risk.
  * `reduce-overhead` (CUDA graphs): prior repo tests on MI300X/RTX tied default
    (`17.0 vs 16.85 samp/s`; `reduce-overhead` graph pool OOM risk). Only try at bs4
    (533M) / bs4 (1B) after default, and check VRAM; expected +0-5% if Python/launch is
    still visible in profile.
* **Memory:** Inductor fusion usually lowers peak activation memory slightly, but CUDA
  graph pools can add several GB; at bs8 533M the card is at 84.6/85.9 GB reserved, so
  **test compile at bs4 and bs8**, log `max_memory_allocated` and `max_memory_reserved`,
  and use safe fallback.
* **Expected gain (honest):** PyTorch's 2023 A100 benchmark across 163 models reported
  **+43% training average with AMP +51%**; repo history: compile default 1.43-1.54x on
  RTX PRO 6000 (launch-bound), fast2+compile 1.45x on B200 (indicative), but on T4
  fp16 the exp24 JSON showed compile ~1.1x slower (1.09 -> 1.24 s/step, small model/
  bandwidth-bound), and the 533M MI300X run already used compile. For this A100
  bs8 workload (large cuBLAS GEMMs + flash SDPA already single kernels; eager overhead
  is casts/LN/residual adds/Python over 7x20 loops), I estimate **1.15-1.4x** for
  `default` on fastpath. If the profile shows eager CPU/launch gaps >20% of step,
  expect the upper end; if kernel time already dominates ~85%, expect ~1.1-1.2x.
* **Patch points:** `exp/exp22_train_xattn_aligned_400m.py::maybe_compile` (194-202),
  warmup (410-423), training loop (498-512). See §6 for sketch.

### 3.2 Attention: backend, layout, head dim (item 2)

* **What backend runs today is unknown -> measure it.** `F.scaled_dot_product_attention`
  default priority on sm_80 bf16 is FlashAttention (~flash) > memory-efficient
  (cutlass/xformers) > math. FlashAttention in PyTorch requires: fp16/bf16, **head_dim
  multiple of 8 and <=128**, sm80+; both hd=80 (533M) and hd=96 (1B) satisfy this, so
  flash **should** be selected (PyTorch blog "Accelerated PyTorch 2 Transformers").
  Priority heuristics can pick efficient attention when `head_dim==128` or small
  `batch*heads` (<60); here `B*nh = 8*16 = 128` at bs8 (64 at bs4; for scale 1-2 flash
  threads=64/128 and cutlass tiny-Q threads floor(1/64)=0 -> flash). But non-standard
  strides (stride(-2)=3d, not hd) or other constraints could cause a fallback; **verify
  with profiler kernel names** (`flash_fwd_kernel` vs `fmha_cutlassF` vs
  `cudnn`/`softmax`+`bmm` math). If math is selected for scale 64: L^2 attention matrix
  per layer/pass at bs8 is `8*16*4096*5462*2B = 5.7 GB` (and saved for backward) -> this
  alone would explain 80+ GB VRAM and slow steps. Must check first.
* **Levers:**
  1. `.contiguous()` on q/k/v before SDPA (or after chunk/transpose); also required by
     cuDNN meta-kernel (`CONTIG_SDP` in `opt/ncm_fastpath2.py`). Cost: extra copy of 3d
     bf16 per token-layer (~18 GB traffic/step at 533M bs8 ~10 ms) but may unlock faster
     kernel/compile fusion; A/B it.
  2. Microbench the exact shapes under each backend via
     `torch.nn.attention.sdpa_kernel([SDPBackend.X])`:
     pass64 query SDPA `(B,16, 4096, 5462, hd=80)`; pass64 prefix causal
     `(B,16,1366,1366,80)`; pass32 `(1024,1366,80)`; same for hd=96.
     Try `FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION`, `MATH`.
     * cuDNN SDPA: NVIDIA cuDNN docs support matrix lists SM80+ with fp16/bf16 and bprop
       head dim <=128; PyTorch landed cuDNN SDPA in 2.5 (up to 75% faster than FA2 on
       H100, enabled by default on H100+). On A100 it is **not** default; force it to
       test. Caveat: repo's RTX test of `cudnn` failed with "No available kernel" on a
       tiny K=1/scale-1 SDPA; either apply cuDNN only for large shapes with fallback or
       wrap shape-appropriate calls.
     * Flash for hd=80/96 may use slower generic kernels than hd=128; measure. Optional
       trick already in `opt/ncm_fastpath2.py`: **`PAD128`** pads head dim 80->128 for the
       dominant query SDPA so flash uses the native hd=128 kernel. It is mathematically
       equivalent (zero padding) but **adds 60% attention FLOPs for hd=80 (33% for hd=96)**
       — only wins if hd=80 kernel efficiency is <~60% of hd=128. Microbench before use.
  3. Keep the split prefix/query `_sdpa` (do not materialize a full mask).
  4. `enable_flash_sdp/mem_efficient_sdp` defaults are already True; the T4 3.1x
     inference story was sm_75 (no flash) fallback from math to mem-efficient, not
     applicable to A100 defaults.
* **Expected gain:** 0-15% if flash is already active and cuDNN/efficient is modestly
  faster; **large (up to 1.5x+)** if profiling reveals a math fallback or non-contiguous
  penalty. Attention is 27.5% (533M) / 24.4% (1B) of FLOPs.

### 3.3 Memory/VRAM, batch, checkpointing (item 3)

**Why `alloc 2.2 GB / reserved 84.6 GB`?**
* The logged `2.2 GB` is `torch.cuda.memory_allocated()` right after
  `opt.zero_grad(set_to_none=True)` at warmup: that's only the fp32 parameters
  (533.1M * 4 B = 2.13 GB). It is **not peak**; `torch.cuda.max_memory_allocated()` is
  never logged in `exp22` (only `max_memory_reserved()`). After step 1 AdamW also holds
  fp32 exp_avg + exp_avg_sq (2 x 2.13 GB) and grads (2.13 GB) -> steady base ~8.5 GB
  (1B: 1.03B params -> ~16.5 GB).
* **Activation estimate (computed locally with `saved_tensors_hooks` on CPU, tiny
  d=128/nl=2 scaled linearly in d and layers; ±10-15%):** per sample, all 7 passes kept
  alive until the single `loss.backward()`:

  | config | saved activations / sample | bs1 | bs2 | bs4 | bs8 |
  |---|---:|---:|---:|---:|---:|
  | 533M | ~6.7 GB | 6.7 | 13.4 | 26.7 | **53.4 GB** |
  | 1B | ~11.0 GB | 11.0 | 22.0 | **44.1** | 88.2 GB (> card) |

  Of the 533M bs8 53.4 GB: ~35.0 GB block bf16 + **12.1 GB fp32**, ~4.6 GB xattn bf16 +
  **1.5 GB fp32** (fp32 total ~13.6 GB from the fp32 residual/LN inputs, §2.1).
* **Sum for 533M bs8:** 53.4 + 8.5 base + transient grads/cuBLAS/SDPA workspace (~2-5) =
  **~64-67 GB peak allocated**; `max_memory_reserved` 84.6 GB is the allocator's mapped
  high-water across 7 differently-shaped passes (~98.5% of the A100's real 81,920 MiB =
  85.9 GB decimal — the card is effectively full). `expandable_segments:True` reduces
  fragmentation but still reserves the segment pages it mapped; caching freed blocks
  across passes inflates reserved vs live.
* **1B bs4:** 44.1 + 16.5 = **~60.6 GB** + ~4-6 GB transients = **~65-67 GB** of 85.9 GB.
  It **should fit**; the reported `bs4 OOM -> bs2` likely means one of: (a) SDPA fell
  back to math for hd=96 (L^2 saved matrices -> immediate OOM), (b) compile/CUDA-graph
  buffers, (c) allocator fragmentation because the CUDA `expandable_segments` env var
  wasn't set by the trainer, or (d) transient peak above estimate. Diagnose before
  accepting bs2. **1B bs8 never fits** (~105 GB).
* **Fix env:** in `exp22` top (before `import torch`):
  `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")`
  (torch 2.11 may also accept `PYTORCH_ALLOC_CONF`; set both to be safe).
  Log `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` per log step and
  reset peak stats per benchmark config.
* **Gradient checkpointing:** per-layer checkpointing cuts activations ~5-10x but adds
  ~1 extra forward (~+25-33% FLOPs/work); MFU numerator ignores recompute so effective
  MFU drops ~20-25% and wall time gets worse unless it unlocks a much bigger batch. Here
  bs4->bs8 only buys ~2-5% (optimizer amortization ~1-3% + slightly larger small-pass
  GEMMs; pass64 M is already 43,696 at bs8, 21,848 at bs4 — both large). **Do not use
  full checkpointing to chase MFU.**
* **Better memory lever: scale-wise backward (no extra FLOPs, identical math).** Loop
  scales: for each pass si, compute that pass's logits and weighted CE, call
  `.backward()` immediately, then free; do `opt.step()` once after all 7. Peak activations
  become max over passes (~75% of total since pass64 = 75% tokens) -> saves ~13 GB at
  533M bs8, ~11 GB at 1B bs4; costs 7 backward calls (extra param-grad accumulation
  ~6 x ~4 GB traffic ~15-20 ms/step, plus 6 extra grad-norm-free steps) and prevents
  sharing one compiled graph across scales (7 compiles if compiled per scale — compile
  the whole loop with a per-scale function using dynamic shapes or only use this if
  memory requires; for memory-limited 1B bs4 it's a good fallback).
* **Batch/accum tuning:**
  * 533M: bs8 fits (tight) and is fastest per sample; bs4 (~35 GB) is safer with compile
    and costs only ~2-5% MFU. Use `--accum 2` with bs4 only if you need effective batch 8
    (same math/effective batch; amortizes optimizer/clip).
  * 1B: bs4 is target (expected fits); bs2 fallback costs ~4-6% (optimizer ~25-30 ms/step
    is ~2.5% at bs4 1.04 s step, ~5% at bs2 0.52 s; smaller GEMMs on small passes).
  * Optimizer share is small: fused AdamW ~15 ms/step for 533M (~1.4% at 1.1 s step),
    ~28-30 ms with clip for 1B (~2.5-3% at bs4).
* **bf16 residual stream** (patch in `E6`/fastpath, see §2.1): converts the ~13.6 GB
  fp32 saved tensors at bs8 533M into bf16 -> about **-6.8 GB** peak (1B bs4: ~-5.5 GB)
  and removes casts/fp32 LN; also lets `_ln`'s native bf16 branch run. Validate CE
  delta on a fixed batch and first 100-step curve (should be small; standard AMP keeps
  weights/optimizer fp32). Test A/B with compile because prior repo note (RTX, D16
  model) saw `compile + ln_bf16` break an Inductor pattern and lose 12% — this is
  workload/version specific; measure on A100.

### 3.4 Kernel/implementation levers (item 4)

| lever | verdict | why / expected |
|---|---|---|
| fused AdamW (`--fused 1`) | **keep** | already single-kernel; ~1-3% of step |
| GradScaler | **not needed** (correct) | bf16 has fp32 range; already disabled |
| fused CE (Liger / cutlass) | **skip** | logits are tiny: 5461 positions x 256 classes/sample (~1.4M logits bs8); head is 0.04% of FLOPs. Liger FLCE targets huge vocab logit memory; expected ~0-1% here |
| `--ce-chunk` | **skip** | no memory pressure from logits; slight overhead |
| dropout=0.1 | **no-op** | custom forward never applies dropout (§2.2); no speed lever |
| `torch.set_float32_matmul_precision('high')` | keep, harmless | only sets TF32 for fp32 matmuls; big GEMMs are bf16 autocast; no effect |
| `allow_bf16_reduced_precision_reduction` | keep default True | docs: default True; disabling slows GEMMs. Only disable if numeric instability seen |
| `cudnn.benchmark` | irrelevant | no conv ops in training step |
| native bf16 LN | only meaningful with bf16 residual | otherwise no-op (§2.1); with bf16 residual, compile fuses LN |
| replace `F.interpolate(...float()...long())` upsample with integer `repeat_interleave` | do in fastpath | exact same indices; already in `ncm_fastpath._up_int` |
| fuse `lev(lev_table)+pos(pos_ids)` table once per call | do in fastpath | exact, fewer gathers/adds; already in `ncm_fastpath.logits_fast` |
| `clip_grad_norm_` | keep | measured <=0.6% earlier; removal changes trajectory only if clip active |
| `exp6` vs `ncm_fastpath.loss_fn_fast` | **use fastpath** | exact parity (fp32 dCE 0, bf16 ~1e-5), precomputes xattn K/V once, fewer small ops, better compile graph |

### 3.5 TextCond cross-attention loop (item 5)

Covered by `ncm_fastpath._xattn_kv` + `_encode_fast`: project K/V once per loss call
instead of 7x20 times (saves 280 tiny GEMMs + MHA Python/reshape overhead per step),
use explicit `F.scaled_dot_product_attention(q2, kk, vv)` with 16-key K/V. This is
mathematically identical to `nn.MultiheadAttention(need_weights=False)` (parity checked).
Under compile, the remaining xattn SDPA is fused/traced cleanly (it's 0.1% FLOPs but
low arithmetic intensity; not a bottleneck, just overhead removal). Expect 1-3% eager,
less after compile, plus fewer graph-break risks.

### 3.6 `fast2` prefix computed once (`opt/ncm_fastpath2.py`)

Prefix tokens never attend to queries (block-causal), so prefix hidden states can be
computed once (causal pass over CLS + true codes scales 1..32 = 1366 tokens, caching K/V
per layer) and each scale's queries run alone attending to `[cached_prefix[:P] | query_kv]`.
Exact math (fp32 parity; measured bf16 dCE ~1e-5 in B200 doc). Savings: token-passes
7285 -> 6826 (-6.3% GEMM), attention pairs -2.5% (~-5% total FLOPs, ~6% activations).
Risks: more complex forward (list of per-layer K/V, `torch.cat` per layer), less compile
friendly; implement behind `--fast2 1` after compile/backend/bf16-residual are stable and
A/B it; expected **+3-5%** wall speedup, worth it if compile handles it.

### 3.7 Data / host

* Use `--cache-mmap 0` for the old aligned dataset (~4.8 GB fits RAM) to remove JFS
  random reads; keep mmap+prefetch for general 584k/1.5M (22 GB/57 GB).
* After speedup, instrument data wait: time `_next_batch()` vs total step; if prefetch
  isn't hidden, consider loading to RAM where it fits or increasing queue/using pin+GPU
  casts (`ncm_fastpath.FastData2` does pinned H2D + GPU cast + no GPU->CPU sync for
  text-drop mask; current `_mk_batch_cpu` does `tt[mask]=0` on CPU in the producer thread
  so it's fine, but pinned copy avoids pageable overhead).
* On 4 vCPU, avoid oversubscription: `TORCHINDUCTOR_COMPILE_THREADS=4`, `OMP_NUM_THREADS=4`.

---

## 4. Where does the time go? (profiling plan; item 6)

The current 1.81 s/step at bs8 vs idealized kernel floors:
per step FLOPs = 222.2 TFLOP (533M bs8):
TX GEMM 137.5 TF, xattn GEMM 23.3 TF, attention 61.1 TF. At realistic efficiencies
(e.g., GEMM 80%/xattn 65%/attention 55%) the floors are 0.551 + 0.115 + 0.356 =
**~1.02 s**, leaving **~0.79 s (44%)** in the measured 1.81 s unaccounted. That gap is
candidate overhead: fp32 residual/casts/LN/residual adds (eager), GELU, dropout (none),
CE, clip, AdamW (~15 ms), Python dispatch/launch gaps (7 passes x 20 layers x many ops,
4 vCPU host), attention backend inefficiency, small-pass GEMM inefficiency, data wait.
Even allowing for poorer kernel efficiencies, 20-35% non-GEMM/launch overhead is likely.

**Do this before optimizing blindly** (5-10 min on A100):
```python
# 1) SDPA backend probe -- exact shapes, fwd+bwd, contiguous vs not
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
shapes = [  # (B, nh, Q, K, hd, causal)
    (8,16,4096,5462,80,False), (8,16,1366,1366,80,True), (8,16,1024,1366,80,False),
    (4,16,4096,5462,96,False), (4,16,1366,1366,96,True),
]
for B,nh,Q,K,hd,causal in shapes:
    q = torch.randn(B,nh,Q,hd, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B,nh,K,hd, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B,nh,K,hd, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    for name, be in [('flash',SDPBackend.FLASH_ATTENTION),
                     ('eff',SDPBackend.EFFICIENT_ATTENTION),
                     ('cudnn',SDPBackend.CUDNN_ATTENTION),
                     ('math',SDPBackend.MATH)]:
        try:
            with sdpa_kernel([be]):
                # warmup + timed fwd+bwd (torch.cuda.Event), check finite
        except Exception as e:
            print(name, 'FAIL', type(e).__name__, str(e)[:80])
# also default context and q/k/v .contiguous() variants; print kernel names with profiler
```
```python
# 2) Step profile (wrap 10 steps):
from torch.profiler import profile, ProfilerActivity, schedule
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=2, warmup=2, active=5)) as prof:
    for _ in range(9): train_step()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40))
prof.export_chrome_trace("/tmp/step_trace.json")
# Look at: self time share of flash_fwd/flash_bwd vs cublas gemm vs elementwise/
# layernorm/casts vs adamw vs memcpy; and CPU-vs-GPU gaps on the timeline.
```
Also log per step: wall time, `max_memory_allocated`, `max_memory_reserved`, data wait
time, SDPA backend kernel name once. Compare a run with `torch.cuda.synchronize()` only
at boundaries vs per-100-steps logging (logging sync costs a few ms).

---

## 5. Realistic ceiling and what 65% costs (item 7)

Using FLOPs shares (533M: GEMM 72.4%, attention 27.5%, misc 0.3%), effective MFU =
`(1 - o) / (0.724/g + 0.276/a)` where `g` = achieved GEMM efficiency, `a` = achieved
attention efficiency, `o` = fraction of wall time in non-counted ops (LN/casts/residual/
optimizer/launch gaps/CE/data). Selected values:

| overhead o | g=0.80, a=0.50 | g=0.80, a=0.55 | g=0.85, a=0.55 | g=0.85, a=0.60 | g=0.75, a=0.45 |
|---:|---:|---:|---:|---:|---:|
| 5% | 65.3% | 67.6% | 70.3% | 72.5% | 60.3% |
| 10% | 61.9% | 64.1% | 66.6% | 68.7% | 57.1% |
| 15% | 58.4% | 60.5% | 62.9% | 64.9% | 53.9% |

(1B shares: GEMM 75.5%, attention 24.4%; with g=0.80/a=0.55 and o=10% -> 64.9%,
g=0.85/a=0.55/o=10% -> 67.6%.)

Time-budget view at the 65% target (533M bs8, 1.095 s/step): at g=0.80/a=0.55 the
compute floors are 0.551 (TX GEMM) + 0.115 (xattn GEMM) + 0.356 (attention) = **1.022 s
(93% of budget)**, leaving only **73 ms (6.7%)** for all non-GEMM work including AdamW
(~15 ms), clip, LN, casts, CE and any launch/pipeline gaps. That is why 65% needs
either better kernel efficiencies (g>=0.85, a>=0.60) or unusually clean overhead <=7%.
A compiled run with fused elementwise and a good attention backend can plausibly get
o to ~8-12%, which lands at **55-62%** for typical A100 GEMM/attention efficiencies
(0.78-0.85 / 0.48-0.58). 65% is the optimistic corner, not the expected value.

**Wall-time / account implications (533M, old 125k dataset, bs8):**
* Today: 0.55 step/s -> 0.5 epoch (62.6k imgs) = 7,825 steps -> ~4.0 h A100.
* At 55% MFU (1.29 s/step): ~2.8 h (1.4x).
* At 65% MFU (1.095 s/step): ~2.4 h (1.66x).
**1B (general 585k/1.5M, bs4):** at 39% 2.33 samp/s; 55% 3.27 (1.40x); 65% 3.86
samp/s (1.66x). 0.5 epoch of 1.5M imgs: 89 h -> 64 h (55%) -> 54 h (65%); accounts
(1.36 useful h/account-week): ~66 -> ~47 -> ~40 (plus compile time amortized per
account workspace; default compile 1-5 min on 4 vCPU, worst case max-autotune much more
— budget first GPU run of each account accordingly or precompile/cache during a warmup
run).

**Honesty box:**
* We have not measured compile on this A100 workload, nor the actual SDPA backend; the
  ranges are grounded in PyTorch's A100 AMP benchmark, repo measurements on other GPUs,
  and the FLOP/time budget above.
* The 1B config has **never been measured on A100**; all 1B MFU/time numbers are scaled
  analytically from 533M and assume similar kernel efficiencies (hd=96, nl=28 are
  slightly different shapes; measure).
* If compile gains only ~1.15x and attention backend gains ~0, the realistic result is
  ~47-52% MFU, not 65%. 65% requires a high-end compile result + best attention backend +
  bf16 residual overhead reduction.

---

## 6. Prioritized implementation checklist + validation protocol

### P0 — diagnostics first (no math/architecture change)

1. **Env/allocator/logging** (`exp/exp22_train_xattn_aligned_400m.py` top, before
   `import torch`; log block lines 514-522):
   ```python
   os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
   os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
   os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(ROOT, "inductor_cache"))
   # at each log step:
   log("... vram_alloc %.1fGB vram_reserved %.1fGB"
       % (torch.cuda.max_memory_allocated()/1e9, torch.cuda.max_memory_reserved()/1e9))
   ```
   Call `torch.cuda.reset_peak_memory_stats()` after warmup (before timing loop) and
   print compile/warmup time separately. This tells you real peak allocation (§3.3).
2. **SDPA probe + microbench** (script sketch §4): determine actual backend kernel for
   pass64/pass32 shapes at hd=80 and 96, contiguous vs non-contiguous; time flash /
   efficient / cudnn / math fwd+bwd. Decision: record winner per shape; if default is
   math or >5% slower than some backend, proceed to P1b.
3. **One-step profiler** (§4) on current eager baseline. Record % self CUDA time:
   GEMM vs SDPA fwd/bwd vs elementwise/LN/cast vs optimizer vs gaps; this sets the
   expected compile gain and tells you if attention or overhead dominates.

### P1 — expected main gains (in order)

4. **Use exact fastpath + compile with safe warmup** (`exp22`):
   ```python
   sys.path.insert(0, os.path.join(ROOT, "opt"))
   import ncm_fastpath as NF
   base_fn = partial(NF.loss_fn_fast, scale_weight=a.scale_weight)
   fn, how = maybe_compile(base_fn, a.compile)       # start with --compile default
   # warmup (lines 411-423; in repo t0_ is the token tensor): time first call
   # (compile), fallback to eager on any error
   t_c = time.time()
   try:
       with amp_ctx():
           loss = fn(net, tc, x0, t0_)
       _backward(loss)
   except Exception as e:
       log("compile runtime failed -> eager:", str(e)[:160])
       try: torch._dynamo.reset()
       except Exception: pass
       fn, how = base_fn, "eager"
       opt.zero_grad(set_to_none=True)
       with amp_ctx():
           loss = fn(net, tc, x0, t0_)
       _backward(loss)
   opt.zero_grad(set_to_none=True)
   torch.cuda.synchronize()
   log("compile/fwd %.1fs ..." % (time.time()-t_c))
   ```
   Patch points: `maybe_compile` (194-202), warmup (410-423), `fn` call in loop (502/510).
   Validate CE parity on a fixed batch vs `E6.loss_fn` (expect ~1e-5 bf16; log
   `TORCH_LOGS=graph_breaks,recompiles` once). A/B modes: `off`, `default`,
   `max-autotune-no-cudagraphs` (only after default), `reduce-overhead` at bs4.
5. **Attention layout + backend** (in `_encode_fast`/`_sdpa` or fastpath):
   add `.contiguous()` on q/k/v (and on q2/kk/vv if needed), then wrap the compiled
   call with the winning backend:
   ```python
   from torch.nn.attention import sdpa_kernel, SDPBackend
   ACTX = lambda: sdpa_kernel([SDPBackend.FLASH_ATTENTION])  # or CUDNN for large shapes
   with ACTX(), amp_ctx():
       loss = fn(net, tc, x, tk)
   ```
   For cuDNN on A100, avoid tiny K=1 shapes failing: either fall back per shape inside
   `_sdpa` (if not eligible use default) or dispatch large `L` to cuDNN and tiny to flash.
   Optional micro-test `PAD128` (from `ncm_fastpath2._pad_hd`) only if probe shows
   hd=80/96 flash much slower than hd=128 (it costs 1.6x/1.33x attention FLOPs).
6. **bf16 residual/kv** (in `E6.logits/encode_prefix_xattn` or `ncm_fastpath._encode_fast`
   /`logits_fast`): cast embedding tensors and `kv` to bf16 before the loop:
   ```python
   kv = tc.kv(tok).to(torch.bfloat16)
   cls = (net.tok.weight[K] + net.pos.weight[0]).to(torch.bfloat16) ...
   ce/q = (...).to(torch.bfloat16); x = torch.cat([prefix, q], 1)  # already bf16
   ```
   `_ln` then takes the native bf16 branch; verify parity on fixed batch (CE delta) and
   A/B with/without compile (prior RTX warning about ln_bf16 pattern match). Keep weights
   and optimizer fp32 (no model state change).
7. **fastpath `fast2` (prefix-once)** behind `--fast2 1` using
   `opt/ncm_fastpath2.loss_fn_fast2` after 4-6 are validated; check compile graph and
   parity; expected +3-5%.

### P2 — memory / 1B robustness

8. **1B bs4:** run with fastpath+compile (default), verified flash/cuDNN backend, CUDA
   expandable segments. If OOM: log `max_memory_allocated`, confirm SDPA backend (math
   fallback is the #1 suspect at hd=96), try bf16 residual (-~5.5 GB at bs4), then
   implement **scale-wise backward** (expose `scale_loss(si)` returning weighted CE
   contribution; loop `loss_si.backward()` without re-zeroing grads; `opt.step()` once
   after loop; mathematically identical, peak ~75% activations, careful with compile
   recompiles per scale — compile a function taking scale index/shapes or skip compile
   for scales if needed). Fallback bs2 costs ~4-6% MFU; avoid full gradient checkpointing
   (+25-33% recompute).
9. **Keep:** fused AdamW, autocast bf16, clip, `--matmul-high 1`, default bf16 reduced
   precision reduction. **Skip:** Liger/CE fusion, ce-chunk, dropout changes, cudnn benchmark.

### P3 — validation protocol (100-step A/B on A100; ~10-15 min GPU total after compile)

Use a fixed batch (`x0, tk0`) for parity, fixed seed, and measure only the timed loop
after warmup/compile:
* Configs (533M, bs8; repeat key ones at bs4; 1B at bs4 and bs2 if time):
  A. `off` eager baseline (reproduce ~0.55 step/s; records current VRAM max_alloc).
  B. `fastpath off` (eager fastpath; expect small gain, parity ~1e-5).
  C. `fastpath + compile default` (expect biggest jump; log compile seconds, VRAM).
  D. C + winning attention backend/contiguous (from P0 microbench).
  E. D + bf16 residual (check CE parity).
  F. E + `max-autotune-no-cudagraphs` (if compile time/cache acceptable).
  G. E + `fast2` (if implemented).
* For each: run 10 warmup steps (compile excluded), 100 timed steps with
  `torch.cuda.synchronize()` at boundaries, report step/s, samp/s, corrected MFU
  (`27.78` or `52.57` TFLOP/sample / 312), `max_memory_allocated`, `max_memory_reserved`,
  CE at step 1 and step 100, fixed-batch CE delta, startup/compile seconds.
* Acceptance gates: fixed-batch CE delta <= ~1e-4 and no CE divergence over 100 steps;
  timed MFU delta consistent across two runs; no OOM with compile. Only after 100-step A/B
  succeeds commit to a long account run (keep `--save-every 50`, `--max-minutes`).
* If target 65% not reached, re-profile the best config: look for remaining >5% in any
  non-GEMM bucket (e.g., unfused LN/GELU, SDPA math lowering under compile, data wait,
  CPU gaps) and iterate there; do not add architecture changes (local/block-sparse
  attention, shallower fine scales, subpixel head, D16) — those violate the NCM/parallel
  constraint or change the objective and are outside this plan.

---

## 7. Sources (key claims)

* PyTorch, "Accelerated PyTorch 2 Transformers" (SDPA kernels): FlashAttention requires
  16-bit, head_dim multiple of 8 and <=128, sm80+; mem-efficient sm5x+; math fallback;
  default kernel selection order. https://pytorch.org/blog/accelerated-pytorch-2/
* PyTorch 2.x / TorchInductor A100 training benchmark: 163 models, +43% average training
  speedup on A100, +51% with AMP (caveat: 2023/early torch, model mix). 
  https://pytorch.org/get-started/pytorch-2-x/
* PyTorch 2.5 release blog: cuDNN "fused flash attention" SDPA backend, up to 75% faster
  than FlashAttentionV2 on H100, enabled by default on H100+.
  https://pytorch.org/blog/pytorch2-5/
* NVIDIA cuDNN Attention support matrix: SDPA requires SM80+; Ampere/Ada fp16/bf16,
  Bprop head_dim <=128. https://docs.nvidia.com/cudnn/operations/Attention
* PaLM paper (Chowdhery et al., arXiv:2204.02311) Table 3/Appendix B: MFU definition,
  GPT-3 21.3% (V100), Megatron-Turing 530B 30.2% (A100), PaLM 540B 46.2% (TPU v4).
* Llama 3 Herd of Models (arXiv:2407.21783) §3.3: 38-43% BF16 MFU on H100.
* PyTorch docs, CUDA semantics: `allow_bf16_reduced_precision_reduction` default True
  (and split-K relationship). https://docs.pytorch.org/docs/stable/notes/cuda.html
* PyTorch docs, `torch.set_float32_matmul_precision`: only affects float32 matmuls
  (TF32/"high"); equivalent to allow_tf32. 
  https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html
* Liger Kernel (arXiv:2410.10989): fused linear cross-entropy targets large-vocabulary
  logit memory; here vocab K=256 and head is negligible -> not a priority.
