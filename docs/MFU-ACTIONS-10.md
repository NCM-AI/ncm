# MFU-ACTIONS-10 — independent action catalog for NCM 533M/1B training
(530M/1B xattn prefix-LM, A100 80GB bf16 + free Kaggle T4 fp16/sm_75)

Date: 2026-12-17.  Scope: research/code review/CPU-only empirical checks. No GPU job was
run for this file. Everything below is either measured in repo logs/docs, re-measured
locally on CPU with `saved_tensors_hooks`/hooks, or clearly labelled as an estimate.
It builds on `docs/MFU-65-PLAN.md` but corrects several stale claims and adds one major
lever not in that plan (fast3, all-token packing).

---

## 0. TL;DR — what to do first and the honest 65% verdict

* **Run the T4 script in §3 for free while waiting for A100 credits.** It gives parity
  (fp16, full 7 scales) and relative rankings for compile/fast2/fast3/attention layout
  that need no paid GPU.
* **Then run the one-time 10–15 min A100 gate (§1.3) on a single account** and reuse its
  answer everywhere. 10–15 min is ~12–18% of one account's $4/week (1.36 useful h), so
  do not profile every account: profile once, cache Inductor, then train.
* **The 10 actions, ranked (details in §2):**

  | # | action | expected A100 gain | effort/risk | T4-measurable? |
  |---:|---|---|---|---|
  | 1 | `torch.compile(mode="default")` on exact fastpath, protected warmup, persistent Inductor cache | **1.15–1.35x** central; 1.10–1.45x range | low / medium | yes (relative; underestimates A100) |
  | 2 | **fast3**: exact single-pass all-token packing (prefix once + all query scales in one GEMM stream; per-scale SDPA) | **1.03–1.10x** over fast2+compile (standalone 1.06–1.18x; also 3–5x smaller compile graph) | high / medium | yes (parity + relative small-M/launch) |
  | 3 | attention backend/layout hunt: force flash / mem_eff / cuDNN; contiguous q/k/v; PAD128 test | **0–10%** typical; **up to 1.5x+** if wrong backend/math | low / low-medium | partial (no flash/cuDNN on sm_75) |
  | 4 | enable exact **fast2** prefix-once (`--fastpath 1 --fast2 1`) now | **1.03–1.06x** (exact −4.63% FLOPs, −6.5% saved activations) | very low / low | yes, fully |
  | 5 | **bf16 residual stream + dtype-aware residual/kv cast** (activates native LN) | **0–6%** speed (central 1–3%) + **−6.8 GB** at 533M bs8 | low / medium | partial/no (no bf16 tensor cores; fp16≠bf16 range) |
  | 6 | kill non-training GPU time: prebuilt combined mmap cache, persistent/copied Inductor cache, CPU-free setup | **+5–12% wall/credit** (first runs; 473 s cache load was ~10% of an account-hour) | low / low | partial (compile time/save timing yes; JFS/credit no) |
  | 7 | **async checkpointing** + save-every/budget hygiene (stop blocking `torch.save` of 2.13 GB on GPU thread) | **+1–8%** wall/credit (measure; 3–15 s stall every 100 steps = 1.5–10%) | low / low | partial (model save timing yes; JFS bandwidth differs) |
  | 8 | per-step data/host hygiene: pinned batch staging, GPU casts, no GPU→CPU mask sync, instrument data wait | **0–3%** now; **0–5%+** once steps approach ~1.1 s | low / low | partial (pinned/H2D micro yes; JFS/HF cache no) |
  | 9 | memory/batch strategy: 533M bs8 (bs4 if compile OOM), 1B **bs4 not bs2**, expandable segments, scale-wise backward if OOM (never full checkpointing for MFU) | 1B **+4–6%** if it stays bs4 instead of bs2; unlocks 1B bs4 (~61 GB) | medium / medium | partial (small-model memory/parity only) |
  | 10 | after default compile: `max-autotune-no-cudagraphs` / `reduce-overhead` CUDA graph at bs4; exact cleanups (head only on query tokens, skip no-op levers) | **0–5%** (risk: graph pool VRAM; skip if no gain) | low-medium / medium | yes for mechanics; no gain expected on T4 |

* **Corrected accounting:** per-sample training FLOPs are **27.744 TFLOP (533M)** and
  **52.520 TFLOP (1B)** (ratio **1.893x**), computed by
  `opt/ncm_fastpath.flops_per_sample(1280,20,20,16)` and `(1536,28,24,16)`.
  Measured A100 0.55–0.56 step/s bs8 => **4.4–4.5 samp/s = 39.1–40.0% MFU** on the
  312 TFLOP/s A100 bf16 dense peak. (PLAN rounded 27.78/52.57; difference <0.2%, use
  27.744/52.520 in logs/sheets.)
* **Realistic outcome after all actions:** central **52–60% MFU** (1.35–1.55x wall-time).
  **65% (7.31 samp/s 533M, 3.86 samp/s 1B) is a stretch**, attainable only if compile
  lands near the top of its range *and* attention lands on a high-efficiency kernel *and*
  residual/overhead is driven below ~7–10%. Do not promise 65% before the §1.3 profile.
  The largest single uncertainty is the actual A100 SDPA kernel efficiency for
  **head_dim 80/96**; the second is how much of the current 1.81 s is host/launch overhead
  vs below-peak GEMM/attention.
* **Do not use T4 numbers as A100 MFU predictions.** T4 has no FlashAttention/cuDNN
  attention, no bf16 tensor cores, is attention-dominated (~67% of step at d512/L6), and
  its slower GPU hides CPU dispatch gaps that A100 exposes. See §3.4.

### 0.1 Corrections to `docs/MFU-65-PLAN.md`, `OPT-TRAIN-3X-v4.md`, and exp24

1. **"Production already uses native bf16 LayerNorm" is FALSE** (stated in
   `docs/OPT-TRAIN-3X-v4.md` §0 and `exp/exp24_xattn_opt.py` L678). I hooked every
   `nn.LayerNorm` in `exp6_text_xattn.loss_fn` under CPU bf16 autocast: **all 35 LN
   inputs are `torch.float32`**, and `encode_prefix_xattn` sees `x.dtype=float32`,
   `kv.dtype=float32`. Because `bf16 = x.dtype in (...)` is False, `_ln`'s native branch
   is **dead code** in production. Consequently exp24's `ln_half` is also a no-op (its
   residual is also fp32; parity delta 0 is vacuous, not proof of equality of native LN).
   This confirms MFU-65-PLAN §2.1, but contradicts OPT-TRAIN-3X-v4/exp24 comments.
2. **exp24 is stale as a production drop-in:** its `logits()` applies `net.head(h)`
   without `net.ln` (line 295/316) and has no `--scale-weight`. Use only for relative
   speed or architecture ladders; do not quote its CE as production parity.
3. **fast2 attention-pair saving is −0.25% of total pairs, not −2.5%.** I recomputed the
   exact counts: total pairs 24,860,901; fast2 (prefix causal once + query blocks)
   24,798,229 (−0.25%). Tokenwise GEMM token-passes go 7285→6826 (**−6.30%**), total
   fwd FLOPs −4.63% including the 7x-recomputed xattn KV (fastpath projects it once, a
   further ~0.16% not in the denominator). Saved-tensor bytes with hooks on CPU full
   token shapes (d=128/256, all 7 scales): fast2/E6 = **0.937** (≈−6.5%), fast/E6 = 0.991.
   So fast2's memory win is real; the pair win is tiny, the GEMM-token win is the point.
4. **PLAN §2.5/§2.6 already implemented:** current `exp22` sets
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `TORCHINDUCTOR_CACHE_DIR` to repo
   `inductor_cache`, logs MFU/vram, has a protected runtime warmup that falls back to
   eager on compile failure (lines 472–487), and exposes `--fastpath --fast2 --sdpa
   --bf16-res --contig`. Those are not outstanding actions.
5. **bf16_res kv cast is mostly cosmetic:** `_xattn_kv` already returns bf16 k/v under
   autocast; the real −6.8 GB win is keeping the residual stream/LN activations in bf16
   (plus native LN). Also `--bf16-res 1` hardcodes `torch.bfloat16`: **do not use it with
   `--amp fp16` on T4**; it would put the stream in unsupported bf16.
6. **Current train path still converts tokens to bf16 even with `--amp fp16`**
   (`exp22` lines 470 and 541); numerically harmless because `TextCond.kv()` does
   `tok.float()`, but T4 scripts should know it.
7. **PyTorch SDPA default on A100 is still unmeasured here.** `bench_mfu_a100.py`
   probes `B=1` only, does not test contiguity or print kernel names for the exact
   non-contiguous q/k/v produced by `chunk(3).view().transpose(1,2)`, and compiles
   `loss_fn_fast` with default `scale_weight="token"` (production uses `"equal"`).
   Extend the gate as in §1.3/§3.
8. **`fastpath` calls `net.head(net.ln(h))` on prefix tokens each pass** (7,285 vs
   5,461 needed token-head applications); negligible FLOPs (<0.05%) but easy cleanup in
   fast3.
9. **Architecture changes are out of scope for MFU:** subpix/D16/fine-depth (3–6x on
   T4) change the model/objective and are not counted as MFU of the 533M model.

---

## 1. Where the current ~60% non-MFU (1.81 s vs 0.71 s at 100% peak) comes from

### 1.1 Most likely decomposition (ranked by expected share; to be confirmed by profile)

Budget at bs8, 533M: 27.744 TFLOP/sample × 8 = 221.95 TFLOP/step; at 312 TF/s the
100%-peak floor is **0.711 s/step**. Measured 1.79–1.82 s leaves ~1.10 s.

Estimated contributions to the ~1.10 s gap (non-exclusive; ranges are estimates):

1. **Kernel efficiency of the counted compute (~0.30–0.45 s)** — not launch, just
   below-peak kernels. GEMM is 72.4% of FLOPs (TX 62.0%, xattn 10.3%, head 0.04%) and
   attention 27.6%. TX GEMM at ~75–85% peak on large passes, lower on small passes;
   pass64 attention at hd=80 with non-contiguous q/k/v could be much below 55% peak.
   If attention uses the memory-efficient cutlass kernel instead of FlashAttention on
   A100, that alone is likely +0.2–0.4 s. If it fell back to math it would not fit
   (~5.7 GB probability matrix/layer), so **math fallback is unlikely but still verify
   kernel names** — a slower efficient kernel is very plausible.
2. **Eager launch / Python-dispatch / CPU gaps on 4 vCPU (~0.20–0.35 s)** — 7 passes ×
   20 layers × ~25 ops fwd plus backward ≈ 6,000–7,600 kernel launches/step; RTX PRO 6000
   already measured 7,573 launches/step and 160 ms "Command Buffer Full" CPU time in a
   683 ms step (`docs/OPT-TRAIN-3X-v3.md`); AMD 400M measured 17.9k launches/881 ms CPU.
   Quadrillion A100 host has only 4 vCPU, and the data prefetch thread competes for them.
   A100 is 2–5x faster than the T4/RTX per kernel, so CPU dispatch becomes *more* exposed.
   This is the bucket `torch.compile`/fast3 attack.
3. **Elementwise/LayerNorm/casts/fp32 residual traffic (~0.15–0.25 s)** — because the
   residual is fp32, every layer has fp32 LN, casts around linear inputs, and fp32
   residual adds; ~140 layer-passes. Memory-bandwidth traffic is not the model's primary
   bottleneck (compute-bound), but these kernels are bandwidth/latency-bound and add
   launches. `bf16_res` + compile fusion target this.
4. **Small-pass GEMM inefficiency + launch overhead (~0.10–0.25 s)** — passes 0–4
   (scales 1..16) are only **6.3% of GEMM FLOPs** and 0.4% of pairs, but at bs8 the GEMM
   M is **8, 48, 176, 688, 2736** vs 10,928 (scale32) and 43,696 (scale64). Low-M GEMMs
   run far below peak and multiply launch count; fast3 consolidates them into the large
   M=bs×6826 tokenwise GEMMs.
5. **Optimizer/CE/clip/logging/checkpoint/data (~0.05–0.15 s + spikes)** — fused AdamW
   ~15 ms, clip <=0.6%, CE tiny (head 0.04% FLOPs), but synchronous `torch.save` of
   2.13 GB every 100 steps and any data wait appear as wall-time spikes; check separately.
6. **Memory capacity/allocation pressure** — reserving 84.6/85.9 GB at bs8 is tight;
   capacity does not directly slow kernels if all ops fit, but it blocks bs8 compile/
   graph if extra buffers are needed, and fragmentation can force smaller/cached blocks.
   It is a constraint, not the main 1.1 s source. 1B bs4 similarly should fit ~61 GB and
   only OOMs if SDPA math/no-flash or unaccounted transient memory occurs.

So: **below-peak GEMM/attention kernels + eager elementwise/launch overhead on a 4-vCPU
host are the main suspects; memory bandwidth itself is secondary; small-pass GEMMs and
raw kernel launch are the mechanism behind a large part of the eager overhead.**

### 1.2 What a 10-minute A100 profiler measures

Do this once per workspace/account strategy (not per account run); total ~10–15 min:

1. **Kernel-name SDPA probe** on exact shapes at `B=bs` (8 for 533M, 4 for 1B) or at
   least `B=1` with fallback catch, both non-contiguous production q/k/v and
   `.contiguous()`: `(B,16,Q,K,hd,causal)` =
   `(8,16,4096,5462,80,False)`, `(8,16,1366,1366,80,True)`,
   `(8,16,1024,1366,80,False)` and 1B hd=96 `(4,16,4096,5462,96,False)`,
   `(4,16,1366,1366,96,True)`. For each of `auto`, forced `FLASH_ATTENTION`,
   `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION` (if available), `MATH`: record ms fwd+bwd and
   the actual kernel name (`flash_fwd_kernel`/`fmha_cutlassF`/`cudnn`/`softmax`+`bmm`).
   This alone resolves the largest uncertainty.
2. **One eager step `torch.profiler`** (CPU+CUDA, `record_shapes=True`, schedule
   wait=1/warmup=1/active=2) on fixed batches after warmup. Bucket `self_cuda_time_total`
   into: GEMM (`gemm|addmm|mm|cutlass` excluding attention), attention
   (`flash|fmha|sdpa|efficient_attention|cudnn.*attn`), elementwise/LN/cast/copy/cat/
   embedding, optimizer (AdamW), CE, memcpy/other. Record **kernel count/step**,
   **CPU self time** and **GPU idle gaps** from the Chrome trace. This separates
   launch/dispatch from compute.
3. **Per-pass wall share**: time each `_encode_fast` call for the 7 passes with CUDA
   events (or filter profiler shapes by L=1,6,22,86,342,1366,5462) forward-only and
   with backward; record what % of step is pass64 vs small passes (scales 2–16) vs
   pass32. Confirm whether small passes consume 10–25% of time despite 6% of FLOPs.
4. **Memory + host timing**: `max_memory_allocated`/`max_memory_reserved`, data wait
   (`time _next_batch()` in the loop), producer CPU time, `_save()` duration,
   optimizer+clip time, compile/warmup duration. Record peaks after reset.
5. **Sanity A/B in the same session** (20–30 steps each once compile is built): eager
   E6, fastpath eager, fastpath+compile default, +winning SDPA/contig, +bf16_res,
   +fast2/fast3 if ready; fixed-batch CE parity <=1e-4 and no divergence.

Useful commands (extend `exp/bench_mfu_a100.py` first: probe B=bs + contig + kernel
names; add profile mode/per-pass/save timing; make A/B compile use `scale_weight="equal"`):

```bash
cd ~/work && . ./env.sh
# 1) backend probe + short A/B (uses cached combined cache if present)
python -u exp/bench_mfu_a100.py --d 1280 --nl 20 --nh 16 --tc_nl 20 --bs 8 \
  --cache-dir cache --cache-tag old --steps 20 --warmup 3 --out bench_533m.json
# 1B (only if testing 1B; bs4; second run)
python -u exp/bench_mfu_a100.py --d 1536 --nl 28 --nh 16 --tc_nl 24 --bs 4 \
  --cache-dir cache --cache-tag general --short-frac 0.5 --steps 15 --warmup 2 \
  --out bench_1b.json
```

```python
# 2) single-step profile snippet inside a loaded trainer/bench context
from torch.profiler import profile, ProfilerActivity, schedule
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=1, warmup=1, active=2),
             record_shapes=True) as prof:
    for _ in range(4):
        train_step()          # same code path, fixed batch, sync only at end
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40))
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
prof.export_chrome_trace("/tmp/step_trace.json")
```

---

## 2. Catalog — 10 highest-value actions

Each entry: what it is, expected gain + evidence, effort/risk, how to verify,
T4 measurability vs A100-only.

### Action 1 — `torch.compile(mode="default")` on exact fastpath + protected warmup + persistent Inductor cache

**What:** Call `torch.compile(NF.loss_fn_fast, mode="default", dynamic=False)` (or the
fast2/fast3 equivalent) around the whole 7-pass loss, under the same `autocast` context,
with `TORCHINDUCTOR_CACHE_DIR` on persistent workspace JFS; warm up with a real fwd+bwd
inside `amp_ctx`, fall back to eager on any Dynamo/Inductor runtime failure, log compile
seconds and `max_memory_allocated/reserved`. Set `TORCH_LOGS=graph_breaks,recompiles`
once; try `fullgraph=True` as a diagnostic only. After default is stable, test
`max-autotune-no-cudagraphs` (not plain max-autotune). Do not use cudagraphs at bs8.

**Expected gain:** **1.15–1.35x** central on A100 (1.10–1.45x range). Evidence: repo
measured compile **1.43–1.54x** on RTX PRO 6000 launch-bound (`OPT-TRAIN-3X-v3`),
**1.11–1.13x** on T4 d512/L6/fp16 (`OPT-TRAIN-3X-v4`), B200 fast2+compile ~1.45x
(`results/OPT-TRAIN-B200.md`); PyTorch's A100 AMP benchmark (+43/+51% across 163 models,
2023) is weaker evidence because our big GEMMs are already cuBLAS and SDPA is already a
single kernel. On A100 I expect the gain to come from fusion of LN/residual/GELU/casts
and removal of eager launch/Python gaps, not GEMM replacement. 39% → ~47–53% MFU alone.

**Effort/risk:** Low code effort (flag already wired in `exp22`, `quad_train.py run --
compile default`). Risks: first compile 1–5 min on 4 vCPU (up to 10–15 min for 1B),
Inductor runtime failure (fallback handled but verify it really resets grad state),
peak VRAM up/down at bs8, occasional graph breaks/recompiles if any shape/flag changes,
and compile-cache directory mismatch across accounts. Evaluate bs4 if bs8 compile OOMs.

**Verify:** Fixed-batch CE delta vs eager <=1e-4, CE finite and no divergence over 50–100
steps; `TORCH_LOGS=graph_breaks,recompiles` clean (or only expected); time only after
warmup; report step/s, MFU, peak alloc/reserved, compile time; run twice for noise.
Check `T4` compile gain but do not extrapolate amplitude.

**T4 measurability:** Yes for graph breaks, cache reuse, compile time, relative gain,
parity. T4 measured 1.11–1.13x on d512/L6/bs4 (`results/bench_t4_C_d512.json`); T4 is
attention-dominated and its slower GPU hides dispatch gaps, so A100 gain can be larger
(and A100 has bf16/Inductor fusions T4 cannot exercise). T4 compile at d1024/L16/bs1
may be memory-tight if Inductor adds buffers; use `--d 512 --nl 6 --nh 8 --bs 4` first.

### Action 2 — fast3: exact single-pass all-token packing (new; biggest remaining exact lever)

**What:** Implement an exact loss path where every layer processes **prefix tokens once
and all 6 query scales concatenated** in one tokenwise stream:
- Precompute `pl = net.lev(net.lev_table) + net.pos(net.pos_ids[1:])` once.
- `pre = [CLS, emb(true codes scales 1..32)]` → length 1366.
- `q_i` for scales 2..64 = `net.tok(up_int(prev_true_codes)) + pl[off_i:off_i+Q_i]`;
  concatenate all `q_i` → 5460 tokens; total stream 6826 tokens.
- Per layer: **one** LN1 + **one** qkv linear + **one** xattn LN/q/out linear + **one**
  MLP on all 6826 tokens (M = bs×6826, e.g. 54,608 at bs8 — maximal M), one fused
  xattn SDPA over all tokens (same 16 text keys), and assemble `y` from:
  prefix `SDPA(q_pre,k_pre,v_pre,is_causal=True)` (once) plus for each scale
  `SDPA(q_i, cat(k_pre[:P_i], k_i), cat(v_pre[:P_i], v_i))` (full, no mask).
  `P_i = 1 + OFFS[i]`; note original passes are mathematically identical because prefix
  tokens never see queries and causal prefix hidden states equal the first `P_i` of the
  1366-token causal prefix.
- Apply `net.ln`/`net.head` **only to query outputs** (5460 tokens) + CLS for scale 1.
- All tokenwise ops run on prefix+queries once; K/V projections for text still computed
  1× per layer outside the layer loop.
- This subsumes fast2; implement fast2 first (§Action 4) as a validation step.

**Expected gain:** **1.03–1.10x** over fast2+compile (standalone vs eager ~1.06–1.18x).
Exact FLOPs −4.63% vs production already comes from prefix-once; the extra gain vs fast2
is (a) small-pass GEMM consolidation: scales 2..16 are 6.3% of GEMM FLOPs at M=bs×(8,48,
176,688,2736); fast3 makes every tokenwise GEMM M=bs×6826; (b) tokenwise kernel launches
and Python/autograd overhead roughly 5–7x fewer per step (`~7 layer-loops` → 1);
(c) compile graph ~3–5x smaller (20 layers vs 7×20), likely shorter compile/fewer fusions
across scales. Evidence: exact token/pair counts above; measured 7.5k launches/step and
compile 1.43x on launch-bound RTX; fast2 saved activations −6.5% (CPU hooks); no A100
measurement yet — treat range as estimate. If the profiler shows pass2–16 time share
<5%, fast3's extra benefit over fast2 is small and compile-time savings dominate.

**Effort/risk:** High implementation effort; medium risk. Parity is exact math but bf16
GEMM M changes accumulation slightly (expect |dCE| ~1e-5; verify <=1e-4). Risks: K/V
`cat` per scale/layer saved for backward (fast2 already does this; measured saved bytes
−6.5% vs E6 overall, so memory should be similar; monitor peak), strided q slices for
SDPA (`.contiguous()` per query block or test Flash support), prefix/query indexing bugs,
and compile tracing of 7 SDPA branches. Fallback: keep fast2 path; gate with parity and
100-step A/B.

**Verify:** CPU fp32 tiny parity against E6/fast2 on all 7 scales (expect ~1e-5/0);
T4 fp16 parity and step A/B; on A100 fixed-batch CE delta <=1e-4, 100-step A/B, log peak
memory and compile graph time; compare `torch.profiler` kernel count.

**T4 measurability:** **Yes for correctness and relative gains**: full 7-scale parity on
fp16 with d=1024/L16/bs1 (fits 10.4 GB) or d=512/L6/bs4 (5.3 GB); small-M GEMM
microbench (§3 script) shows per-token TFLOP/s collapse at M=8..688 and recovers at large
M; kernel-count/launch reduction visible. Caveat: on T4 attention is ~67% and uses
memory-efficient attention (~7 TFLOPS), so the *time* share saved by GEMM packing is
smaller/different than A100, and T4 cannot test hd=80/96 flash behavior or A100 bf16
GEMM tiles. Use T4 to prove parity and speedup direction, A100 to set the final config.

### Action 3 — Attention backend/layout hunt (SDPA kernel probe + contiguous q/k/v + PAD128 test)

**What:** On A100, measure the actual backend/kernel on production shapes
(scale64 query Q=4096/K=5462, scale64 prefix causal 1366×1366, scale32 Q=1024/K=1366;
hd=80 for 533M, hd=96 for 1B; **B=bs** and B=1). Compare `auto`, forced
`FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION`, `MATH`, with production
non-contiguous q/k/v (stride(-2)=3d from `chunk/view/transpose`) vs `.contiguous()`.
If hd=80/96 flash is much slower than hd=128, microbenchmark `PAD128` (pad last dim to
128; adds 60% attention FLOPs for hd=80, 33% for hd=96) and use only if it wins.
Also check `sdpa_kernel` context covers only the SDPA calls (wrap whole loss or dispatch
per shape if cuDNN/relevant backend rejects small shapes). Do not merge prefix+query into
one masked SDPA (loses flash causality and materializes mask).

**Expected gain:** **0–10%** if default already uses FlashAttention and it is near-best;
**10–30%** if efficient/cuDNN/contiguous is meaningfully faster; **up to 1.5–2x** if
current default selects math or a pathological kernel. Evidence: QKV in `_encode_fast`
is non-contiguous before SDPA; T4 measurements show mem_eff vs math is 6x and attention
was 67% of a T4 step; PyTorch does not default cuDNN attention on A100; hd=80/96 are
non-power-of-two and FlashAttention may use a slower generic path. Current A100 log's
84.6 GB reserved is consistent with a memory-efficient/flash path (math fallback for
pass64 would need ~L² matrices and is unlikely to fit), but kernel names are unknown.

**Effort/risk:** Low effort (probe + flags `--sdpa`, `--contig` already in exp22); low
risk. cuDNN may throw "No available kernel" for tiny K=1/scale1 shapes; apply per-shape
fallback or only wrap eligible calls. `.contiguous()` adds ~18 GB/step copy traffic at
533M bs8 estimate (~10 ms) and might help or hurt; A/B. PAD128 increases FLOPs; never
enable without probe evidence. Verify CE parity (same math; |dCE| ~1e-5 bf16).

**T4 measurability:** **Partial.** T4 sm_75 has no FlashAttention and no cuDNN attention;
PyTorch mem_eff (cutlass fmha) is selected for hd=64 fp16. T4 can A/B non-contig vs
contiguous, mem_eff vs math, and show which shapes fail/fallback; it **cannot** tell you
hd=80/96 FlashAttention/cuDNN speed on A100. The T4 script still probes actual hd and
optionally hd=80/96 to detect unsupported kernels, but the A100 decision requires the
A100 probe (~2 min of a gate run).

### Action 4 — Enable exact fast2 prefix-once now (`--fastpath 1 --fast2 1`)

**What:** `opt/ncm_fastpath2.loss_fn_fast2` computes the 1366-token causal prefix once
per layer, caches K/V, and runs each query scale alone attending to
`[prefix[:P] | q_i]`. It is mathematically identical to production (CPU check
full 7 scales, tiny d=16/nl=1: E6 5.71958971 vs fast/fast2 5.71959019; |dCE|=4.8e-7
fp32; 0.0 on a 4-scale tiny model). It is already implemented and wired into
exp22/quad_train (`--fast2 1`, `--fastpath 1`); production has not measured it on A100.

**Expected gain:** **1.03–1.06x** from exact −4.63% FLOPs and −6.5% saved activation
bytes (measured hooks). Also removes 6 duplicate prefix layer passes → fewer launches
and less end-to-end compile IR; small extra benefit if compiled. Caveat: fast2's
`_query_encode` does `torch.cat` of prefix K/V per layer/scale; verify peak VRAM and
compile tracing of cats; fast2 currently lacks `bf16_res/contig` kwargs (extend later).

**Effort/risk:** Very low effort (flag exists), low risk. Risks: A100 bf16 CE parity
needs measuring; peak memory could differ slightly from CPU-estimated −6.5% (monitor);
fast2 correctness was verified only on tiny scales on CPU — run full 7-scale fixed-batch
parity on T4/A100.

**Verify:** Full 7-scale parity fp16/fp32; fixed-batch CE delta <=1e-4; 100-step A/B
vs fastpath/eager; check compile succeeds with cats (`TORCH_LOGS=graph_breaks`).

**T4 measurability:** **Yes, fully** for parity and relative speed (d512/L6/bs4 or
d1024/L16/bs1). T4's attention-dominated profile understates the GEMM-token saving and
overstates fixed attention; use intra-session ratios only.

### Action 5 — bf16 residual stream + dtype-aware residual/kv cast (activates native LN)

**What:** In `logits_fast`/`_encode_fast`, cast the embedding residual stream and
`cls`/`kv`/query embeddings to the **compute dtype** (bf16 for A100 `--amp bf16`;
if implementing for T4 fp16, use fp16, not bfloat16). Under AMP this makes `_ln` take
its native `F.layer_norm` branch (weights cast to stream dtype), removes fp32 residual
promotions/casts each layer, and cuts saved fp32 activations. Keep weights/optimizer
fp32. Current `--bf16-res 1` hardcodes bfloat16, so only use it on bf16/A100; add
`--res-dtype auto` if T4 use is desired. Also cast `kv` early only inside `_xattn_kv`
(its GEMM already autocasts; the meaningful memory is the residual).

**Expected gain:** **0–6% speed** (central 1–3%), **−6.8 GB peak at 533M bs8**
(PLAN activation estimate ~13.6 GB fp32 → half; verified LN inputs are all fp32 in
production), ~−5.5 GB at 1B bs4. Main value is memory headroom for compile/CUDA graph
and avoiding bs8 OOM/fragmentation, plus enabling native LN/fusions. Evidence: CPU hook
shows 35/35 LN calls on fp32; fastpath `bf16` branch dead; RTX warning: compile+ln_bf16
broke an Inductor pattern and lost ~12% in one old test (`STATE.md`), so A/B with and
without compile.

**Effort/risk:** Low code effort; medium numeric/regression risk. Residual in bf16
changes rounding; expect small CE delta (test <=1e-4 and first 100-step curve); bf16
accumulation in LN/layer norm could slightly alter convergence. On T4 fp16 residual
risks overflow in addition/residual (GradScaler does not scale activations) — verify
CE finite and gradient scale behavior; if unstable, do not use on T4.

**Verify:** Fixed-batch CE delta; 50–100 step CE curve vs baseline; A/B eager and
compiled; log peak alloc/reserved; check `_ln` actually takes native branch via a hook
or dtype print; watch for compile graph breaks and speed regressions.

**T4 measurability:** **Partial/no.** T4 has no bf16 tensor cores, and fp16 residual
has different dynamic range/overflow behavior than bf16; T4 cannot validate bf16
numerics or bf16 Inductor fusions. You can test the dtype-aware code path and parity
with fp16 residual on T4 small model, but the production decision is A100-only.

### Action 6 — Eliminate non-training GPU/credit time: combined cache, persistent Inductor cache

**What:** (a) Before starting any GPU compute, run `cloud/quad_train.py setup <conta>
--which both --wait` on the free CPU compute and **verify** `~/work/cache/codes_<tag>.npy`,
`toks_<tag>.npy` (and `toks_s_<tag>.npy` when `--short-frac 0.5`) exist; exp22 must hit
the `cache(mmap)` branch (seconds) instead of downloading/concatenating 193 parts.
(b) Persist `~/work/inductor_cache` across weekly resets; for additional accounts,
prefetch/push the compiled cache once (same torch/cuDNN/driver/GPU arch) rather than
recompiling 1–5 min per account; set `TORCHINDUCTOR_COMPILE_THREADS=4` and
`OMP_NUM_THREADS=4` on the 4-vCPU host. (c) Keep final uploads and checkpoint conversion
on free CPU after GPU stops; reserve overhead minutes conservatively in `quad_train`.

**Expected gain:** **+5–12% wall-time/credit on first/any run** if the 473 s load bug
recurs, plus 2–5 min compile avoided per account (first week) / reused later. Evidence:
`logs/a100_train_2026-12-17.log`: `parts 193 ... data ... 473.3s` out of a ~80 min
credit (≈10%); current `quad_bootstrap_cache.py`/`setup` exists but that run clearly did
not hit the combined cache. PLAN states startup should be <1 min; verify log line
`cache(mmap)` and `startup_total`. This does not raise steady-state MFU, it buys more
training minutes per $4.

**Effort/risk:** Low effort; low risk. Cache memmap ~22.4 GB for 584k general / ~4.8 GB
for old 125k; 1.5M cache ~57 GB must stay mmap (RAM 31 GB). Cross-account Inductor cache
copy is safe only with identical torch/CUDA/driver/GPU; otherwise recompile.

**Verify:** Assert `cache(mmap)` appears in startup log; time GPU start→first step;
compare step count achieved per account-hour before/after; verify cache files exist and
`meta_*.json` says complete; confirm cache directory on workspace persists after GPU
stops.

**T4 measurability:** **Partial.** Measure compile time/cache reuse and startup on T4
(yes), and synthetic mmap read speed; but Quadrillion JFS 473 s latency, HF egress
throttling, credit accounting, and free CPU workspace are A100-account-specific. The T4
run should practice the `TORCHINDUCTOR_CACHE_DIR` workflow so it is copy-paste on A100.

### Action 7 — Async checkpointing + save-every/budget hygiene

**What:** `exp22._save` currently calls `torch.save({...2.13 GB fp32 params...})`
synchronously on the main thread every `--save-every` (preset 100 for 533M; 1B ~4.3 GB),
then async uploads. On the Quadrillion 4-vCPU/JFS workspace this blocks the training
loop for the entire serialization/write (~3–15 s, unmeasured) every 100 steps (~120 s at
target 1.2 s/step) — a 1.5–10% credit tax. Replace with: on save step, clone/copy
state_dict to CPU (or directly serialize to `/dev/shm` if 2–4 GB free) quickly, then
write to `ckpt/` and upload in a daemon thread while training continues; keep an
atomic temp file + rename; ensure the final save completes before GPU stop (or via
free CPU upload path). Also choose `save-every` so at least one checkpoint lands before
budget exhaustion (`--max-minutes` already saves on time limit; make sure save frequency
and timeout margin are consistent) and avoid writing full ckpt to remote HF on GPU.

**Expected gain:** **+1–8% wall/credit** (depends on measured `t_save`; if JFS is fast
~2 s/100 steps => ~1.5%; if ~10 s => ~8%). Evidence: ckpt is 2.13 GB (533M) / ~4.3 GB
(1B); current `_save` runs inline; async uploader already exists but only for upload
after local `torch.save`; JFS write throughput unknown. Also remove per-step sync such
as `bool(mg.any())` if using FastData (fixed in `FastData2`), and keep log sync only
every 50 steps.

**Effort/risk:** Low code effort; low-medium risk (thread/disk space; ensure state_dict
tensors are copied off GPU before background write; don't mutate while saving; preserve
final checkpoint atomicity; monitor disk 100 GB JFS). Verify `t_save` in log.

**Verify:** Time `_save` pre/post; confirm step time variance/median improves and no
missed/corrupt checkpoint (load resume step); test kill/restart from async save.

**T4 measurability:** **Partial.** You can time `torch.save` of the same 2.13 GB model
on T4/kaggle disk and measure the training-loop stall; implement/test background save
correctness. Absolute JFS/Quadrillion write bandwidth and credit budget behavior only
testable on A100/CPU workspace.

### Action 8 — Per-step data/host hygiene (pinned staging, GPU casts, no mask sync)

**What:** `exp22` currently uses its own prefetch thread that builds numpy batches into
a queue, then `_to_dev` does CPU `.long()`/.bfloat16()` casts and pageable H2D copies
(`non_blocking=True` is ineffective on pageable memory). Replace with batch-sized pinned
double buffers (do **not** pin the entire 22 GB cache on a 31 GB RAM box): producer
copies `codes[idx]`/`toks[idx]` with `short_frac` selection into pinned buffers, H2D
copy on a side stream with event, cast `.long()`/`bf16` on GPU, and drop any GPU→CPU
sync (e.g. `bool(m.grad.any())`/mask check) by unconditional `masked_fill`. Keep the
dataset as mmap for general/1.5M; for old 125k (~4.8 GB) test `--cache-mmap 0` (RAM)
vs mmap. Instrument per-step `t_wait = time from loop start until batch ready` and
producer CPU time; ensure prefetch stays ahead at target ~1.1 s/step on 4 vCPU. Also
consider `num_workers`/thread priority so the producer doesn't steal CPU from Python
dispatch.

**Expected gain:** **0–3% now**, potentially **0–5%+** once steps approach 1.0–1.2 s or
if JFS random reads/thread contention cause stalls. Evidence: PLAN notes ~0.8 s/batch
read from JFS mmap for general cache; current prefetch hides it behind 1.8 s steps but
the margin shrinks at 1.1 s; `FastData`/`FastData2` design in `opt/ncm_fastpath.py`
already encodes pinned+stream prefetch (and fixes the original `FastData` prefetch
`n_prepared` AttributeError and mask sync), but exp22 does not use it; `data_fast`
matched baseline on T4/B200 (0% there) because data was in RAM/no JFS in those tests.

**Effort/risk:** Low-medium effort; low risk. Risks: pinned memory allocation mistakes
on 31 GB/1.5M setup; thread shutdown; correctness of short-fraction/text-drop mask.
Measure before/after; do not optimize data path if `t_wait` is already ~0.

**Verify:** Log `t_wait`, producer `t_prep`, H2D time, CPU utilization; A/B pinned+
prefetch vs current on A100 at fixed model; verify identical batches/order using same
seed vs production `mem_batch`; ensure no extra GPU sync in trace (CPU self time drops).

**T4 measurability:** **Partial.** Pinned/stream H2D and CPU cast microseconds are
directly measurable on T4; full-model step with synthetic mmap/cache can show whether
producer keeps up. But T4 has no Quadrillion JFS random-read latency, has different host
CPU/GPU speed ratio, and data is small/in-RAM in our T4 probes; do not infer A100 data
wait from T4.

### Action 9 — Memory/batch strategy (533M bs8 vs bs4; 1B bs4; scale-wise backward, no full checkpointing)

**What:** On A100:
- 533M: keep **bs8** if compile/bf16_res fits with margin; if compile/CUDA-graph OOM
  at bs8, use **bs4** rather than abandoning compile (PLAN estimates bs4 costs only
  ~2–5% MFU; compile gain is much larger). `bs4 + accum 2` gives effective batch 8 if
  needed, but costs an extra forward/backward per step (avoid unless required).
- 1B: target **bs4** (~61 GB estimated activations+base, should fit 85.9 GB if SDPA is
  flash/cuDNN and no math fallback); do not accept bs2 (~4–6% MFU loss) without
  diagnosing OOM: check SDPA kernel/eligibility for hd=96 first, then add `bf16_res`
  (~−5.5 GB), then implement **scale-wise backward** (compute each pass's weighted CE
  and immediately `.backward()` per scale, accumulate grads, `opt.step()` once): same
  math, no extra FLOPs, peak activations ~max over passes ≈75% of total, saves ~11 GB
  at 1B bs4 (and ~13 GB at 533M bs8). It may complicate compile (7 compiled subgraphs
  or dynamic shapes); only enable if memory requires; fallback bs2.
- **Do not use full gradient checkpointing to chase MFU:** +~25–33% extra compute and
  MFU numerator ignores recompute, net wall slowdown unless it unlocks a much larger
  batch (it doesn't here; pass64 M is already huge).
- Keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (already in exp22) and set
  `PYTORCH_ALLOC_CONF` too for torch 2.11+ if accepted; log
  `max_memory_allocated`/`max_memory_reserved` every log step, reset peaks per mode.

**Expected gain:** unlocks **1B +4–6%** versus bs2; avoids 533M bs8 compile OOM
(compile could be worth 1.2–1.3x, losing it to OOM would be far worse); memory headroom
prevents fragmentation. No direct steady-state MFU gain for 533M bs8. Evidence: PLAN
§3.3 activation estimates 53.4 GB bs8 533M, 44.1 GB bs4 1B; measured A100 log
84.6 GB reserved bs8; 1B never measured on A100; current warmup shows alloc 2.2 GB
only because it is after `zero_grad` (peak is logged later; verify with reset).

**Effort/risk:** Low-medium effort; medium risk. Scale-wise backward needs careful
weighted-loss parity (same `scale_weight`, match loss normalization/grad accumulation
and optimizer step once) and compile/perf check; bs4 fallback is trivial.

**Verify:** Fixed-batch CE/grad parity for scale-wise backward vs full backward; log
`max_memory_allocated` at bs4/bs8; confirm 1B bs4 runs without math SDPA (kernel name);
A/B bs4 vs bs8 and compile bs4; measure optimizer share.

**T4 measurability:** **Partial.** T4 cannot test 80 GB capacity or 1B bs4 (~? doesn't
fit: 1B base 16.5 GB alone > 15.6 GB T4), but can test scale-wise backward parity and
its overhead on a tiny/d512 model, and measure memory scaling of bs1 vs bs2 at d512/1024
(exp24 showed d1024/L16/bs2 OOM at 14.56 GiB, bs1 10.4 GB). Use T4 for parity/implementation;
A100-only for the memory verdict.

### Action 10 — Secondary compile/tuning knobs + exact cleanups (only after Actions 1–5)

**What:** (a) After `compile default` is stable and profiled, try
`mode="max-autotune-no-cudagraphs"` (autotunes small-pass GEMMs; on 4 vCPU compile time
can be 10–60+ min — measure once and cache; skip if cost/time not worth it).
(b) Try `reduce-overhead`/CUDA graphs at **bs4** (not bs8, graph pool adds GBs; RTX
measured graph ~1.09x eager, T4 compile+graph ~0); check VRAM and parity. (c) Exact
cleanups in fastpath/fast3: compute `net.ln+net.head` only on query positions (not
prefix), precompute `pl` once (fastpath already), reuse integer upsample (already),
keep text KV once (already), use `torch.set_float32_matmul_precision("high")` (no effect
on bf16; harmless), keep `allow_bf16_reduced_precision_reduction` default True.
(d) Skip known no-ops: dropout removal is a no-op in custom forward, `cudnn.benchmark`
irrelevant (no convs), fused CE/Liger not useful (head 0.04% FLOPs, tiny logits),
`--ce-chunk` ~0 speed, `--no-clip` <=0.6% and changes trajectory only if clip active
(log grad norm first; don't remove blindly). (e) Profile once after best config; if a
non-GEMM bucket >5% remains, target that specifically rather than adding more flags.

**Expected gain:** **0–5%** A100 after default compile; usually 0–2% on our workload.
Evidence: RTX graph 1.09x eager but compile already subsumes much; T4 max-autotune/
combined implementation ~1.0–1.13x (`OPT-TRAIN-3X-v4`); max-autotune compile cost on
4 vCPU; exact cleanups <0.5%. Risk: graph pool OOM/fragmentation, compile cache size,
long compile burn. Keep only if verified >2–3% on the fixed-batch A/B.

**Verify:** Same A/B protocol; fixed-batch CE parity; compile/max-autotune wall and
cache size; VRAM; no recompiles; run two repeats to beat ±15–25% T4/A100 session noise
(A100 runs are usually tighter, but GPU clock/credit sessions vary).

**T4 measurability:** **Yes mechanically** (graph capture, autotune presence, kernel
count) but **expected gain ~0 on T4** and absolute compile time/memory differs; A100
decision.

---

## 3. Free T4 microbenchmark kit (while waiting for A100 credits)

### 3.1 What T4 can and cannot answer

**T4 can measure (fp16, sm_75, 16 GB, no bf16 tensor cores, no flash-attn):**
- Correctness/parity (fixed-batch CE) of fast/fast2/fast3/contig branches at full
  7-scale structure on a smaller width/depth; fp16 error behavior/finite CE/GradScaler.
- Relative step speed eager vs fastpath vs fast2 vs compile (and fast3 once implemented)
  at d=512/L6/nh8/tc6/bs4 (fits ~5.3 GB) or d=1024/L16/nh16/tc16/bs1 (fits ~10.4 GB;
  bs2 OOM per existing exp24 result).
- Attention kernel availability/fallback: mem_eff vs math vs auto, contiguous vs
  non-contiguous q/k/v, scale64/prefix/scale32 shapes; kernel names via profiler.
- Small-M vs concatenated GEMM scaling (M=1..5462×bs) in fp16 — quantifies the
  fast3 packing motivation and how bad small-pass M is on Turing.
- Kernel count/step, CPU launch time, GPU idle gaps (as a relative ratio), compile
  time/graph breaks/cache reuse, peak memory scaling with bs/model width, checkpoint
  save stall, pinned/H2D cast overhead.

**T4 does NOT transfer to A100 (explicit):**
- **bf16 numerics/performance**: no bf16 tensor cores on sm_75; native bf16 LN,
  residual bf16 rounding, bf16 GEMM accumulation, and bf16 Inductor fusions cannot be
  validated. fp16 overflow/dynamic range is not bfloat16's.
- **Attention kernel**: no FlashAttention on sm_75 and no cuDNN attention (sm80+);
  T4's efficient/fmha_cutlass ops on hd=64 are different kernels from A100's flash/
  cuDNN on hd=80/96. T4 attention is ~67% of step; A100 attention share is likely much
  smaller and hd=80/96 non-power-of-two behavior is A100-only.
- **Absolute MFU/throughput**: A100 312 TFLOP/s bf16 vs T4 ~65 TFLOP/s fp16; HBM
  bandwidth (~2 TB/s vs 320 GB/s), SM count, L2, cuBLAS tile choices and shapes differ.
  Never quote T4 MFU as A100 MFU; use intra-session ratios only.
- **Host/dispatch visibility**: T4 GPU is slow enough that CPU launch gaps are better
  hidden; compile/launch gains on A100 (fast GPU, 4 vCPU host) can be much larger.
- **Memory capacity/allocator**: T4 14.56 GiB vs A100 85.9 GB; bs8/1B bs4 fit,
  expandable-segments behavior, CUDA-graph pool risk, 1B OOM diagnosis are A100-only.
- **Quadrillion-specific ops**: 473 s JFS/HF cache load, credit/reset/budget,
  async checkpoint to JFS, workspace persistence, 4-vCPU contention are A100/cloud-only.
- **Architecture levers** (subpix/D16/fine-depth): T4 showed 3–6x but they change the
  model/objective and are excluded from MFU of the 533M/1B model.

### 3.2 T4 script (self-contained; place at repo root on Kaggle)

Save as `t4_mfu_probe.py` next to `exp/`, `opt/`, `_opt/`. It hashes nothing and touches
no accounts/credentials; uses random batches, fp16 autocast + GradScaler, cleans up
between modes. It probes SDPA shapes/backends/contiguity, small-M GEMMs, parity of
E6 vs fast/fast2/(optional fast3), and step speed eager/fast/fast2/compile (+optional
fast3 compile), and prints/saves CUDA kernel tables.

```python
#!/usr/bin/env python
"""Free-T4 (fp16, sm_75, 16GB) probe for NCM xattn training levers.
Run on Kaggle T4 from repo root:
  python t4_mfu_probe.py --d 512  --nl 6  --nh 8  --tc_nl 6  --bs 4 --steps 15 --out t4_d512.json
  python t4_mfu_probe.py --d 1024 --nl 16 --nh 16 --tc_nl 16 --bs 1 --steps 10 --out t4_d1024.json
Relative effects only; see docs/MFU-ACTIONS-10.md §3.4 for what does not transfer.
"""
import argparse, gc, json, os, sys, time
from functools import partial
os.environ.setdefault("HIRES_DOWN", "8")
os.environ.setdefault("HF_TOKEN", "x")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "exp"), os.path.join(HERE, "opt"), os.path.join(HERE, "_opt")):
    if p not in sys.path:
        sys.path.insert(0, p)
import exp6_text_xattn as E6
import ncm_fastpath as NF
try:
    import ncm_fastpath2 as NF2
except Exception:
    NF2 = None
try:
    import ncm_fast3 as NF3          # optional: implement loss_fn_fast3 for the packed path
except Exception:
    NF3 = None
from infer_opt import TX, K_HIRES
DEV = "cuda"

def log(*a): print(*a, flush=True)

def sdpa_ctx(name):
    from contextlib import nullcontext
    if not name or name == "auto": return nullcontext()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    m = {"flash": SDPBackend.FLASH_ATTENTION, "mem_eff": SDPBackend.EFFICIENT_ATTENTION,
         "math": SDPBackend.MATH}
    if hasattr(SDPBackend, "CUDNN_ATTENTION"): m["cudnn"] = SDPBackend.CUDNN_ATTENTION
    if name not in m: raise ValueError(name)
    return sdpa_kernel([m[name]])

def make_batch(bs, seed=0):
    g = np.random.default_rng(seed)
    codes = g.integers(0, K_HIRES, size=(bs, 5461), dtype=np.uint8)
    toks = (g.standard_normal((bs, 16, 512)) * 0.1).astype(np.float16)
    x = torch.from_numpy(codes).long().to(DEV)
    tk = torch.from_numpy(toks).bfloat16().to(DEV)   # same as exp22 H2D; tc.kv() upcasts
    return x, tk

def top_cuda_kernels(prof, n=25):
    rows = []
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None: t = getattr(e, "self_cuda_time_total", 0)
        if t and t > 0: rows.append((float(t), e.key))
    rows.sort(reverse=True)
    return [{"name": k, "self_us": round(t, 1)} for t, k in rows[:n]]

def profile_once(fn, warm=1):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(); torch.cuda.synchronize()
    return top_cuda_kernels(prof, 30)

def probe_sdpa(a, out):
    hd_list = [a.d // a.nh] if a.probe_hd == "auto" else [int(x) for x in a.probe_hd.split(",")]
    nh, res = a.nh, {}
    for hd in hd_list:
        log("=== SDPA probe hd=%d nh=%d (B=1 fp16 fwd+bwd) ===" % (hd, nh))
        for tag, Q, K in [("scale64_q", 4096, 5462), ("scale64_pre", 1366, 1366),
                          ("scale32_q", 1024, 1366)]:
            for contig in (False, True):
                for bname in ("auto", "mem_eff", "math", "flash", "cudnn"):
                    key = "%s/hd%d/%s/c%d" % (tag, hd, bname, int(contig))
                    try:
                        if contig:
                            q = torch.randn(1, nh, Q, hd, device=DEV, dtype=torch.float16, requires_grad=True)
                            k = torch.randn(1, nh, K, hd, device=DEV, dtype=torch.float16, requires_grad=True)
                            v = torch.randn(1, nh, K, hd, device=DEV, dtype=torch.float16, requires_grad=True)
                            leaves = (q, k, v)
                        else:
                            qp = torch.randn(1, Q, 3 * nh * hd, device=DEV, dtype=torch.float16, requires_grad=True)
                            kp = torch.randn(1, K, 3 * nh * hd, device=DEV, dtype=torch.float16, requires_grad=True)
                            q = qp[:, :, :nh * hd].view(1, Q, nh, hd).transpose(1, 2)
                            k = kp[:, :, :nh * hd].view(1, K, nh, hd).transpose(1, 2)
                            v = kp[:, :, nh * hd:2 * nh * hd].view(1, K, nh, hd).transpose(1, 2)
                            leaves = (qp, kp)
                        is_causal = (tag == "scale64_pre")
                        def call():
                            with sdpa_ctx(bname):
                                y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
                            y.sum().backward()
                            for t in leaves: t.grad = None
                        for _ in range(2): call()
                        torch.cuda.synchronize(); t0 = time.time(); it = a.probe_iters
                        for _ in range(it): call()
                        torch.cuda.synchronize()
                        ms = (time.time() - t0) / it * 1000.0
                        res[key] = round(ms, 3)
                        log("  %-12s contig=%d %-8s %8.2f ms" % (tag, int(contig), bname, ms))
                    except Exception as e:
                        res[key] = "ERR:" + str(e).split("\n")[0][:90]
                        log("  %-12s contig=%d %-8s ERR %s" % (tag, int(contig), bname,
                                                               str(e).split("\n")[0][:90]))
                    finally:
                        try: torch.cuda.empty_cache()
                        except Exception: pass
    out["sdpa_probe"] = res
    try:
        hd = hd_list[0]
        qp = torch.randn(1, 4096, 3 * nh * hd, device=DEV, dtype=torch.float16, requires_grad=True)
        kp = torch.randn(1, 5462, 3 * nh * hd, device=DEV, dtype=torch.float16, requires_grad=True)
        q = qp[:, :, :nh * hd].view(1, 4096, nh, hd).transpose(1, 2)
        k = kp[:, :, :nh * hd].view(1, 5462, nh, hd).transpose(1, 2)
        v = kp[:, :, nh * hd:2 * nh * hd].view(1, 5462, nh, hd).transpose(1, 2)
        def call():
            y = F.scaled_dot_product_attention(q, k, v)
            y.sum().backward(); qp.grad = kp.grad = None
        out["sdpa_kernels_auto_noncontig"] = profile_once(call)
    except Exception as e:
        log("sdpa kernel profile failed", str(e)[:120])

def probe_gemm(a, out):
    d = a.d
    Ms = sorted(set(int(m * a.bs) for m in (1, 6, 22, 86, 342, 1366, 5462)))
    rows = []
    log("=== small-M GEMM probe d=%d (qkv linear d->3d, fp16, fwd+bwd) ===" % d)
    for M in Ms:
        w = torch.randn(3 * d, d, device=DEV, dtype=torch.float16, requires_grad=True)
        x = torch.randn(M, d, device=DEV, dtype=torch.float16, requires_grad=True)
        def call():
            y = F.linear(x, w); y.sum().backward(); x.grad = w.grad = None
        for _ in range(2): call()
        torch.cuda.synchronize(); t0 = time.time(); it = 5
        for _ in range(it): call()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / it * 1000.0
        tf = (18.0 * M * d * d) / (ms * 1e-3) / 1e12
        rows.append({"M": M, "ms": round(ms, 4), "tflops": round(tf, 2)})
        log("  M=%6d %8.4f ms  %6.2f TFLOP/s (fp16)" % (M, ms, tf))
    out["gemm_probe"] = rows

def build_and_bench(name, loss_fn, a, out):
    gc.collect(); torch.cuda.empty_cache()
    torch.manual_seed(0)
    net = TX(K_HIRES, E6.SCALES, E6.LSUM, d=a.d, nl=a.nl, nh=a.nh).to(DEV).train()
    tc = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl).to(DEV).train()
    x, tk = make_batch(a.bs, 1)
    ps = list(net.parameters()) + list(tc.parameters())
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            ce_fixed = float(loss_fn(net, tc, x, tk))
    except Exception as e:
        return {"error": "ce:" + str(e).split("\n")[0][:120]}
    opt = torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    fn = loss_fn
    t0 = time.time()
    if a.compile and name.endswith("_compile"):
        try:
            fn = torch.compile(loss_fn, mode=a.compile_mode, dynamic=False)
        except Exception as e:
            log("%-16s COMPILE_ERR %s" % (name, str(e).split("\n")[0][:120]))
            return {"error": "compile:" + str(e).split("\n")[0][:120]}
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = fn(net, tc, x, tk)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        scaler.step(opt); scaler.update()
        return loss
    try:
        for _ in range(max(2, a.warmup)): step()
        torch.cuda.synchronize()
        warm_s = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t1 = time.time(); last = None
        for _ in range(a.steps): last = step()
        torch.cuda.synchronize()
        ms = (time.time() - t1) / a.steps * 1000.0
        alloc = torch.cuda.max_memory_allocated() / 1e9
        resv = torch.cuda.max_memory_reserved() / 1e9
        r = {"ms_step": round(ms, 2), "samp_s": round(a.bs / (ms * 1e-3), 4),
             "ce_fixed": round(ce_fixed, 6), "ce_last": round(float(last.detach()), 6),
             "warm_s": round(warm_s, 2), "peak_alloc_gb": round(alloc, 3),
             "peak_reserved_gb": round(resv, 3), "fp16_scale": float(scaler.get_scale())}
        log("%-16s %8.2f ms/step %7.3f samp/s ce %.5f/%.5f alloc %.2f res %.2f GB warm %.1fs"
            % (name, ms, r["samp_s"], ce_fixed, r["ce_last"], alloc, resv, warm_s))
        if a.profile and name in ("fast", "fast2", "fast_compile"):
            try: r["kernels"] = profile_once(step)
            except Exception as e: log("profile failed", str(e)[:100])
        out["modes"][name] = r
        return r
    except Exception as e:
        msg = str(e).split("\n")[0][:160]
        log("%-16s FAIL %s" % (name, msg))
        out["modes"][name] = {"error": msg}
        return out["modes"][name]
    finally:
        try: del opt, net, tc
        except Exception: pass
        gc.collect(); torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--nl", type=int, default=6)
    ap.add_argument("--nh", type=int, default=8)
    ap.add_argument("--tc_nl", type=int, default=6)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--amp", default="fp16", choices=["fp16"])
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--probe", type=int, default=1)
    ap.add_argument("--probe-hd", default="auto", help="auto or comma list, e.g. 64,80,96")
    ap.add_argument("--probe-iters", type=int, default=2)
    ap.add_argument("--gemm-probe", type=int, default=1)
    ap.add_argument("--profile", type=int, default=1)
    ap.add_argument("--out", default="t4_mfu_probe.json")
    a = ap.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA required (run on Kaggle T4)")
    log("torch", torch.__version__, "gpu", torch.cuda.get_device_name(0),
        "cap", torch.cuda.get_device_capability(0),
        "mem %.2fGB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
    out = {"config": vars(a), "modes": {}}
    make_batch(1, 0)
    if a.probe: probe_sdpa(a, out)
    if a.gemm_probe: probe_gemm(a, out)

    E6_SW = partial(E6.loss_fn, scale_weight="equal")
    log("=== parity (fixed batch, fp16 autocast, same seed) ===")
    torch.manual_seed(0)
    netp = TX(K_HIRES, E6.SCALES, E6.LSUM, d=a.d, nl=a.nl, nh=a.nh).to(DEV).eval()
    tcp = E6.TextCond(d=a.d, nh=a.nh, nl=a.tc_nl).to(DEV).eval()
    xp, tkp = make_batch(a.bs, 1)
    ces = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for nm, fnm in [("E6", E6_SW),
                        ("fast", partial(NF.loss_fn_fast, scale_weight="equal")),
                        ("fast_contig", partial(NF.loss_fn_fast, scale_weight="equal", contig=True))]:
            try: ces[nm] = float(fnm(netp, tcp, xp, tkp))
            except Exception as e: ces[nm] = "ERR:" + str(e).split("\n")[0][:80]
        if NF2 is not None:
            try: ces["fast2"] = float(NF2.loss_fn_fast2(netp, tcp, xp, tkp, scale_weight="equal"))
            except Exception as e: ces["fast2"] = "ERR:" + str(e).split("\n")[0][:80]
        if NF3 is not None:
            try: ces["fast3"] = float(NF3.loss_fn_fast3(netp, tcp, xp, tkp, scale_weight="equal"))
            except Exception as e: ces["fast3"] = "ERR:" + str(e).split("\n")[0][:80]
    ref = ces.get("E6")
    for k, v in ces.items():
        dlt = abs(v - ref) if isinstance(v, float) and isinstance(ref, float) else None
        log("  %-12s %s %s" % (k, v, "" if dlt is None else "|d|=%.2e" % dlt))
    out["parity"] = ces
    del netp, tcp; gc.collect(); torch.cuda.empty_cache()

    modes = [("eager_E6", E6_SW), ("fast", partial(NF.loss_fn_fast, scale_weight="equal")),
             ("fast_contig", partial(NF.loss_fn_fast, scale_weight="equal", contig=True))]
    if NF2 is not None: modes.append(("fast2", partial(NF2.loss_fn_fast2, scale_weight="equal")))
    if NF3 is not None:
        modes.append(("fast3", partial(NF3.loss_fn_fast3, scale_weight="equal")))
    if a.compile:
        modes.append(("fast_compile", partial(NF.loss_fn_fast, scale_weight="equal")))
        if NF2 is not None:
            modes.append(("fast2_compile", partial(NF2.loss_fn_fast2, scale_weight="equal")))
        if NF3 is not None:
            modes.append(("fast3_compile", partial(NF3.loss_fn_fast3, scale_weight="equal")))
    log("=== step modes (%d timed steps each, T4 fp16) ===" % a.steps)
    for name, fn in modes:
        build_and_bench(name, fn, a, out)
    open(a.out, "w").write(json.dumps(out, indent=1))
    log("SAVED", a.out)

if __name__ == "__main__":
    main()
```

Run commands (Kaggle T4 notebook, after uploading script/repo files):

```bash
# fast, safe: 5.3 GB peak, known to fit 14.56 GiB T4, ~10-20 s per mode
python t4_mfu_probe.py --d 512 --nl 6 --nh 8 --tc_nl 6 --bs 4 --steps 15 \
  --compile-mode default --out t4_d512.json

# production-like width but small batch: ~10.4 GB peak, bs2 OOM on T4
python t4_mfu_probe.py --d 1024 --nl 16 --nh 16 --tc_nl 16 --bs 1 --steps 10 \
  --compile-mode default --out t4_d1024.json

# attention hd=80/96 behavior probe only (expect fallback/errors on sm_75; records why)
python t4_mfu_probe.py --d 512 --nl 6 --nh 8 --tc_nl 6 --bs 4 --probe 1 \
  --probe-hd 64,80,96 --probe-iters 1 --gemm-probe 0 --compile 0 --profile 0 \
  --out t4_hd_probe.json

# optional after implementing fast3: uncomment import ncm_fast3 with loss_fn_fast3;
# script auto-runs fast3 parity + modes. CPU tiny parity command (local, free):
# python - <<'PY' ... patch SCALES to [1,2,4,8], compare E6/fast/fast2/fast3 fp32 ... PY
```

What to read from T4 JSON:
- `parity`: E6 vs fast/fast2/fast3 fixed-batch CE; fp16 `|dCE|` should be ~1e-4 or
  lower, no NaN; flag if >1e-3.
- `sdpa_probe`/`sdpa_kernels_auto_noncontig`: confirms which kernel runs on sm_75
  (expected `fmha_cutlass*` mem_eff, not flash) and whether non-contiguous q/k/v hurts;
  does **not** predict A100 flash hd80/96.
- `gemm_probe`: TFLOP/s vs M curve; expect huge drop at M=6..688 and recovery by
  M=1366/5462; quantifies fast3 consolidation motivation (not A100 absolute values).
- `modes`: intra-session ms/step ratios, peak memory, `kernels` lists (kernel count and
  attention share). T4 compile gain ~1.1x, not A100's expected 1.2–1.35x.
- `config`: archive with JSON; record torch/cuDNN version, T4 clock/session.

### 3.3 A100 gate commands (after T4; 10–15 min on one account)

```bash
# CPU FREE first: build/verify combined cache on the account workspace
python cloud/quad_train.py setup <conta> --which both --wait
# verify on CPU: ls -lh ~/work/cache && cat ~/work/cache/meta_*.json

# GPU: one short gate session (20-25 steps/mode; compile warmup billed but once)
python cloud/quad_train.py run <conta> 533m_old --compile default --fastpath 1 \
  --fast2 1 --sdpa auto --max-minutes 15
# or directly inside workspace for bench_mfu_a100/profiling:
# python -u exp/bench_mfu_a100.py --d 1280 --nl 20 --nh 16 --tc_nl 20 --bs 8 \
#   --cache-dir cache --cache-tag old --steps 20 --warmup 3 --out bench_533m.json
```

Before the long run, record: actual SDPA kernel names per shape, profile bucket table,
per-pass share, data wait/`_save`/optimizer ms, compile seconds + peak VRAM, fixed-batch
CE delta, and 20–30 step MFU of the best config. Only then commit the account-hour with
`save-every 50`, `--max-minutes`, final CPU upload.

### 3.4 Realistic MFU/account ladder (533M bs8, 312 TF/s peak)

Illustrative central path (not additive guarantees; rerun A/B after each major change):

| config | speedup vs eager | step s | MFU | note |
|---|---:|---:|---:|---|
| measured eager E6 | 1.00x | 1.81 | 39.2% | 0.55 step/s |
| + fastpath/fast2 exact | 1.04–1.06x | ~1.71–1.74 | ~41% | −4.6% FLOPs, −6.5% saved mem |
| + compile default | 1.25–1.35x cumulative | 1.34–1.45 | 49–53% | biggest single lever; A100 unmeasured |
| + fast3 packed tokens | 1.35–1.45x cumulative | 1.25–1.34 | 53–57% | smaller compile graph too |
| + winning attention/contig | 1.40–1.50x cumulative | 1.21–1.29 | 55–59% | depends on hd80/96 probe |
| + bf16 residual | 1.43–1.53x cumulative | 1.18–1.27 | 56–60% | −6.8 GB; check parity |
| **65% stretch** | **1.66x** | **1.095** | **65%** | needs high-end GEMM+attention and <7–10% overhead |

At 1.36 useful h/account-week ($4 / $2.84/h minus ~2–3 min overhead): 533M old 0.5 epoch
= 7825 steps at bs8 takes 3.93 h eager (~3 accounts), 2.7 h at 55% MFU (~2 accounts),
2.4 h at 65% (~2 accounts); 1B 0.1 epoch 150k imgs = 37,500 steps at bs4 (52.52 TF/
sample): at 39% 17.9 h (~13 accounts), 11.7 h at 60% (~9 accounts), 10.8 h at 65%
(~8 accounts). Fast3's exact FLOP saving gives the same wall-time percentage gain
whether or not it is reflected in MFU numerator (numerator convention remains
27.744/52.520 TFLOP/sample; do not inflate it).

---

## 4. Key evidence pointers

- `docs/MFU-65-PLAN.md` — FLOPs accounting, activation model, P0 protocol, ceiling
  scenarios; corrected here in §0.1.
- `logs/a100_train_2026-12-17.log` — measured 533M bs8 bf16 eager: 0.55–0.56 step/s,
  warmup 2.6364, reserved 84.6 GB; `parts 193 ... data 473.3s`.
- `opt/ncm_fastpath.py` — exact fastpath (`loss_fn_fast`, `_xattn_kv`, `_up_int`,
  `FastData`, `compile_loss`, `flops_per_sample`), `opt/ncm_fastpath2.py` — fast2
  prefix-once; CPU parity/fast2 verified locally (full 7 scales tiny d=16/nl=1:
  E6 5.71958971 vs fast/fast2 5.71959019, |dCE|=4.8e-7 fp32).
- `exp/exp22_train_xattn_aligned_400m.py` — current trainer flags/compile fallback/
  logging/presets; `exp/bench_mfu_a100.py` — existing A100 probe/A-B; `exp/exp24_xattn_opt.py`
  — T4 architecture ladder (stale for production parity, see §0.1).
- `results/bench_t4_A_d1024.json`, `bench_t4_B/C_d512.json`, `prof_t4_d512.json` —
  T4 fp16 baseline/compile/attention-dominated profile; `docs/OPT-TRAIN-3X-v4.md`.
- `docs/OPT-TRAIN-3X-v3.md` / `STATE.md` — RTX PRO 6000 compile 1.43–1.54x, graph 1.09x,
  ln_bf16 warning, 7573 launches/step; `results/OPT-TRAIN-B200.md` — CPU parity
  (fast CE delta 0.00 fp32, 1.05e-5 bf16) and B200 estimates.
- Local CPU checks for this report: `flops_per_sample` outputs 27.744/52.520 TFLOP;
  LN hooks all `torch.float32` (35 calls) under bf16 autocast; saved tensor bytes full
  7-scale tiny model: fast2/E6=0.937, fast/E6=0.991; full-scale pair count 24,860,901 →
  fast2 24,798,229; token count 7285→6826.
