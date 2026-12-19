# Exact optimizer/clip optimization for NCM 1B on A100 400W

Scope: read-only repo, scratch only under `logs/research_clip/`.

## Current cost (measured, `logs/acc7_profile_ma.txt`, A100 80GB, bs4)
- `clip_grad_norm_ + fused AdamW` phase: **25.9 ms/step**
- `aten::_fused_adamw_` alone: **18.0 ms/step**
- clip = `_foreach_norm` + `_foreach_mul_`: **~7.9 ms/step**
- 1B params = 496 fp32 tensors, **1,030,008,064 elems = 4.120 GB per fp32 copy**
- Traffic: norm read G 4.12 GB + mul read/write G 8.24 GB + AdamW read P/G/M/V 16.48 GB + write P/M/V 12.36 GB = **41.20 GB** -> measured 1.59 TB/s.
- Fused clip+AdamW removes the 8.24 GB mul read/write: **32.96 GB** (-20% traffic). At same bandwidth: **20.7 ms**, saving **~5.2 ms**. A tuned Triton kernel at ~1.75-1.8 TB/s gives ~18.3-18.8 ms, saving **~7-7.6 ms** vs the 25.9 ms baseline. This is the only exact >=6 ms lever; target 6.4 ms needs near-peak kernel bandwidth or ~0.5-1 ms additional trim.

## Ranked options

### 1. RECOMMENDED: custom Triton fused clip + AdamW (exact math)
File: `logs/research_clip/fused_clip_adamw.py` (`FusedClipAdamW`).
- Computes total norm exactly as `clip_grad_norm_` (`_foreach_norm` + `linalg.vector_norm`, same stack), then `clip_coef = clamp(max_norm/(total_norm+1e-6), max=1.0)` as a 0-dim CUDA fp32 tensor (no CPU sync).
- One Triton kernel over a flat virtual tiling of all 496 params/tensors via int64 pointer arrays; each block loads `p/g/m/v`, multiplies `g * clip_coef` in registers, applies exact fused-AdamW formulas (`tl.fma` form matching PyTorch C++), and writes only `p, m, v`. Grad buffer is not rewritten.
- No per-tensor Python launch overhead (single kernel launch; grid ~503k blocks at BLOCK=2048).
- Expected: **5.2-7.0 ms/step** (central ~5.5-6.2 ms; test BLOCK/warps). Fallback to exact torch baseline on CPU/non-Triton/unsupported layout.
- Risks: Triton syntax/compile on torch 2.14.1+cu130 (uses `tl.fma`, int64->pointer cast `.to(tl.pointer_type(tl.float32))`, same patterns as Inductor); fp32 FMA/rounding gives ~1e-7 parity differences (same equations, no algorithmic change); assumes all params receive grads and are contiguous fp32 (true for trainer). State is not saved by current trainer (`save_ckpt` saves model only), so no optimizer state_dict compatibility issue.

### 2. Exact skip of `_foreach_mul_` when clip_coef == 1.0 (fallback if Triton blocked)
If the training grad norm is usually `<= max_norm - 1e-6`, `clip_coef` clamps to exactly 1.0 and `grad * 1.0` is an exact identity for finite normal fp32 (except NaN signed payload; guard finite). Replace `clip_grad_norm_` with:
```python
total_norm = torch.nn.utils.get_total_norm(grads, 2.0, foreach=True)
c = torch.clamp(clip / (total_norm + 1e-6), max=1.0)
if float(c) != 1.0:  # host .item() sync; exact identity otherwise
    torch.nn.utils.clip_grads_with_norm_(ps, clip, total_norm, foreach=True)  # or _foreach_mul_(grads, c)
opt.step()
```
Expected 5.1 ms only on non-clipping steps, 0 ms when clipping, plus one host sync. Must measure `total_norm` distribution. Not sufficient if clip is active often.

### 3. Native fused AdamW `grad_scale` hack (not exact bitwise, only ~2.5 ms)
Set `opt.grad_scale = (1.0 / clip_coef).to(device)` (attribute read by `AdamW.step`; fused kernel does `grad /= *grad_scale_ptr`). Saves only mul read (writes scaled grad back 4.12 GB), ~2.5 ms; division-by-reciprocal differs ~1 ulp and writes grads. Not recommended.

### 4. Rejected: eps/state/lr trick
For step t>1, `m_t = b1*m_{t-1} + (1-b1)*c*g_t`, `v_t = b2*v_{t-1} + (1-b2)*c^2*g_t^2`; past states are not scaled by c, so c cannot be absorbed into lr/eps/weight_decay without rescaling states (extra full read/write, worse) and it is not exact. At t=1 eps also breaks lr-scalar equivalence. `adamw`/`adamw_foreach` measured ~70 ms before fused (slower). `torch.compile` cannot fuse a global norm reduction with the update across 4 GB grads; no gain expected.

## Parity/benchmark commands (run on A100, from repo root)
```bash
# small tensor parity vs clip_grad_norm_ + torch.optim.AdamW(fused=True)
python logs/research_clip/parity_bench_gpu.py --mode parity

# full 1B-shape microbench: clip pieces, baseline, fused custom variants
python logs/research_clip/parity_bench_gpu.py --mode bench --iters 30 \
  --configs 1024:4,2048:4,2048:8,4096:8
```
Parity checks both clip-active and clip-inactive, 4 steps, params + `exp_avg` + `exp_avg_sq` + total_norm. Expect max diffs ~1e-6 or lower (fp32 FMA ordering); assert thresholds in script.

## Integration into trainer (on remote copy only; do not touch repo from research)
In `make_model`, for `optim=adamw_fused` + `clip>0`, create `FusedClipAdamW(ps, lr=a.lr, betas=(0.9,0.95), eps=1e-8, weight_decay=0.01, max_norm=a.clip, block_size=2048, num_warps=4)`. In `do_step`/`run_bench` remove the `if a.clip > 0: clip_grad_norm_` call and keep `opt.step()`. `zero_grad(set_to_none=True)` is implemented identically.
