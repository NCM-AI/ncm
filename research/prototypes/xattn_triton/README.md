# Triton cross-attention for NCM 1B fastpath (scratch research)

Read-only on the repo; everything here is new scratch. No GPU jobs were launched.
Target host: RTX 6000 Ada 300W, torch 2.14.1+cu130 (Triton 3.6.0), fastpath
`d=1536, nl=27, nh=16, tc_nl=27`, `B=2`, `Q=6826`, `KV=16`, `hd=96`.

## Files

| file | purpose |
|---|---|
| `xattn_triton.py` | self-contained Triton fwd + full bwd custom autograd (`torch.autograd.Function`), SDPA/math fallback |
| `parity_xattn.py` | GPU parity vs `torch.nn.functional.scaled_dot_product_attention` FLASH: output, dQ, dK, dV (max_abs/rmse/rel_l2) + fastpath-layout autograd test + fallback test |
| `bench_xattn.py` | GPU microbenchmark flash vs custom, `B=2` and `B=4`, fwd and fwd+bwd, config sweep, JSON output |

No existing repo file was modified.

## Kernel design (specialized Q=6826, KV=16, hd=96, bf16)

- `hd=96` is split **64 + 32** (`tl.arange(0,64)` + `64 + tl.arange(0,32)`); there is
  no `tl.arange(0,96)`. KV is a single `tl.arange(0,16)` tile (no online softmax
  needed). All `tl.dot` operands are >=16 on every dim and bf16.
- Forward grid `(ceil(Q/BLOCK_Q), B*H)`; each program:
  - loads `Q` directly with arbitrary BHSD strides (so fastpath's non-contiguous
    `q2 = linear(...).view(B,L,nh,hd).transpose(1,2)` does not need `.contiguous()`);
  - `S = dot(q0,k0^T) + dot(q1,k1^T)` (fp32 accumulation), `S *= 1/sqrt(96)`;
  - fp32 max-subtracted softmax, cast `P` to bf16 for `O = P @ V` (fp32 accum);
  - `out_layout="bshd"` allocates contiguous `[B,Q,H,96]`; the kernel writes it via
    BHSD-shaped strides `(Q*H*D, D, H*D, 1)`, so `out.reshape(B,Q,H*96)` is a
    **zero-copy view**. `out_layout="bhsd"` returns SDPA-compatible contiguous BHSD.
  - Q=6826 tail rows are masked on loads and stores (no padded garbage).
- Backward kernel grid `(B*H, SPLIT_Q)` (two-stage split-Q, no global atomics):
  - recomputes fp32 `S/P` from Q,K; `dP = dO V^T`; `delta = rowsum(P*dP)`;
    `dS = P*(dP-delta)`;
  - `dQ = scale * dS_bf16 @ K` block-local, written directly into either BHSD
    contiguous storage or BSHD storage matching the fastpath q2 strides (so the
    transpose-backward/view-backward to `F.linear` is also zero-copy);
  - accumulates `dK_partial = dS_bf16^T @ Q`, `dV_partial = P_bf16^T @ dO` in fp32
    registers across its assigned Q blocks (`SPLIT_Q` partial buffers of shape
    `[SPLIT_Q, B*H, 16, 96]` fp32);
  - `_xattn_bwd_reduce_kernel` (grid `B*H*16`) sums the SPLIT_Q fp32 partials and
    casts to bf16 `dK,dV`. Deterministic, no fp32 atomics.
- Loop is `for it in range(0, ITERS)` with `ITERS = cdiv(cdiv(Q,BLOCK_Q),SPLIT_Q)`
  as a `tl.constexpr`; extra iterations are fully masked (`p=dS=0`, masked stores).
  This avoids dynamic-start `range(split,...)` and works in Triton 3.6 interpreter
  and compiler.
- Fallback: missing Triton, `NCM_XATTN_TRITON=0`, or a synchronous kernel
  compile/launch failure in the eager wrapper switches to PyTorch SDPA (and explicit
  fp32 softmax math if SDPA fails). Backward failures in eager use
  `torch.autograd.grad` on the SDPA fallback, so training still gets exact grads.
  `reset_triton_state()` clears the sticky broken flag. Under `torch.compile`,
  `xattn_triton` directly calls the custom Function (no try/except) so Dynamo can
  trace the launches; a kernel compile error surfaces during compile/warmup instead
  of silently falling back.

Default config in `xattn_triton.py`: `block_q_fwd=128, warps_fwd=8,
block_q_bwd=64, split_q=8, warps_bwd=4, num_stages=1`.

## Commands (on the GPU host, from repo root or scratch dir)

```bash
# 1) Parity: output + dQ/dK/dV vs flash, production strides (both k/v layouts),
#    both out layouts, fastpath zero-copy autograd chain, SDPA fallback.
python logs/research_xattn_triton/parity_xattn.py
# add --fp32-ref to also print custom/flash vs exact fp32 autograd (same bf16 inputs)

# 2) Microbenchmark B=2 and B=4 (default config).
python logs/research_xattn_triton/bench_xattn.py --iters 100
# config sweep (compiles a handful of constexpr variants; warmup excludes compile):
python logs/research_xattn_triton/bench_xattn.py --sweep --iters 100
# explicit configs: bf,bw,split,wf,wb,stages; save JSON under scratch:
python logs/research_xattn_triton/bench_xattn.py --B 2,4 --iters 100 \
  --configs "64,64,8,4,4,1;128,64,8,8,4,1;128,64,8,8,8,1;128,32,8,8,4,1;128,64,16,8,4,1" \
  --json logs/research_xattn_triton/bench_results.json

# 3) Force fallback parity (optional):
NCM_XATTN_TRITON=0 python logs/research_xattn_triton/parity_xattn.py --skip-layout-test
```

## Expected parity / tolerances

`parity_xattn.py` prints for each metric `max_abs`, `rmse`, `rel_l2`, `ref_rms` and
PASS/FAIL at `rel_l2 <= --tol` (default `0.03`, easily met if the kernel is correct:
bf16 output/dQ rounding is typically ~3e-3 relative or better; dK/dV are reductions
over 6826 rows so allow a few e-3 relative). `max_abs` for dK/dV scales with the
sum over Q; use `rel_l2`/rmse as the primary check, not max_abs. The script also
asserts `triton_state()["broken"] == False` so a silent fallback cannot pass as
kernel parity.

## Integration into `train/ncm_universal/fastpath.py` (proposed, NOT applied)

Copy this scratch file to the package (or add scratch to `sys.path`), then in
`_layer_fast` replace only the xattn SDPA call/reshape (lines ~150-172):

```python
from .xattn_triton import xattn_triton   # after copying to train/ncm_universal/

ca = xa.ca
W, b = ca.in_proj_weight, ca.in_proj_bias
nq = _ln(xa.norm, xall, bf16) if xa_bf16_ln else xa.norm(xall)
q2 = F.linear(nq, W[:d], (b[:d] if b is not None else None))
q2 = q2.view(B, L, nh, hd).transpose(1, 2)   # do NOT call .contiguous()
kk2, vv2 = xkv_i
if xattn_impl == "triton":
    y_bshd = xattn_triton(q2, kk2, vv2, out_layout="bshd")  # [B,L,nh,hd] contig
    xall = xall + F.linear(y_bshd.reshape(B, L, d),
                           ca.out_proj.weight, ca.out_proj.bias)
else:
    # existing manual / eff / sdpa branches unchanged
    ...
```

and add `"triton"` to `--xattn-impl` choices in `train/ncm_universal/train.py`
(argparse line 143). `F.linear(y_bshd.reshape(B,L,d), ...)` is a view, and the
backward returns dQ in BSHD storage so the gradient arriving at `q2`'s
view/transpose is contiguous too. `kk2/vv2` non-contiguous chunk strides are
supported directly; no `_xattn_kv` change is needed.

If using a shared source instead of copying, keep the same shape contract:
`q:[B,H,Q,96]`, `k/v:[B,H,16,96]`, bf16, CUDA, `out_layout="bshd"`.

## Local validation done (no GPU)

- Installed `triton-windows==3.6.0.post26` into a temporary scratch folder only
  (removed afterwards) and ran the kernels under `TRITON_INTERPRET=1` on CPU with
  a **float16-substituted copy** (Triton 3.6's interpreter mis-handles bf16
  `tl.dot`, so fp16 was used only to validate indexing/math):
  - B=1,H=2,Q in {1,32,70} (tail masking), `block_q=32`, `split_q=2`, both
    `out_layout=bshd` and `bhsd`, production non-contiguous q/k/v strides;
  - compared y/dQ/dK/dV to fp32 manual autograd: `rel_l2` ~2.5e-4–3.1e-4;
  - full fastpath-style chain `q_lin -> view/transpose -> xattn bshd -> reshape
    (zero-copy) -> F.linear -> backward`: `rel_l2` ~3e-4–4.6e-4, `q_lin.grad`
    contiguous;
  - fallback path and fallback grads matched PyTorch SDPA exactly on CPU fp16.
- Offline-compiled all three kernels for `GPUTarget("cuda", 89, 32)` (Ada sm_89)
  with Triton 3.6.0 (`triton.compile(ASTSource(...), target=GPUTarget('cuda',89,32))`)
  using bf16/fp32 signatures. All compiled to cubin. ptxas register report:
  - fwd `BLOCK_Q=64, warps=4`: 96 regs, 0 spill; shared 14336 B
  - fwd `BLOCK_Q=128, warps=8`: 110 regs, 0 spill; shared 26624 B
  - bwd `BLOCK_Q=64, SPLIT_Q=8, warps=4`: 255 regs, 92 B spills; shared 41984 B
  - bwd `BLOCK_Q=64, SPLIT_Q=8, warps=8`: 219 regs, 0 spill; shared 41984 B
  - bwd `BLOCK_Q=32, SPLIT_Q=8, warps=4`: 230 regs, 0 spill; shared 25600 B
  - bwd `BLOCK_Q=128, SPLIT_Q=16, warps=8`: 255 regs, 44 B spills; shared 74752 B
  This is why the benchmark sweep includes bwd `block_q=64 warps=8` and
  `block_q=32 warps=4` alternatives to the default `64 warps=4` (which fits
  2 blocks/SM on Ada at 255 regs/128 threads but spills 92 B; the sweep decides).
- Python syntax checked (`py_compile`); no repo files changed.

## Performance expectation / step impact

Per call (B=2,H=16,Q=6826,KV=16,D=96):
- FLOPs: QK + PV ~1.34 GFLOP fwd; backward adds 4 dots ~2.68 GFLOP; compute floor
  ~36 us at the card's sustained bf16 GEMM rate. Memory traffic is ~210 MB
  (q read 42MB + out write 42MB; backward q read 42 + dO read 42 + dQ write 42,
  plus ~3MB partial write/read and tiny k/v/dK/dV), i.e. ~0.23–0.35 ms at
  600–900 GB/s. Expected custom fwd+bwd ~0.35–0.6 ms/call, vs flash's reported
  ~1.205 ms/call. That is ~20–32 ms/step at 54 calls/step vs ~65 ms/step, i.e.
  roughly **33–45 ms/step saved** (the 40ms-class estimate); verify with
  `bench_xattn.py`. Note legacy 60% target needs ~107 ms/step vs 1.9936s, so
  xattn alone may not be sufficient; this is one of multiple levers.

## Risks / things to test on GPU

1. **torch.compile integration**: `loss_fn_fast` is compiled with `mode="default",
   dynamic=False`. `xattn_triton` has a `torch.compiler.is_compiling()` branch that
   calls the custom autograd Function directly with no try/except, and the kernels
   are plain `@triton.jit` launches (Dynamo 2.12+ has `TritonKernelVariable` HOP
   support). Still, test compile/warmup on GPU first with a tiny synthetic smoke
   (`--xattn-impl triton --compile default --steps 2`) and check logs say
   `compile:default`, not an eager fallback. If Dynamo graph-breaks inside the
   custom Function, fallback options: keep `NCM_XATTN_TRITON=1` and wrap the
   kernel launch in `torch.library.triton_op`/`torch.library.custom_op` or run
   A/B with `--compile off` only for diagnosis. Do not run full training blind.
2. **Precision semantics**: forward rounds P to bf16 before the PV dot and
   backward rounds P/dS to bf16 for MMA, matching standard flash/bf16 attention
   semantics; fp32 accumulation is used for QK, PV, dP, dQ, partial dK/dV, and
   reductions. Flash uses exp2/log2e; this kernel uses `tl.exp`, so tiny ULP/order
   differences are expected; parity uses rel_l2 tolerances, not bit equality.
   dK/dV reduction order differs from flash's kernel too.
3. **Default config / spills**: default bwd `BLOCK_Q=64 warps=4 split=8` compiles
   with 92 B spills on sm_89; run `--sweep` and prefer `warps=8` or `BLOCK_Q=32`
   if it wins. `block_q_fwd=128` requires `num_warps_fwd=8` (warps=4 uses 254
   regs); wrapper doesn't enforce this, so keep the default or sweep carefully.
4. **Memory/aliasing assumptions**: kernel only supports KV=16, hd=96, bf16, CUDA;
   `_validate` rejects other shapes/dtypes. Q/k/v strides are arbitrary
   non-negative BHSD strides; do not pass negative-stride views. Q tail rows are
   masked; KV is exactly 16 with no padding mask.
5. **Fallback in compiled mode**: fallback works in eager; under `torch.compile`
   if Triton kernel compilation fails, warmup raises instead of transparently
   switching (because tracing the try/except fallback is fragile). Force
   `NCM_XATTN_TRITON=0` to compile the torch SDPA fallback if needed.
6. **Benchmark interpretation**: `bench_xattn.py` times warm-cache tensors with
   CUDA events and includes Python/allocator/autograd overhead only insofar as the
   GPU waits on the host; in the full trainer other layers evict L2 and the real
   step includes accumulation/optimizer. Measure full step time in `train ... bench`
   before/after integration, not just the microbenchmark.
