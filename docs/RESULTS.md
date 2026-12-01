# Results — measured, with caveats

We report **three separate things**: (1) parallel inference *speed*, (2) VQ **reconstruction**
quality, (3) open-ended **generation** quality. They are often conflated; here they are not.

## 1. Parallel inference (the NCM mechanism)

* **Mechanism:** a whole scale is generated per forward pass → **7 passes** for a 7-level code
  (1²,2²,…,64²), independent of `LSUM`.
* **Reference small model** (≈11M params, D16 latent): **~1 s / image on CPU**, single pass per
  scale. On GPU it is launch-bound and benefits from kernel fusion / CUDA graphs.
* **Implementation speedups** (same hardware, vs. a naive baseline that materializes a dense
  additive mask and uses `multi_head_attention_forward`): up to **~4.5× end-to-end** with
  SDPA + bf16 + `torch.compile(mode="reduce-overhead")`. This is **implementation**, not the
  architecture.
* ⚠️ The "217× at 1024px" figure from earlier internal notes compares **parallel level
  generation** against **full sequential AR** — different conditions; it is **not** an
  end-to-end, full-image generation claim.

## 2. VQ reconstruction (strong decoder)

Real image → VQ encode → **strong decoder** → reconstruction: near-identical.
Measured `L1 ≈ 0.05` after 20k decoder-only steps (encoder + codebook frozen).
See `assets/decoder_real_vs_recon.png` (top = real, bottom = reconstructed).

This confirms the tokenizer/decoder can represent images well — the reconstruction "veil" is a
**decoder** problem and is solved by a strong residual decoder + high-frequency loss.

## 3. Open-ended generation quality — honest

* General 512 px generation with a **small model and ~100k images** produces **abstract**
  outputs (color/structures, not objects). More steps help slowly; the dominant limiter is
  **data diversity/volume + model size**, not the parallel mechanism.
* Narrow domains (single class, few thousand images) become recognizable much faster — an
  architecture sanity check, not a general solution.
* **Conclusion:** NCM solves **speed**; **quality** needs **more data and a bigger model**
  (and, for super-resolution, conditioning on real coarse images).

## Protocol

* Benchmarks: `_opt/scale_par.py` (ParGen) and `_opt/scale_par_fast.py` (SDPA/compile).
* Timing via CUDA events on GPU; `perf_counter` on CPU. Greedy decoding for numeric parity.
* Reproduce: see `README.md` quickstart and `_opt/` scripts.