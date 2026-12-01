# NCM — Non-autoregressive Coarse-to-fine Modeling

**NCM** (*Non-autoregressive Coarse-to-fine Modeling*) generates high-resolution content in a fixed, small number of *parallel* steps instead of
one autoregressive step per token.** A coarse representation is produced first, then each finer
scale is predicted **all at once** (one forward pass per scale), conditioned on the coarser
scales. For a 7-level multiscale image code this is **7 forward passes total** instead of
thousands of sequential steps.

> This repository is research code. It is honest about what is proven and what is not
> (see **[What works / what doesn't](#what-works--what-doesnt)**).

---

## Idea

Autoregressive (AR) generation is **sequential**: producing `L` tokens needs `L` forward passes,
each waiting for the previous one. At high resolution `L` explodes (e.g. 512 px ≈ 5,461 code
tokens), so AR is **launch-bound / memory-bound** and slow.

NCM keeps a **multiscale VQ tokenizer** (levels `1×1, 2×2, …, 64×64`) but trains a **prefix-LM**
so that, at inference time, **a whole scale is generated in one pass**:

```
level 0 (1×1)                     ──► predict (1 pass)
level 1 (2×2)   = up(level 0) + query ──► predict ALL 4 codes (1 pass)
level 2 (4×4)   = up(level 1) + query ──► predict ALL 16 codes (1 pass)
...
level 6 (64×64) = up(level 5) + query ──► predict ALL 4096 codes (1 pass)
                                        = 7 passes total
```

The attention mask is a **prefix-LM**: the prefix (coarser levels) is causal, and the queries
(current level, upsampled from the previous one) attend to the **entire** prefix and to **all**
queries. This is what makes per-scale generation parallel.

```
       ┌─────────────── causal prefix ───────────────┐ ┌──── queries (parallel) ────┐
tokens: [CLS] [lvl0] [lvl1 ...] ... [lvl k-1]            [up(lvl k-1) … up(lvl k-1)]
attn:    ↺ each prefix token sees ≤ itself   |          every query sees the whole prefix + all queries
```

## Architecture

```
image ─► VQ encoder (frozen-trained) ─► multiscale code grid (1²,2²,…,64²)
                                              │
                          ┌───────────────────┴───────────────────┐
                          │      Parallel prefix-LM (NCM)          │  7 forwards
                          │   coarse ──► fine, one scale per pass   │  (parallel)
                          └───────────────────┬───────────────────┘
                                              │
                           VQ decoder (strong) ─► image
```

Two interchangeable VQ decoders are provided:
* a **light decoder** (fast, softer), and
* a **strong decoder** (residual, `ch=160`, L1 + high-frequency loss) that reconstructs
  real images **almost perfectly** (see results) — *this is the decoder that removes the
  "blurry veil" of plain VQ autoencoders.*

## What works / what doesn't

We separate **speed**, **reconstruction**, and **generation quality** — they are different things.

| Component | Status | Notes |
|---|---|---|
| **Parallel inference** (prefix-LM, 7 passes) | ✅ **works & is fast** | Reference small model: **~1 s / image on CPU**; scales with resolution. |
| **Strong VQ decoder** | ✅ **works** | Reconstruction of real images is near-identical (`L1 ≈ 0.05`; see `assets/`). |
| **Implementation speedups** | ✅ measured | Up to ~4.5× end-to-end (CUDA graphs + bf16) over a naive baseline on the same hardware — **implementation**, not the architecture. |
| **Open-ended *generation* of general 512 px images** | ⚠️ **not yet** | With ~100k images and a small model, general generation stays **abstract**. This is a **data + model-size** limitation, not the parallel mechanism. |
| **Conditioned upscaling / super-resolution** | 🟢 promising | Conditioning on a *real* coarse image gives good detail — see the roadmap. |

> **Honest note on the numbers.** Claims like "217×", "4.49×", "3.37×" that appear in older
> internal reports compare **different conditions** (parallel level generation vs. full AR) or
> are **implementation** gains (kernel fusion / bf16 / CUDA graphs), **not** an inherent property
> of the architecture. Per token, training cost is ~1×. See `docs/RESULTS.md`.

## Repository layout

```
.
├── README.md
├── LICENSE                      MIT
├── docs/
│   ├── ARCHITECTURE.md          deep dive on the prefix-LM + multiscale tokenizer
│   ├── RESULTS.md               measured numbers, honest caveats, protocol
│   └── DATASETS.md              permissive datasets used / planned
├── _opt/
│   ├── infer_opt.py             model defs + config + weight loader
│   ├── scale_par.py             ParGen: train + parallel generate
│   └── scale_par_fast.py        ParGen with SDPA / fused kernels
├── train/
│   └── image_hires_fast.py      VQ + transformer reference trainer
├── cloud/
│   └── ...                      scripts used to run on free/ephemeral GPU sandboxes
└── assets/                      sample outputs (reconstruction, parallel gen)
```

## Quickstart

```bash
pip install torch torchvision numpy pillow huggingface_hub

# Parallel generation (7 forwards) with the reference small model:
python _opt/scale_par.py gen --sz 1024 --n 4

# Benchmark parallel inference:
python _opt/scale_par_fast.py bench --sz 1024 --amp bf16          # GPU
TORCHDYNAMO_DISABLE=1 python _opt/scale_par_fast.py bench --sz 256 --amp none   # CPU
```

`gen` writes sample grids locally. Weights are pulled from the Hugging Face repo configured in
`_opt/infer_opt.py` (`NCM_REPO` env var overrides it).

## Roadmap

1. **Scale the parallel model** (larger width/depth) and train it with the parallel objective.
2. **Data scale**: 100k → 1M+ permissive images; codes stored as `uint8` (~5.5 KB/image).
3. **Conditioned super-resolution** built on the same coarse→fine backbone.
4. Target models: 1B (single 96 GB GPU class) and 4B (multi-GPU / grant compute).

## Compute story

Everything here was developed on **free / ephemeral compute** (single A10G nodes, a 96 GB
workstation GPU sandbox, community TPU/GPU trials). The point of NCM is to make **inference**
much cheaper per image/video at high resolution; training cost per token is unchanged.

## License

MIT — see `LICENSE`.

## Contact

Miguel Solano — miguelsolano80297@gmail.com