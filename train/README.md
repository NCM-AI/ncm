# Training

There is **one canonical optimized trainer** and one clearly separated legacy archive:

- **`train/ncm_universal/` — OPTIMIZED / production (use this).**
  Self-contained universal trainer for the parallel prefix-LM (1B `d1536 nl27 nh16 tc_nl27`
  and 533M `d1280 nl20 nh16 tc_nl20`), with automatic GPU presets, exact packed fast path,
  fused Triton clip+AdamW, split/cat autograd, optional `torch.compile`
  (`default` / `max-autotune-no-cudagraphs` / `triton-gemm`), real MFU logging,
  streaming cache loader, HF DiLoCo multi-account sync, benchmark/probe modes and CPU
  parity tests. Measured: **70.37% legacy MFU (66.86% fast3)** on RTX 6000 Ada 300W with
  `--compile triton-gemm`; **60.61% / 57.59%** on A100 80GB SXM4 400W with bs5 +
  `max-autotune-no-cudagraphs`.
  See [`ncm_universal/README.md`](ncm_universal/README.md) and
  [`ncm_universal/RESULTS.md`](ncm_universal/RESULTS.md).

  ```bash
  # benchmark
  python -m train.ncm_universal.train bench --model 1b --synthetic 1 \
    --steps 50 --compile triton-gemm --bs 2 --accum 2 --grad-ckpt 0

  # train (resume from a checkpoint)
  python -m train.ncm_universal.train train --model 1b \
    --data-dir cache --cache-tag general --short-frac 0.5 --text-drop 0.1 \
    --steps 384691 --resume-local ckpt.pt --save-dir ckpt --out xattn_1b_general.pt

  # CPU parity test
  python train/ncm_universal/tests/test_cpu_parity.py
  ```

- **`train/legacy/` — OLD archive (experiments / research history, not the optimized path).**
  This contains the former `exp22_*`, DiLoCo, DLM, decoder, `opt_core/`, cloud helpers and
  all earlier experiment scripts that previously lived in the top-level `training/` folder.
  Scripts keep their original imports from the old `exp/` / `_opt/` layout; see
  [`legacy/README.md`](legacy/README.md). The old `training/` directory was removed to
  avoid having both `train/` and `training/`.
