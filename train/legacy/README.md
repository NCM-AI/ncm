# train/legacy/ — OLD training/experiment archive (NOT the optimized path)

> The canonical optimized trainer is **`train/ncm_universal/`**. This folder is the former
> top-level `training/` archive, kept for reproducibility and history only. Paths in the
> notes below still refer to the old `exp/` / `_opt/` layout.

Training and research-experiment scripts (reorganized from the original `exp/`,
`train/`, `_opt/` optimizer code and cloud helpers):

- `exp22_train_xattn_aligned.py`, `exp22_train_xattn_aligned_400m.py`,
  `exp22_train_xattn_aligned_fast.py` — 512px aligned cross-attention trainers.
- `exp22_diloco.py`, `exp25_diloco_fast.py`, `exp26_diloco_fast2.py` — DiLoCo runs.
- `train_dlm_v3.py`, `diloco.py`, `image_hires_fast.py`, `train_mi300x.py` — trainers.
- `exp1..exp24` — codec/decoder/text/class/xattn experiments and evaluations.
- `opt_core/` — optimizer utilities and fast-parallel training benchmarks.
- `cloud/` — small launch helpers for the AMD/Molab runs.

Scripts were originally written with the old `exp/`, `_opt/` layout; adjust imports or
`PYTHONPATH` if you run them directly from this archive layout. See `docs/CODE-INDEX.md`
and the individual experiment reports in `docs/` for what each script does and how it was run.
