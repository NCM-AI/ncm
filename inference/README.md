# inference/ — optimized inference (canonical)

This folder contains the **optimized** inference paths. Old experiments, profilers,
quantization scripts and the previous `opt/` / `opt_fast/` prototypes were moved to
[`legacy/`](legacy/) so the production entrypoints stay obvious.

## Canonical files (what is actually needed)

### 400M / 533M / 1B text-conditioned NCM (cross-attention, 7 scales)

| file | role |
|---|---|
| `infer533.py` | **Main optimized sampler.** `Sampler533` / `Graph533` (static-KV CUDA graphs), batched CFG (`gen_cfg`), per-scale temperature/top-k, SDPA backend selection, multi-prompt chunking, fast decoder `Dec533` (fp16/bf16 + channels_last + sub-pixel fusion + optional Inductor/graph). |
| `fast_xattn.py` | Core fast path imported by `infer533.py`: fused `tok+lev+pos` tables, CLIP K/V projected once and reused across all 7 passes, query-only final LN+head, SDPA cross-attention, `GraphXAttn` / `FullGraphXAttn`. Contains the fp32/bf16 parity checks. |
| `infer_opt.py` | Minimal model definitions (`TX`, `VQ`, `K_HIRES`, ...) imported by `fast_xattn.py`; self-contained (torch only). |
| `fast5.py` | `fuse_decoder` sub-pixel fusion helper used by `infer533.py`'s `Dec533`; its extra CLI benchmark modes import legacy `fast4`/`scale_par` from `legacy/`, but the `fuse_decoder` path only needs `infer_opt`. |

Example (see `python inference/infer533.py --help` for the checked-in CLI):
```bash
python inference/infer533.py verify
python inference/infer533.py gen \
  --ckpt ckpt/xattn_1b_general.pt \
  --tokens clip_tokens.npy \
  --temp 0.7 --cfg 2.0 --out codes.npy \
  --dec-ckpt ckpt/hiresvq_512_perc.pt --cb-ckpt ckpt/hiresvq_512.pt --png out.png
```
Measured on 1B step 70000 / T4 15.6 GB (fp16, mem-efficient SDPA, temp 0.7, CFG 2,
using the `Sampler533`/`Graph533` fast path and `Dec533`):
7 scales end-to-end **~2.18 s** (baseline fp32 math ~12.3 s); 6 scales (stop at 32)
**~0.49 s**; 5 scales **~0.20 s**; 4 scales **~0.12 s**. Stopping at scale 32/16/8 is
achieved by running the sampler with fewer levels (the checked-in CLI generates all 7 by
default); 6 scales is a draft mode (PSNR ~30 dB vs 7 scales), 7 scales is the quality
reference. For the newer 1B changes (`n_levels`, `tc_nl` inference from the ckpt, CFG in
the graph) see the task scripts in the research dossier / adapt the tiny patches noted in
the local benchmark harness.

### Small 512 model (`small512.pt`, CPU)

| file | role |
|---|---|
| `infer_small.py` | Thin CLI/API wrapper (`generate_image`): `python inference/infer_small.py --prompt "..." --out out.png`. |
| `kg_cpu_run.py` | Self-contained CPU implementation (`FastGen`, `FastDec`, CLIP/decoder loading) used by `infer_small.py`. |

## `legacy/` (kept for history / benchmarks, not the main path)

- Old samplers/baselines: `exp4/5/6/7_sample.py`, `exp20_sample_cfg.py`, `sample_cfg2.py`,
  `eval_scales.py`, `loader.py`, `sampling.py`, `patches.py`.
- Older optimization prototypes: `fast6.py`, `fast_gn.py`, `prof_*.py`,
  `wquant.py`, `kg_tables.py`, `t4_5x_report.py`, `smoke533_cpu.py`, `opt_fast/`.
- `ncm_fastpath*.py`: earlier training fast-path prototypes (superseded by
  `train/ncm_universal/fastpath.py`).

Those files keep their original documentation/imports from the old `_opt/` / `exp/`
layout; they are not required to run `infer533.py` or `infer_small.py`.
