# inference/

Inference and sampling paths (reorganized from the original `exp/` sample scripts and `opt/`):

- `sample_cfg2.py`, `exp20_sample_cfg.py`, `exp6_sample.py`, `exp4/5/7_sample.py` — NCM
  sampler references (7 scales, prefix-LM, CFG).
- `infer_small.py` — 28M `small512` inference; `infer533.py` — 400M/533M fast path.
- `fast5.py`, `fast6.py`, `fast_xattn.py`, `ncm_fastpath.py`, `ncm_fastpath2.py` —
  optimized prefix-LM paths.
- `kg_cpu_run.py` — self-contained CPU reference/eval harness (from `opt/kg_cpu/run.py`).
- `opt_fast/` — CUDA-graph/bf16 fast inference (`infer_opt.py`, `fast3.py`, `fast4.py`).
- `loader.py`, `sampling.py`, `wquant.py`, `prof_infer5.py`, `t4_5x_report.py` — helpers.

Note: scripts retain their original imports (e.g. `from _opt...`) from the old layout;
set `PYTHONPATH` or adapt imports when running from this archive layout.

For the Qualcomm Snapdragon NPU port see `npu/` and `docs/NPU-PORT.md`.
