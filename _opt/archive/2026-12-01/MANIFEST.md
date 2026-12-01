# Snapshot de otimizacoes — 2026-12-01

Arquivos preservados (inferencia >=3x no GPU; treino paralelo; probes):

- `fast4.py`
- `par_train_fast.py`
- `bench_fast4.py`
- `bench_par_train.py`
- `opt_utils.py`
- `infer_opt.py`
- `scale_par.py`
- `scale_par_fast.py`
- `run_gpu_3x.sh`
- `run_gpu_par_train.sh`
- `_probe_attn.py`
- `_probe_prof.py`
- `_bench_latent.py`
- `docs/OPT-INFER-3X-v2.md`
- `docs/OPT-TRAIN-3X-v2.md`

Resultados:
- Inferencia GPU (RTX 6000): 4.33x (B=1) e 6.68x (B=8) na geracao; code match=1.000000.
- Treino: 1.31x CPU (median), 7.85x com latent D16, ~3-4x projetado no GPU.

Regerar benchmark: `bash _opt/run_gpu_3x.sh` / `bash _opt/run_gpu_par_train.sh bench`.