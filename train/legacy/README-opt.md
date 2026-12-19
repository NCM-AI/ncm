# `_opt/` — optimisation deliverables (new, additive)

Two independent optimisation efforts live here. Neither modifies anything under
`train/`, `models/` or `cloud/`, and neither uploads anything.

## Training (this session)
* `train_opt.py` — optimised training loops (VQ-VAE, transformer-over-codes, MDLM) with
  vectorised/pre-built data, bf16 autocast, `torch.compile`, fused AdamW, `channels_last`,
  pre-computed causal mask (or SDPA `is_causal`), pre-computed codes, fast EMA, grad accum.
* `bench_train.py` — A/B benchmark (before vs after, + per-switch ablation, + data
  microbench) that runs on the pod and writes `BENCH.md` + `bench_report.json`.
* `opt_utils.py`, `data_opt.py` — shared utilities and vectorised data sources.
* **Report: [`RELATORIO-TRAIN-OPT.md`](RELATORIO-TRAIN-OPT.md)** (what changed, expected
  gains, how to run on the pod, what to measure).

Run (pod, GPU):
```bash
python _opt/bench_train.py --device cuda --profile gpu --iters 30 --tag mi300x
python _opt/train_opt.py  --component all --steps 200 --device cuda --amp fp16
```

## Inference (concurrent sibling effort)
* `infer_opt.py`, `bench_pod.py`, generated artifacts (`bench_256.log`, `gen_256.png`).
* Report: [`RELATORIO-INFER-OPT.md`](RELATORIO-INFER-OPT.md).

## Inference ≥3× (parallel-per-scale, this session)
* `scale_par_fast.py` — `FastParGen`: `ParGen` com SDPA (sem mascara densa) + autocast +
  CUDA graphs por escala (shapes estaticas). Mesma matematica: codigos greedy identicos.
* `bench_infer.py` — benchmark reproduzivel (baseline AR, `scale_par`, `scale_par_fast`,
  VQ decode fp32 vs fast) no mesmo device/pesos, com prova de qualidade (code match, PSNR).
* `../docs/RELATORIO-INFERENCIA-3X.md` — resultado e prova de qualidade.

Run (pod, GPU, pesos em `/data/w1024`):
```bash
python _opt/bench_infer.py --sz 1024 --batch 1 --runs 5 --compile --amp bf16 --profile
```

## Inference ≥3×, v3 — o gargalo é o DECODER VQ — `OPT-INFER-3X-v3`
* `fast5.py` — **novo**: `FastVQ` (decoder VQ: fusão `Upsample+Conv`→`Conv4x+PixelShuffle`,
  fp16/bf16 + `channels_last`, Inductor fundindo GroupNorm/GELU/clamp, **1 CUDA graph** por
  `(B,g)`, batch) + `FullGraphGen` (as 7 escalas num único CUDA graph) + `verify` +
  `bench_decoder`/`bench_gen`. **Não** depende de `prof_deep` (o `fast3` depende, e por isso
  o `vq_fused` nunca rodou no pod).
* `prof_infer5.py` — perfil CPU/GPU: por escala da geração, por módulo do decoder, por
  operação, roofline local.
* `gpu_fast5_probe.py` + `send_gpu.py` — driver do pod molab: upload base64 → `/marimo/_opt`,
  execução em background (a célula morre em ~100 s) e `--poll`; `--wait GB` espera VRAM.
* `run_gpu_fast5.sh` — tudo num comando numa GPU comum.
* `_fetch_logs.py`, `_parse_log.py`, `_sum_dec.py` — utilitários para puxar/ler os logs do pod.
* **Report:** [`../docs/OPT-INFER-3X-v3.md`](../docs/OPT-INFER-3X-v3.md).

Run:
```bash
bash _opt/run_gpu_fast5.sh                       # GPU comum
python _opt/send_gpu.py --url URL --token TOK --stage dec1 --wait 14   # pod molab
python _opt/fast5.py dec --sz 1024 --batch 1 --rounds 6 --amp          # CPU/GPU local
```

## Training ≥3× do NCM **paralelo** (prefix-LM) — `OPT-TRAIN-3X-v2`
* `par_train_fast.py` — **novo**: mesmo objetivo do `scale_par.py::par_ce_loss` (CE média em
  todas as escalas) executado sem máscara materializada (prefixo causal + queries sem máscara
  via SDPA), `head` só nas queries, embedding incremental, AdamW fused, bf16/fp16+scaler,
  acumulo, clip opcional e `torch.compile`. Salva `hirespar_<SZ>.pt` no MESMO formato.
* `bench_par_train.py` — A/B em subprocessos: equivalência numérica, trajetória de loss,
  escada de ablação por lever, varredura de batch, lever do latent (D16 × D8).
  Escreve `bench_par_train.json` + `bench_par_train.md`.
* `run_gpu_par_train.sh` — `equiv` / `bench` / `train` na GPU.
* **Report:** [`../docs/OPT-TRAIN-3X-v2.md`](../docs/OPT-TRAIN-3X-v2.md).

Run (CPU, o que dá para validar aqui):
```bash
python _opt/par_train_fast.py equiv --sz 256 --bs 8
python _opt/bench_par_train.py --sz 256 --bs 4 --hbs 8 --steps 5 --threads 2
```
Run (GPU): `bash _opt/run_gpu_par_train.sh bench` e depois `... train`.

