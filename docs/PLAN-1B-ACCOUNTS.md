# Calculo de contas free (Quadrillion US$4/semana/conta) para o 1B — CORRIGIDO 18/12

> **Correcao importante (subagente, docs/MFU-65-PLAN.md):** FLOPs de treino reais sao
> **27.78 TFLOPs/amostra (533M)** e **52.57 TFLOPs/amostra (1B)** (nao 31/57.9; ratio 1.89x).
> Logo o medido 0.55 step/s bs8 (533M) = 122.2 TF/s = **39.2% MFU** (nao 44%).
> Formula: `mfu = flops_per_sample * samp/s / 312e12` (pico A100 bf16 dense = 312 TF).
> O trainer agora loga `mfu %`, `flops_per_sample` e `vram alloc/reserved` direto.

## Arquitetura
- 533M (medido): TX 401.2M + TextCond 131.9M = 533.1M (d1280 nl20 nh16 tc_nl20)
- 1B (alvo): TX 802.5M + TextCond 227.5M = **1030.0M** (d1536 nl28 nh16 hd96 tc_nl24)

## Contas por epoca — 1B (52.57 TFLOPs/amostra), 1.5M imagens, A100 80GB
- 1 conta free = US$4 / US$2.84/h = 1.408 h brutas; startup <1 min + upload final no CPU
  free -> overhead ~3 min -> **1.36 h uteis de treino/conta/semana**.
- 1B em 1.5M: 0.1 ep = 150.000 imgs; 0.25 ep = 375k; 0.5 ep = 750k; 1.0 ep = 1.5M.

| MFU | 1B samp/s | 533M equiv step/s bs8 | 0.10 ep | contas | 0.25 ep | contas | 0.50 ep | contas | 1.00 ep | contas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **39.2% (medido 533M eager)** | 2.33 | 0.55 | 17.9 h | ~13 | 44.8 h | ~33 | 89.5 h | ~66 | 179.1 h | ~132 |
| 50% | 2.97 | 0.70 | 14.0 h | ~10 | 35.1 h | ~26 | 70.2 h | ~52 | 140.4 h | ~103 |
| 55% | 3.26 | 0.78 | 12.8 h | ~9 | 31.9 h | ~23 | 63.8 h | ~47 | 127.6 h | ~94 |
| 60% | 3.56 | 0.84 | 11.7 h | ~9 | 29.3 h | ~22 | 58.5 h | ~43 | 117.0 h | ~86 |
| **65% (meta)** | **3.86** | **0.91** | **10.8 h** | **~8** | 27.0 h | ~20 | 54.0 h | ~40 | 108.0 h | ~80 |
| 70% | 4.15 | 0.99 | 10.0 h | ~7 | 25.1 h | ~18 | 50.1 h | ~37 | 100.3 h | ~74 |
| 60% (bs4 est.) | — | — | — | — | — | — | — | — | — | — |

**Resposta: a 65% MFU, 0,1 epoca = 10,8 h = ~8 contas; 0,5 epoca ~40 contas; 1 epoca ~80.**
(Se o A/B mostrar 60%: ~9 contas/0,1 ep; 55%: ~9; 50%: ~10. Hoje 39.2%: ~13 contas/0,1 ep.)

## 65% MFU e' possivel? (verdict do subagente)
- **No limite do que a A100 faz nesse workload.** Teto calculado: GEMM 80% + atencao 55% +
  10% overhead = **64.1%**; GEMM 85% + atencao 60% + 10% = 68.7%. 65% exige quase tudo no
  maximo. Resultado central realista apos os P1: **52-62% MFU (1.33-1.6x wall)**;
  65% e' meta esticada. Referencias: Llama 3 405B 38-43% MFU em H100; PaLM 46% (TPU v4).
- FLOPs shares 533M: GEMM 72.4% / atencao 27.5% (1B: 75% / 24%). Pass 64 = ~80% dos FLOPs.
- Hoje 39.2% (eager) -> 65% = **1.66x** (533M bs8: 1.81 -> 1.10 s/step).

## Plano priorizado (docs/MFU-65-PLAN.md; nada foi rodado em GPU ainda)
- **P0 (10 min GPU):** `exp/bench_mfu_a100.py` -> sonda backend SDPA real por shape/hd=80/96
  (flash/mem_eff/math/cudnn), paridade CE E6 vs fast/fast2, 100 steps A/B com MFU/VRAM.
- **P1a:** `torch.compile` no fastpath exato (`opt/ncm_fastpath.loss_fn_fast`, com warmup
  protegido/fallback): maior lever, **1.15-1.4x** esperado.
- **P1b:** q/k/v contiguos + backend SDPA vencedor (flash/cuDNN; 0-15% se flash ja usado;
  muito mais se hoje cair em math!). hd=80/96 nao e potencia de 2.
- **P1c:** residual/kv em bf16 no encode (hoje stream e' fp32 em AMP; -6.8 GB bs8 533M;
  0-6% speed; A/B com compile e paridade CE).
- **P1d:** `fast2` prefixo-1x (`opt/ncm_fastpath2.loss_fn_fast2`): -5% FLOPs/-6% memoria.
- **P2 so se 1B bs4 OOM:** scale-wise backward (pico ~75%, sem FLOPs extra); evitar
  gradient checkpointing completo (+25-33% recompute). 1B bs4 estimado ~61 GB + transitorios
  (cabe se SDPA usar flash/cuDNN; OOM indica math fallback no hd=96).
- **Implementado no repo (18/12):** trainer com `--fastpath 1 --fast2 1 --sdpa flash|cudnn|...`,
  compile seguro com fallback, env CUDA alloc + `TORCHINDUCTOR_CACHE_DIR` no workspace,
  log de `mfu %` e `vram alloc`; `exp/bench_mfu_a100.py` para o A/B de 100 steps;
  `quad_train.py run ... --compile default --fastpath 1 --sdpa flash`.
- **Validacao antes de run longo:** CE fixa delta <=1e-4 e sem divergencia em 100 steps;
  so depois commitar a conta inteira (~1h) com o melhor config.

## Dataset / tipo de imagem e prompts
- Dataset alvo: **general ~1.5M, todo tipo de imagem** (sem filtro de cena), **prompt grande
  + pequeno** (`--short-frac 0.5`: caption completa + 4 primeiras palavras), `--text-drop 0.1`
  (CFG). Preset `1b_general`.
- ATENCAO (18/12): HF `jyrrj/ncm-codes-all-text` ainda tem 193 parts = 584.766 linhas.
  Quando o upload de 1.5M aparecer: `setup <conta> --which general --refresh --wait`
  (CPU free; streaming, cache ~57 GB, apaga blobs HF) antes de ligar GPU.

## Startup < 1 min (ja implementado)
- cache mmap (0s) + `--prefetch 1`; r005/ckpt locais prefetchados no CPU free
  (`--resume-local`/`--warm-local`); ckpt final salvo local e upload no CPU free depois
  de parar GPU (`upload_final_cpu`); overhead reservado 2.0 min (533M) / 2.5 min (1B).
- Sequencia na GPU ~35-55 s ate o 1o step (log `startup_total`).
- Bootstrap/cache no CPU (1x/conta, free) ~12 min (0.6M) / ~25-30 min (1.5M) — limite de
  download (57 GB) + escrita JFS, nao gasta credito e persiste pos-reset.
