# Calculo de contas free (Quadrillion US$4/semana/conta) para treinar o 1B

## Arquitetura
- 533M (medido): TX 401.2M + TextCond 131.9M = 533.1M (d1280 nl20 nh16 tc_nl20)
- 1B (escolhido): TX 802.5M + TextCond 227.5M = **1030.0M** (d1536 nl28 nh16 hd96 tc_nl24)

## FLOPs por amostra (analitico aproximado, mesma receita NCM 7 escalas)
- Tokens processados por amostra (soma das 7 escalas, por camada): T = 7.285
- 533M: fwd ~10.3 TFLOPs, fwd+bwd (3x) ~**31.0 TFLOPs/amostra**
- 1B:   fwd ~19.3 TFLOPs, fwd+bwd (3x) ~**57.9 TFLOPs/amostra** -> **1.87x** o 533M
  (TX+TextCond 1.93x em linear; atencao quadratica cresce +20% por d)

## Throughput na A100 80GB (estimado a partir do medido)
- Medido 533M bs8 bf16 eager: 0.55 step/s = **4.4 samp/s** (1.8 s/step;
  ~132 TFLOPS efetivos = 42% do pico bf16 de 312 TFLOPS da A100)
- 1B no mesmo MFU: 4.4 / 1.87 = **~2.35 samp/s** (cenario central)
- Conservador (bs2 por VRAM, sem compile, +overhead): 0.78x = **~1.84 samp/s**
- Otimista (bs4 cabe, torch.compile ~1.32x): **~3.11 samp/s**
- ATENCAO: 1B NAO foi medido ainda na A100; o primeiro run (2k steps) da o numero real.
  VRAM: 533M bs8 ja reservou 84.6 GB (80GB card, expandable segments); 1B provavelmente
  precisa bs2-4 -> preset `1b_general` usa bs4 com fallback automatico p/ bs2 se OOM.

## Tempo para o dataset novo (~1.5M imagens)
| epocas | imagens vistas | central (2.35/s) | conservador (1.84/s) | otimista (3.11/s) |
|---|---|---|---|---|
| 0.25 | 375,000  | 44.3 h  | 56.7 h  | 33.5 h  |
| 0.50 | 750,000  | 88.5 h  | 113.5 h | 67.1 h  |
| 1.00 | 1,500,000 | 177.0 h | 226.9 h | 134.1 h |

## Contas free (A100 80GB a US$2.84/h; US$4/semana/conta)
- Bruto por conta: 4.00 / 2.84 = **1.408 h** (84.5 min)
- Overhead por conta (startup <1 min via cache mmap + ckpt/r005 local no CPU; upload final
  GRATIS no CPU depois de parar GPU): reserva ~2.5 min + 0.5 seguranca -> **~1.36 h uteis
  de treino por conta por semana**
- Contas (account-weeks) necessarias = horas / 1.36:

| epocas | central | conservador | otimista |
|---|---|---|---|
| 0.25 | ~33 contas | ~42 | ~25 |
| 0.50 | ~65 contas | ~84 | ~49 |
| 1.00 | ~130 contas | ~167 | ~99 |

- **Cada conta RESETA US$4 toda semana** (resets_at semanal, ex. 24/12 09:03 UTC):
  as contas sao reutilizaveis! Ex.: 20 contas = US$80/semana = ~25 h uteis A100/semana
  (~0.15 epoca/semana do 1B; 0.5 epoca em ~3.3 semanas; 1 epoca em ~6.6 semanas).
  Para 0.5 epoca em ~1 semana: ~65 contas; em 2 semanas: ~33 contas; em 4 semanas: ~17.
- Contas guardadas em `cloud/QUAD_ACCOUNTS.txt` (nome|session_token|workspace_id|criado|reset|notas);
  `python cloud/quad_api.py accounts` mostra rem/used/reset de cada uma.
- session_token expira em ~30 dias (JWT exp); se expirar, pedir cookie novo do browser
  (colar o novo token com `quad_api.py add <nome> "<token>"` — atualiza a linha no TXT).
- Alternativas de GPU: L4 24GB ($1.14/h) nao cabe o 1B (estados fp32+Adam ~16.5GB +
  ativacoes); RTX Pro 6000 96GB spot ($2.87/h, 96GB) tem mesmo preco da A100 e mais VRAM
  (pode ser mais rapida por dolar; precisa smoke test); H100 reserved $5.04/h (0.79h/$4).
- Custo operacional por conta: baixar/construir cache do general 1.5M (~57 GB) no CPU free
  (~20-30 min; streaming apaga os blobs do cache HF durante o build; cache final ~57 GB
  no workspace de 100 GB). Como cada conta e' um workspace novo, o cache e' construido
  1x por conta (CPU free) e persiste para as semanas seguintes (reuso pos-reset).
- Memoria no treino: 1.5M general = codes 8.2GB + toks 24.6GB + toks_s 24.6GB = 57.4GB
  > 31GB RAM -> trainer usa auto `--cache-mmap 1` + `--prefetch 1` (thread le o proximo
  batch do mmap JFS enquanto a GPU computa; random read ~0.8s/batch escondido atras do
  step de ~2s). Para <= 26GB (ex. 585k) carrega tudo em RAM (~2 min a 185 MB/s).
- Quando o dataset crescer no HF: `python cloud/quad_train.py setup <conta> --which general --refresh --wait`
  (ou `run ... --refresh`) para refazer o cache; hoje o cache da main tem 584.766 linhas.

## Startup < 1 min (mudancas 17/12 noite)
- cache sempre **mmap** (0s de load; antes carregava RAM ~2 min) + **--prefetch 1** (thread
  esconde random read ~0.78s/batch do JFS atras do step GPU ~2s)
- r005_avg.pt e ckpt final ficam **locais no workspace** (~/work/r005_avg.pt, ~/work/ckpt/<out>):
  baixados/prefetchados no **CPU free** antes de ligar a GPU (prefetch_cpu/upload_final_cpu);
  GPU nunca baixa nada (--resume-local/--warm-local)
- ckpt final salvo local (SAVED_FINAL) e **upload feito no CPU free depois de parar a GPU**
  (upload_final_cpu); uploads intermediarios async durante o treino
- sequencia na GPU: import torch ~6s + init modelo ~8-15s + load ckpt local ~8-20s + warmup
  ~8-12s = **~35-55s** (log mostra `startup_total Xs` e `data loaded ... startup Xs`)
- reserva de overhead no budget caiu de 4-6 min para 2.0/2.5 min (+0.5 seguranca)
- bootstrap/cache no CPU (1x por conta, free) continua ~12 min (0.6M) / ~25-30 min (1.5M):
  e' limite de download (57 GB a ~45 MB/s) e escrita JFS; gratis e persiste pos-reset.

## Meta 65% MFU (mudanca de meta 17/12) — contas por 0,1 epoca
- 65% MFU na A100 = 0.65 * 312 TFLOPS bf16 dense = **203 TFLOPS efetivos**.
- 1B = 57.9 TFLOPs/amostra (fwd+bwd) -> 203/57.9 = **3.50 samp/s** (vs 2.35 a 44%).
- Tempo de 0,1 epoca (150.000 imagens) = 150000/3.50 = 42,857 s = **11.9 h A100**.
- Horas uteis por conta = 4/2.84 - 3min overhead = **1.36 h/conta/semana**.

| MFU | samp/s | 0.10 ep | contas | 0.25 ep | contas | 0.50 ep | contas | 1.00 ep | contas |
|---|---|---|---|---|---|---|---|---|---|
| 44% (medido 533M) | 2.37 | 17.6 h | ~13 | 43.9 h | ~32 | 87.9 h | ~65 | 175.7 h | ~129 |
| 55% | 2.96 | 14.1 h | ~10 | 35.1 h | ~26 | 70.3 h | ~52 | 140.6 h | ~103 |
| **65% (meta)** | **3.50** | **11.9 h** | **~9** | 29.7 h | ~22 | 59.5 h | ~44 | 119.0 h | ~88 |
| 70% | 3.77 | 11.0 h | ~8 | 27.6 h | ~20 | 55.2 h | ~41 | 110.5 h | ~81 |

- **Resposta: a 65% MFU, ~9 contas por 0,1 epoca** (11,9 h A100);
  0,5 epoca = 59,5 h = ~44 contas; 1 epoca = 119 h = ~88 contas.
- Isso exige subir de 44% para 65% (plano de otimizacao em docs/MFU-65-PLAN.md; a
  validar na A100: compile/FlashAttention/SDPA backend/fusao/bs).
- ATENCAO dataset: no HF `jyrrj/ncm-codes-all-text` (18/12) ainda ha **193 parts =
  584.766 linhas** (manifest desatualizado). Se os 1,5M ja existem em outro lugar/upload,
  rodar `setup <conta> --which general --refresh --wait` (CPU free) para refazer o cache;
  o calculo acima usa 1.500.000 imagens. Tarefa do 1B: todo tipo de imagem, prompt
  grande + pequeno (short-frac 0.5: caption completa + 4 primeiras palavras), text-drop 0.1.
