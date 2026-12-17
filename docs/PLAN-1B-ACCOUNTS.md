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
- Overhead por conta (ligar GPU + carregar/baixar + upload final do ckpt ~4.3GB): ~9-10 min
  -> **~1.25 h uteis de treino por conta por semana**
- Contas (account-weeks) necessarias = horas / 1.25:

| epocas | central | conservador | otimista |
|---|---|---|---|
| 0.25 | ~35 contas | ~45 | ~27 |
| 0.50 | ~71 contas | ~91 | ~54 |
| 1.00 | ~142 contas | ~182 | ~107 |

- **Cada conta RESETA US$4 toda semana** (resets_at semanal, ex. 24/12 09:03 UTC):
  as contas sao reutilizaveis! Ex.: 20 contas = US$80/semana = ~25 h uteis A100/semana
  (~0.14 epoca/semana do 1B; 0.5 epoca em ~3.5 semanas; 1 epoca em ~7 semanas).
  Para 0.5 epoca em ~1 semana: ~71 contas; em 2 semanas: ~36 contas; em 4 semanas: ~18.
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
