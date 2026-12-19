# 02 — Custo, contas e migração de produção

## Economia de custo (steady-state, sem overhead de sync/startup)

1 global step = 4 amostras (DiLoCo: `step_now += nranks`; cada rank faz `bs=4` por local step). 1 época = 384.691 global steps = 1.538.764 amostras.

| Config | samp/s total | $/h total | $/1M amostras | $/global step | $/época | épocas/h |
|---|---:|---:|---:|---:|---:|---:|
| Produção antiga A100 4r (0,82/0,82/0,74/0,72; $8,56/h) | 12,50 | 8,56 | **$190,22** | $0,000761 | $292,71 | 0,029 |
| A100 400W universal bs5 max-auto 4r @ $2,19 | 14,70 | 8,76 | $165,52 | $0,000662 | $254,70 | 0,034 |
| A100 300W universal bs4 max-auto 4r @ $2,09 | 13,32 | 8,36 | $174,34 | $0,000697 | $268,27 | 0,031 |
| **RTX 6000 Ada `triton-gemm` 4r @ $0,50** | 9,945 | 2,00 | **$55,86** | $0,000223 | **$85,96** | 0,070 |
| RTX 6000 Ada 5r/6r @ $0,50 | 12,43 / 14,92 | 2,50 / 3,00 | $55,86 | idem | $85,96 | 0,087 / 0,105 |
| RTX 6000 Ada @ $0,40 / $0,57 | 2,486/GPU | — | $44,69 / $63,68 | — | $68,77 / $97,99 | — |
| RTX 6000 Ada 4r @ **$0,69** (rate real RunPod) | 9,945 | 2,76 | **$77,09** | $0,000308 | $118,58 | 0,050 |
| RTX 6000 Ada default compile 4r @ $0,50 | 8,03 | 2,00 | $69,22 | $0,000277 | $106,51 | 0,054 |
| H100 80GB cuDNN-large 4r @ $4,39 | 33,32 | 17,56 | $146,39 | $0,000586 | $225,26 | 0,078 |
| H100 vast @ $1,788 (se disponível) | 8,33/GPU | 1,788 | $59,6 | — | — | — |
| RTX A6000 200W 1 GPU @ $0,49 | 1,397 | 0,49 | $97,46 | $0,000390 | $149,97 | 0,010 |

- **RTX 6000 Ada é ~2,5–3,4× mais barata por amostra** que a produção A100 antiga, e ~2,1–3,0× mais barata que a A100 400W universal.
- Custo por amostra independe do nº de ranks Ada (4/5/6); mais ranks só reduzem wall-clock e exigem mais contas.
- Overhead real: startup+venv+cache (~10–12 min = ~0,2h por onda) + compile `triton-gemm` (~3 min) + sync DiLoCo HF (~5–10 min/round). Em produção, round H=2000 no RTX leva ~53,6 min local + sync ~6–8 min.

## Saldos ai-sandbox (fim da tarde 19/12, antes da onda RTX)

| Conta | Saldo |
|---|---:|
| main | $4,55 |
| acc2 | $7,65 |
| acc3 | $9,76 |
| acc4 | $5,99 |
| acc5 | $10,00 |
| acc6 | $10,13 |
| subtotal 6 | $48,08 |
| acc7 | $14,92 |
| **total** | **$63,00** |

- Saldos não são transferíveis; uma rodada 4-rank é limitada pela **menor** conta participante.
- Com $48: teórico ~215k global steps (~0,56 época) em Ada homogêneo; onda prática 4-rank segura ~150–160k steps (~0,40–0,45 época) por causa de TTL/reserva e sync.
- O `hours` do ai-sandbox reserva o pior preço (`~$2,79/h` para RTX6000) × horas; billing real foi **$0,69/h** (RunPod). Por isso a onda RTX precisou `hours=3` (3×2,79=$8,37 < saldo acc3 $9,76). Ex.: `Projected cost $22.32` para 8h > saldo.

## Estado da produção / histórico de retomadas

1. **R6 antigo (6 ranks A100, RunPod 300–500W)**: morreu ~07:36Z; ckpt público 61000.
2. **r7 (5 ranks A100)**: ckpt61000→rodou até step66000 (round1 completo 12:02? ver `06-timeline`); instâncias perderam SSH/terminadas.
3. **r8b (4 ranks A100 acc2/acc4/acc5/acc6)**: ckpt66000; round1 completo → ckpt **70000** (upload 12:32Z); round2 sync em 74000 não completou; instâncias `grace_stopped` ~12:56–13:00Z; terminadas em ~14:57Z.
4. **r9 (4× RTX 6000 Ada, migração de custo)**:
   - Contas: `acc7` rank0, `acc6` rank1, `acc5` rank2, `acc3` rank3.
   - RunPod RTX 6000 Ada Generation 48GB 300W; `rate` observado **$0,69/h**; `hours=3` TTL; disk 100GB.
   - Caches 1.540.000 linhas reconstruídos em cada rank (10–12 min).
   - `ckpt_init.pt` = ckpt público HF **step 70000** (verificado `loaded exact weights step=70000` em todos).
   - Trainer **universal** `train/ncm_universal`, fast4 exact + split/cat + fused clip+AdamW + `--compile triton-gemm`; `bs2 accum2`; DiLoCo fp16; run **`1b_r9ada_1521`**; **2 rounds H=2500 → step 90000**.
   - Daemon: `cloud/aisandbox_resume_rtx9.py`; provisionamento: `cloud/ais_provision_rtx.py` (checa nome `RTX 6000 Ada` e ≥44GB; retries em GPU errada).
   - Status vivo (15:30Z): 4 processos ativos, steps locais avançando (~70,4k–70,8k global), MFU real por rank ~57–67% legacy; round1 ainda não sincronizou (meta global step 80000 no fim do round1; round2 90000).
   - Observação TTL: launch 15:05–15:08Z +3h = 18:05–18:08Z; round2 pode ficar apertado; ckpt público é salvo ao fim de cada round (round1 = step80000). Se grace_stop antes do fim do round2, o ckpt 80000 permanece válido.

## Tarefas para continuar a produção (próxima onda)

- Verificar ckpt público após round1 (esperado step80000) e round2 (90000) em `jyrrj/ncm-codes-land-pure`.
- Saldos restantes após onda r9 (~$8/rank gasto? 0,69*~2,8h ≈ $1,93/rank; sobram ~$7–13 por conta). Uma segunda onda pode usar `acc2`, `acc4`, `acc7` etc., mas TTL/reserva limita `hours`.
- Alternativa mais barata (se voltar capacidade): `vast_ai` RTX6000 Ada $0,495–0,57/h; testar `provider=vast_ai` (checar nome real da GPU, pois vast_ai às vezes entrega RTX A6000). RunPod reserva caro mas cobra $0,69/h.
- H100 vast_ai ($1,79/h) tem custo/amostra ~$60/M e throughput 8,33 samp/s (rápido), mas reserva/limite de saldo restringe horas; curto prazo pode fazer ondas rápidas com cache rebuild—avaliar trade-off.
- Sequencial single-rank RTX (1 conta por vez) elimina overhead de sync DiLoCo e maximiza amostras por crédito (~$56–77/M), porém multiplica wall-clock (~5× mais lento que 4/5 ranks).
