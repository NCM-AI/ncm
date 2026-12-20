# 07 — Configuração estabelecida para o próximo treino (r15+)

> Decisão em 20/12/2026, após o `r14` (29 ranks RTX 6000 Ada, H=1000, ckpt 94.500).
> **Não reiniciar o `r14` agora**: trocar H/provider no meio do run perde o round atual,
> paga novo cache/compile/provisionamento (≈10–15 min de GPUs ociosas, ~20% de custo
> adicional no trecho) e não compensa. A configuração abaixo fica valendo para o
> **próximo treino** (ou próximo ciclo natural, quando o atual terminar).

## 1) Por que o custo real não é os $82–86/época do dossiê

O número `$85.96/época` (`research/02-cost-production.md`) é **steady-state teórico**:

- RTX 6000 Ada a **$0,50/h** (não os **$1,09/h** cobrados pelo RunPod nos runs r11–r14);
- MFU de pico **70,37% legacy / 66,86% fast3** (bench limpo, sem variação de node);
- **sem** overhead de sync DiLoCo, startup, cache ou retry de GPU errada;
- 4 ranks (o custo por amostra é o mesmo para 4–30 ranks em compute puro).

Números reais medidos/estimados hoje (RTX 6000 Ada 29 ranks, RunPod $1,09/h):

| item | $/época |
|---|---:|
| compute puro a 70,4% MFU, $1,09/h | ~$187 |
| compute puro a ~62–64% MFU real, $1,09/h | ~$210–215 |
| + sync DiLoCo H=1000 (~30 min compute + ~15 min sync) | ~$300–330 |
| se GPU a $0,50/h, 63% MFU, H=2000 (~20% sync) | **~$122–126** |
| se GPU a $0,65/h, 63% MFU, H=2000 | ~$155–160 |

Conclusão: **o $82 só volta se** juntar GPU ~$0,43–0,50/h + MFU ~70% + H grande
(sync <15%). Com RunPod a $1,09/h é impossível chegar perto disso; o alvo realista
com Vast Ada barata + H maior é **~$120–160/época**.

## 2) Próximo treino — parâmetros estabelecidos

### a) Escolha de GPU / provedor

- Tentar **Vast.ai RTX 6000 Ada** primeiro, com teto de preço (`max_hourly_rate_usd`
  ≈ 0,65) e validação obrigatória via `nvidia-smi`:
  - aceitar somente `NVIDIA RTX 6000 Ada Generation` (48 GB, ~300 W);
  - rejeitar `RTX A6000`, `RTX PRO 6000 Blackwell` e A100 40 GB (o `auto` às vezes
    entrega essas em vez da Ada);
  - se Vast falhar/não tiver capacidade, cair para RunPod RTX 6000 Ada ($1,09/h) ou
    manter o ciclo atual.
- Evitar node com GPU lenta/thermal: checar clock/power durante o warmup; se um rank
  ficar <0,45 step/s ou >85 °C/clock <900 MHz, **não** deixar arrastar o round inteiro
  (o rank lento faz todos os outros esperarem no sync).
- Limite do plano Basic: **máx. 3 GPUs concorrentes por conta**. Com 10+ contas, 29–30
  ranks é o ponto prático actual.

### b) H (local steps por round DiLoCo) — maior é melhor

- Estabelecer **H=2000** para o próximo run com ≥24 ranks estáveis
  (H=1500 se a instabilidade de rede/sandbox voltar; H=1000 só como fallback).
- Efeito do H no overhead de sync (mesmo número de ranks e throughput):

| H | compute/round | sync estimado (~29 ranks) | overhead | steps/h efetivos (29r, 0,55 step/s) | custo relativo |
|---:|---:|---:|---:|---:|---:|
| 1000 | ~30 min | ~13–17 min | ~33–38% | ~38–39 mil | 1,00× |
| 1500 | ~45 min | ~13–17 min | ~22–27% | ~43–46 mil | ~0,88× |
| **2000** | **~61 min** | **~13–17 min** | **~18–22%** | **~46–49 mil** | **~0,80×** |

- Trade-off: ckpt público passa a ser salvo a cada ~75 min em vez de ~45 min; manter
  logs de status e, se possível, salvar backup local/HF do round anterior. Não usar
  H>2000 sem antes validar que o sandbox aguenta >1 h sem grace-stop.

### c) Como manter MFU alto (~65–70%)

- Manter o setup vencedor do `train/ncm_universal`: `bs 2 --accum 2 --grad-ckpt 0`,
  `--optim adamw_fused --fused-clip 1`, split/cat autograd, fastpath exact,
  `--compile triton-gemm`, `--sdpa flash`, `--bf16-res 1 --contig 0 --prefetch 1`.
- Selecionar nodes com clock/power bons (RTX 6000 Ada ~1185–1320 MHz, ~300 W);
  substituir/evitar rank thermal-throttled antes do próximo round (não no meio).
- Não subir mais ranks sem necessidade: acima de ~30 ranks o sync cresce e come o ganho;
  H maior é o lever certo para diluir sync.
- Cache: manter `quad_cache_grow_throttled.py --part-sleep 7` (evita HTTP 429 do HF com
  muitas instâncias); preparar ckpt via fetch paralelo (4 workers).

### d) Operação / não sobrescrever

- Cada onda nova usa sufixo próprio (`r15`, `r16`, ...): novo daemon, provisionador,
  log (`logs/aisandbox_resume_rtx15.out`), estado (`logs/aisandbox_r15_state.json`),
  estado por slot (`logs/aisandbox_prov_<conta>_r15c<cycle>_s<slot>.json`), repo HF de
  sync novo (`jyrrj/ncm-diloco-r15`) e run novo (`1b_r15...`).
- Nunca reutilizar nomes/arquivos de run anterior; o ckpt público continua o mesmo
  caminho `ckpt/xattn_1b_general.pt`, atualizado somente ao concluir o round.
- SSH silenciado (`ssh -q -o LogLevel=ERROR`, `scp -q`, `creationflags=NO_WIN`), sem
  gravar URL/host/comando de acesso nos logs/estado.
- Só migrar de run/H/provider em um **fronteira de round** (após `SAVED` do ckpt
  público), nunca no meio — e se o custo de re-provisionar for menor que o desperdício
  projetado.

## 3) Estimativa para 0.5 época e 1 época (referência)

- 1 época = 384.691 global steps = 1.538.762 amostras.
- 0.5 época = 192.345 steps; a partir do ckpt 94.500 faltam 97.845 steps.
- Com 29 ranks H=1000: ~38–39 mil steps/h efetivos → 0.5 época em ~2,6–2,9 h;
  1 época em ~7,5 h. Com H=2000: ~46–49 mil steps/h → 0.5 época em ~2,1–2,3 h.
- Custo restante até 0.5 época: ~$75–85 (RunPod $1,09/h, H=1000);
  com Vast ~$0,50–0,65/h e H=2000: ~$32–45.
