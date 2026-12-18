# PLANO ZILLION ($50) — 4090 x2 (RESULTADOS REAIS 18/12)

## Acesso/estoque (token OK com a chave correta)
- API: `https://sandbox.zillion.network/api/v1`, `Authorization: Bearer <SANDBOX_OSS_TOKEN>`.
- Token correto salvo em `cloud/_zillion_token.txt` (gitignored). Script: `cloud/zillion_run.py`.
- `GET /flavors`: **unica GPU = rtx-4090 24 GiB** (count 1/sandbox; max 2 GPUs/conta = 2 sandboxes;
  default 8 vCPU/32 GiB; custom 1-16 vCPU, 1-48 GiB; disco local 10 GiB/vCPU = 80 GiB em 8c).
- `GET /nodes`: 3 nos GPU ready (gdotrw 8, mcmcex 8, vayfie 6 = 22x 4090 livres).
- `GET /sandboxes`: nenhum rodando. `GET /usage`: so ~21 s usados antes (2 sandboxes de teste).

## Ambiente medido (probe)
- CREATE sandbox = **4,7 s**; status running imediato. Delete=204.
- GPU: **NVIDIA GeForce RTX 4090 24.564 MiB** (sm_89), driver 595.58.03.
- 8 vCPU (nproc mostra 9), 32-33 GiB RAM, `torch 2.14.1+cu130`, Python 3.12.3, CUDA True.
- Imagem pytorch NAO tem transformers/huggingface_hub/bitsandbytes/curl; pip install com
  `--break-system-packages` funcionou (~30 s): transformers 5.27.1, hub 2.8.0, bnb 0.51.0.
- Upload de arquivo via PUT /files/content funciona (bundle 386 KB). Sem curl -> usar requests/urllib
  ou put_file.
- Preco/hora da 4090: NAO exposto na Sandbox API (so no portal app.zillion.network); confirmar.

## BENCH REAL — 1B (1.030B) em 1x 4090, 24 GB
Comando (via `cloud/zillion_run.py bench`):
  d=1536 nl=27 nh=16 tc_nl=27 bs=2 accum=2 steps=12 warmup=3 grad_ckpt=1 optim=adamw8bit
  sdpa=flash compile=default fast3=1 bf16_res=1 contig=1
Resultado:
- **VRAM alloc 15.62 GB / reserved 16.37 GB** (cabe em 24 GB com folga)
- **0.47 step/s (steps do optimizer) = 1.874 samp/s · MFU 58.4%** (pico 165 TF bf16 dense)
- CE 2.456; compile warmup **187.8 s** (uma vez por sandbox; cache Inductor ajuda se persistir)
- Bitsandbytes AdamW8bit, flash SDPA, grad checkpointing e fast3 funcionaram no 4090.

## Plano para os $50 (1B = 51.45 TF/amostra, 1.5M imgs; single 4090 bench 1.87 samp/s)
- 0,1 epoca (150k) em 1x4090 = 22.2 h; em 2x4090 em DiLoCo (~2x, menos sync ~5-10%) = **~11-12 h de par**
  (custo par = 2*P/h). 0,5 epoca ~55-60 h de par; 1 epoca ~110-120 h de par.
- 533M (27.74 TF/amostra) no mesmo MFU ~3.5 samp/s por 4090; 0,5 epoca do antigo (62.6k) ~5 h
  em 1 GPU / ~2.5 h em 2 (barato; bom primeiro treino real).
- Custo em $: se 4090 = $0.5/h (par $1/h): $50 = 50 h de par -> ~0.4 ep 1B; se $1/h (par $2/h):
  25 h de par -> ~0.2 ep; se $0.25/h -> 100 h -> ~0.8 ep. **Confirmar P no portal** (saldo apos
  nossos ~5 min de probe/bench mostra o burn real).
- Plano: (1) confirmar preco; (2) treinar **533M antigo** curto p/ validar (1 sandbox bs2 accum4
  fast3+bc+ckpt+8bit+flash+compile; ~0.5-1 h); (3) **1B general** (hoje 584.766 no HF; cache 22 GB
  cabe nos 80 GiB do 8c; 1.5M = 57 GB exigira 16c/160 GiB ou Volume) com 2 sandboxes DiLoCo
  (adaptar exp22_diloco/exp26 p/ nranks=2, sync HF) OU 1 sandbox se DiLoCo nao valer a pena;
  ckpt HF a cada ~250-500 steps, TTL longo + extend, idle_timeout=0, deletar ao fim.
- Memoria do treino 1B validada: 8-bit AdamW (~2 GB estados) + grad checkpointing + bf16 residual
  + fast3 + flash + compile + bs2/accum2 = 16.4 GB pico (24 GB card). Sem grad_ckpt provavelmente
  nao cabe (11 GB ativacoes + 10.3 estados + picos >24). bs4/accum1 pode caber (~20 GB) - testar.
- Zillion usa REST exec (background + GET output polling/SSE; sem WSS): manter sandbox vivo com
  idle_timeout_seconds=0, max_session_seconds longo + POST /extend periodico, e polling estavel
  do exec_id (reconecta por GET; o processo continua no sandbox). Suspend nao e suportado p/ GPU
  (flavors: suspend=false) -> deletar/parar quando nao usar.
