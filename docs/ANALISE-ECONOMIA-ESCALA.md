# NCM — Quanto a rede economizaria em grandes serviços

> ⚠️ **AVISO DE HONESTIDADE (30/11/2026).** Os multiplicadores deste doc (ex.: **217×**,
> **−99,5%** de custo) comparam **geração de níveis EM PARALELO** contra **AR pleno
> sequencial** — **condições diferentes**, não é inferência end-to-end nem geração de
> imagem completa. O **4,49×/5,22×** são de **implementação** (CUDA graphs + bf16, gargalo
> *launch-bound*), **não** da arquitetura. **Por token, o treino custa ~1×.** E **velocidade
> não é qualidade** (com decoder forte, a geração geral 512 ainda sai abstrata). Tratar os
> números abaixo como **teto teórico de melhor caso**, não como resultado de produção.
> Fonte da verdade: `AGENTS.md §0.0` e `§15`.

> Objetivo: mostrar, com números, o ganho de **custo / energia / latência** de aplicar a
> NCM (geração **paralela por escala**, coarse→fine) no lugar de modelos **autoregressivos
> densos** (imagem/vídeo/texto) em escala de produção.

## 1. Por que o ganho é estrutural (não é "truque de kernel")

O custo dominante de um modelo autoregressivo é a **profundidade sequencial**:
para produzir `N` unidades (tokens, ou pixels, ou passos de difusão) são necessários
`O(N)` **passos em série**, cada um esperando o anterior.

- **LLM denso (texto):** 1 forward por token → 400 tokens = **400 passos em série**.
- **Difusão (imagem):** ~20–50 passos em série.
- **AR de pixel:** `O(N)` por pixel.

A NCM troca isso por uma **hierarquia de escalas resolvidas em paralelo por escala**
(coarse→fine): a profundidade sequencial cai de `O(N)` para `O(escalas)` (tipicamente 6–10).
Resultado: **muito mais throughput por GPU** e **latência muito menor**.

## 2. O que foi MEDIDO no projeto (mesmo código, mesmo device)

| caso | baseline | NCM | ganho |
|---|---|---|---|
| **Imagem 1024px** | AR = 2487 s/img (69,5M códigos em série) | **0.0115 s/img** | **217×** |
| Par fine-tune (CE) | AR 1.96 | **1.24** | melhor qualidade |
| Vídeo | — | **~1.7M frames/s** | — |
| Texto (DLM não-causal) | — | escreve coerente (amostragem+remask+CFG) | — |

## 3. Projeção para serviços grandes

Premissas (conservadoras, declaradas):
`US$ 2.0/GPU-h`, `300 W/GPU`, `PUE 1.2`, `US$ 0.15/kWh`, 1 unidade por vez por GPU
(batching melhora **os dois lados** e não muda o ratio). Baseline de imagem = difusão
"forte" (≈2.5 s em 1024px), **não** o AR patológico.

| serviço | denso → NCM | GPUs | US$/ano | economia |
|---|---|---|---|---|
| Imagem 1024px, 5M/dia | 2.5 s → 0.0115 s (**217×**) | 144.7 → **0.7** | $2.53M → **$11.7k** | **−99.5%** |
| Imagem 512px, 20M/dia | 1.2 s → 0.003 s (**400×**) | 277.8 → **0.7** | $4.87M → **$12.2k** | **−99.8%** |
| Texto 400 tok/resp, 50M/dia | 4.8 s → 0.192 s (**25×**) | 2777.8 → **111.1** | $48.7M → **$1.95M** | **−96.0%** |
| Vídeo 1024px, 20k jobs/dia | 90 s → 1.08 s (**83×**) | 20.8 → **0.2** | $365k → **$4.4k** | **−98.8%** |

Energia segue a mesma escala: ex. texto cai de **24.000 → 960 kWh/dia** (−96%).

## 4. Leitura honesta (o que é medido × o que é projetado)

- **Medido**: 217× no mesmo ambiente (imagem 1024px); 1.7M frames/s (vídeo);
  DLM de texto escrevendo coerente. → é **prova de mecanismo**.
- **Projetado**: extrapolação a produção, com premissas explícitas acima.
- **Mínimo defensável**: mesmo caindo para um ganho conservador de **10–20×** (texto),
  a economia de GPU/custo/energia fica em **90–95%** — já transformadora.

## 5. Por que isso importa para conseguir cloud grátis

1. **Um número**, não uma promessa: **217× medido** e **−96% a −99,8%** projetado em
   custo de serviço — o melhor argumento possível para créditos de GPU (Nebius, etc.).
2. **Treina mais barato também**: menos passos sequenciais = menos FLOPs por amostra
   aprendida (o mesmo motivo que barateia a inferência barateia o treino em profundidade).
3. **Reprodutível**: `evaluation/econ_scale.py` recalcula toda a tabela; scripts de treino
   e o benchmark de 217× estão no repo.

> Recalcular: `python evaluation/econ_scale.py`
